"""Main runner for executing Qontinui JSON configurations."""

import logging
from typing import Any

from .. import navigation_api
from ..config_exceptions import NavigationConfigurationError
from ..execution.coroutine_runner import run_coroutine_sync
from ..execution.graph_traverser import GraphTraverser
from ..monitor.monitor_manager import MonitorManager
from ..scheduling import SchedulerExecutor
from .config_parser import ConfigParser, QontinuiConfig, read_config_file
from .navigation_setup import NavigationSetup, TransitionWorkflowExecutor
from .state_executor import StateExecutor

logger = logging.getLogger(__name__)


class JSONRunner:
    """Main class for executing Qontinui automation workflows from JSON configuration.

    JSONRunner loads automation configurations exported from qontinui-web and executes
    them using state-based or workflow-based execution. It manages the complete lifecycle
    of automation including configuration loading, state management, and execution control.

    The runner supports:
        - State machine execution with automatic state transitions
        - Workflow-based execution for sequential actions (v2.0.0+)
        - Multi-monitor support for targeting specific displays
        - Graceful stopping and cleanup

    Attributes:
        config_path: Path to the JSON configuration file.
        config: Parsed configuration containing states, workflows, images, and transitions.
        state_executor: Executor for state machine-based automation.
        monitor_index: Index of the monitor to use for automation (0-based).
        monitor_manager: Manager for multi-monitor support.

    Example:
        >>> runner = JSONRunner("automation.json")
        >>> if runner.load_configuration():
        ...     # process_id parameter name maintained for backward compatibility
        ...     success = runner.run(process_id="login_workflow", monitor_index=0)
        ...     runner.cleanup()

    Note:
        This class is designed for REAL GUI automation only. Mock execution
        is handled by qontinui-web for testing and configuration validation.
    """

    def __init__(self, config_path: str | None = None) -> None:
        self.config_path = config_path
        self.parser = ConfigParser()
        self.config: QontinuiConfig | None = None
        self.state_executor: StateExecutor | None = None
        self.scheduler_executor: SchedulerExecutor | None = (
            None  # State-aware scheduler
        )
        self._navigation = NavigationSetup()
        self.monitor_index: int = 0  # Default to primary monitor
        self.monitor_manager = MonitorManager()
        self._should_stop = False  # Flag to request execution stop

    def load_configuration(self, config_path: str | None = None) -> bool:
        """Load and validate an automation configuration from a JSON file.

        Parses the JSON configuration file, validates its structure, and initializes
        the necessary executors and HAL backends. This must be called before running
        any automation.

        Args:
            config_path: Path to the JSON configuration file. If None, uses the path
                provided during initialization.

        Returns:
            bool: True if configuration loaded successfully, False otherwise.

        Raises:
            FileNotFoundError: If the configuration file doesn't exist.
            JSONDecodeError: If the file contains invalid JSON.
            ValidationError: If the configuration structure is invalid.

        Example:
            >>> runner = JSONRunner()
            >>> if runner.load_configuration("my_automation.json"):
            ...     print("Config loaded successfully")

        Note:
            Loading a new configuration automatically cleans up any previous
            configuration to avoid resource leaks.
        """
        path = config_path or self.config_path
        if not path:
            print("No configuration file specified")
            return False

        try:
            print(f"Loading configuration from: {path}")
            data = read_config_file(path)
            parser = ConfigParser()
            config = parser.parse_config(data)

            # Only now, so a file that cannot be parsed leaves the old one usable
            self.cleanup()
            self.parser = parser
            self.config = config
            self.scheduler_executor = None

            loaded = False
            try:
                if not self._validate_configuration():
                    return False
                self._navigation.load(config, data)
                self.reset()
                loaded = True
            finally:
                if not loaded:
                    # The refused configuration must not run, and the old one is gone
                    self._navigation.unload()
                    self.config = None
                    self.state_executor = None

            # Skip HAL pre-initialization to avoid blocking on Windows
            # HAL backends will be lazily initialized on first use during execution
            # This prevents freezing when loading configs after running automation
            print("HAL backends will be initialized on first use")

            # Initialize scheduler if schedules exist
            if config.schedules:
                print(
                    f"Initializing scheduler with {len(config.schedules)} schedules..."
                )
                self.scheduler_executor = SchedulerExecutor(
                    runner=self,
                    state_executor=self.state_executor,
                    schedules=config.schedules,
                )
                print("Scheduler initialized")

            print("Configuration loaded successfully:")
            print(f"  Version: {config.version}")
            print(f"  Name: {config.metadata.get('name', 'Unnamed')}")
            print(f"  States: {len(config.states)}")
            # v2.0.0: workflows, v1.0.0: processes (property alias maintains compatibility)
            print(f"  Workflows: {len(config.workflows)}")
            # Count transitions from all states
            transition_count = sum(
                len(s.outgoing_transitions) + len(s.incoming_transitions)
                for s in config.states
            )
            print(f"  Transitions: {transition_count}")
            print(f"  Images: {len(config.images)}")
            print(f"  Schedules: {len(config.schedules)}")

            return True

        except (FileNotFoundError, OSError) as e:
            print(f"Failed to load configuration file: {e}")
            return False
        except (ValueError, KeyError, NavigationConfigurationError) as e:
            print(f"Invalid configuration format: {e}")
            return False

    def reset(self, initial_state_ids: list[str] | None = None) -> StateExecutor:
        """Start over: without variables, and with only the initial states active.

        Args:
            initial_state_ids: States to start in, or None for those the
                configuration marks as initial

        Returns:
            The new state executor
        """
        if not self.config:
            raise RuntimeError("No configuration loaded")
        if self.state_executor:
            self.state_executor.close()
        self.state_executor = StateExecutor(self.config)
        self.state_executor.set_monitor_manager(self.monitor_manager)
        self.state_executor.initialize(initial_state_ids)
        navigation_api.set_active_states(list(self.state_executor.active_states))
        navigation_api.set_workflow_executor(
            TransitionWorkflowExecutor(self.state_executor.action_executor)
        )
        return self.state_executor

    def _validate_configuration(self) -> bool:
        """Validate the loaded configuration."""
        if not self.config:
            print("No configuration loaded")
            return False

        errors = []

        # Check for at least one state
        if not self.config.states:
            errors.append("No states defined")

        # Check for initial state
        has_initial = any(s.is_initial for s in self.config.states)
        if not has_initial and self.config.states:
            print("Warning: No initial state marked, using first state")

        # Validate transitions reference existing states and workflows
        state_ids = {s.id for s in self.config.states}
        workflow_ids = {w.id for w in self.config.workflows}

        for state in self.config.states:
            # Validate outgoing transitions
            for trans in state.outgoing_transitions:
                if trans.from_state not in state_ids:
                    errors.append(
                        f"Transition {trans.id} references unknown from_state: {trans.from_state}"
                    )
                if hasattr(trans, "to_state") and trans.to_state:
                    if trans.to_state not in state_ids:
                        errors.append(
                            f"Transition {trans.id} references unknown to_state: {trans.to_state}"
                        )
                for workflow_id in trans.workflows:
                    if workflow_id not in workflow_ids:
                        errors.append(
                            f"Transition {trans.id} references unknown workflow: {workflow_id}"
                        )

            # Validate incoming transitions
            for trans in state.incoming_transitions:  # type: ignore[assignment]
                if trans.to_state not in state_ids:
                    errors.append(
                        f"Transition {trans.id} references unknown to_state: {trans.to_state}"
                    )
                for workflow_id in trans.workflows:
                    if workflow_id not in workflow_ids:
                        errors.append(
                            f"Transition {trans.id} references unknown workflow: {workflow_id}"
                        )

        # Validate images exist and have valid data
        for img in self.config.images:
            if not img.data:
                errors.append(f"Image {img.name} has no data")

        if errors:
            print("Configuration validation errors:")
            for error in errors:
                print(f"  - {error}")
            return False

        return True

    def request_stop(self):
        """Request execution to stop gracefully."""
        print("Stop requested - execution will stop at next opportunity")
        self._should_stop = True

    def run(
        self,
        process_id: str,
        monitor_index: int | None = None,
    ) -> bool:
        """Run model-based automation starting with a specific workflow.

        Qontinui is a model-based framework that uses state traversal and pathfinding.
        Execution starts by running a specified workflow (v2.0.0) / process (v1.0.0),
        and the framework automatically handles state navigation through the state graph.

        Args:
            process_id: ID of the workflow/process to execute (required entry point).
                Named 'process_id' for backward compatibility with v1.0.0.
            monitor_index: Index of monitor to run automation on (0-based)
        """
        if not self.config:
            print("No configuration loaded")
            return False

        # Validate workflow exists (using process_map property alias for backward compatibility)
        if process_id not in self.config.workflow_map:
            print(f"Workflow '{process_id}' not found in configuration")
            return False

        # Set monitor index if provided
        if monitor_index is not None:
            self.monitor_index = monitor_index
            print(f"[PYTHON_RUNNER] run() received monitor_index={monitor_index}")
            print(f"[PYTHON_RUNNER] Using monitor {monitor_index} for automation")
            # Configure monitor manager to use specified monitor
            self._configure_monitor(monitor_index)
        else:
            print(
                "[PYTHON_RUNNER] run() received monitor_index=None, using default monitor 0"
            )

        # Reset stop flag before starting
        self._should_stop = False

        try:
            return self._run_process_with_state_machine(process_id)

        except KeyboardInterrupt:
            print("\n\nAutomation interrupted by user")
            return False
        except (RuntimeError, ValueError, KeyError) as e:
            import traceback

            print(f"Error during execution: {e}")
            print(f"Traceback: {traceback.format_exc()}")
            return False
        # Note: Don't cleanup here - temp images need to persist across multiple runs
        # Cleanup happens when new config is loaded or runner is destroyed

    def _run_process_with_state_machine(self, process_id: str) -> bool:
        """Run a workflow with full state machine support.

        This executes the specified workflow (v2.0.0) / process (v1.0.0) while using
        state traversal for navigation. All GO_TO_STATE actions automatically use
        pathfinding through the state graph.

        Args:
            process_id: Workflow/process ID to execute
        """
        print("\n=== Starting Model-Based Execution ===\n")

        if not self.state_executor or not self.config:
            print("State executor or config not initialized")
            return False

        workflow = self.config.workflow_map[process_id]
        print(f"Running workflow: {workflow.name}")

        # Actions referenced as children of control-flow actions
        # (then/else branches, loop/try bodies, switch cases) must only
        # execute through their parent, not as standalone top-level actions.
        child_action_ids = GraphTraverser(workflow).find_control_flow_children()

        # Execute the workflow through state executor's action executor.
        # execute_action is a coroutine (async cascade for control-flow
        # condition evaluation), so drive it to completion synchronously here.
        for action in workflow.actions:
            # Check stop flag before each action
            if self._should_stop:
                print("\n=== Execution Stopped by User ===")
                return False

            # Skip actions owned by a control-flow parent
            if action.id in child_action_ids:
                continue

            success = run_coroutine_sync(
                self.state_executor.action_executor.execute_action(action)
            )
            if not success:
                print(f"Action {action.id} failed in workflow {workflow.name}")
                if (
                    self.config.execution_settings is not None
                    and self.config.execution_settings.failure_strategy == "stop"
                ):
                    return False

        print("\n=== Execution Complete ===")
        print(f"Active states: {navigation_api.get_active_states()}")

        return True

    def _configure_monitor(self, monitor_index: int):
        """Configure the monitor manager to use specified monitor.

        Sets up monitor for screen capture and configures coordinate offset
        for multi-monitor support. When automation runs on a non-primary monitor,
        coordinates from FIND actions are relative to that monitor's screenshot.
        This method sets up the offset so mouse operations use absolute screen coordinates.

        Args:
            monitor_index: Index of monitor to use (0-based)
        """
        print(
            f"[PYTHON_RUNNER] _configure_monitor() called with monitor_index={monitor_index}"
        )
        try:
            # Set the primary monitor index for all operations
            self.monitor_manager.primary_monitor_index = monitor_index
            print(
                f"[PYTHON_RUNNER] Set monitor_manager.primary_monitor_index = {monitor_index}"
            )

            # Get monitor info to verify it exists
            monitor_info = self.monitor_manager.get_monitor_info(monitor_index)
            if monitor_info:
                print(
                    f"Monitor {monitor_index} configured: {monitor_info.width}x{monitor_info.height} at ({monitor_info.x}, {monitor_info.y})"
                )

                # Calculate virtual desktop origin (minimum x and y across all monitors)
                # This is critical for multi-monitor setups where monitor 0 is not at (0,0)
                from ..hal.implementations.mss_capture import MSSScreenCapture

                capture = MSSScreenCapture()
                monitors = capture.get_monitors()
                origin_x = min(m.x for m in monitors)
                origin_y = min(m.y for m in monitors)
                capture.close()

                print(
                    f"[PYTHON_RUNNER] Virtual desktop origin: ({origin_x}, {origin_y})"
                )

                # Set monitor offset in state executor for coordinate conversion
                # The offset is the virtual desktop origin, NOT the selected monitor's position
                # This allows CLICK actions to use absolute screen coordinates
                # when targeting coordinates from FIND results
                if self.state_executor:
                    self.state_executor.set_monitor_offset(
                        monitor_index=monitor_index,
                        offset_x=origin_x,
                        offset_y=origin_y,
                    )
            else:
                print(
                    f"Warning: Monitor {monitor_index} not found, using default monitor"
                )
                self.monitor_manager.primary_monitor_index = 0
        except (RuntimeError, IndexError, ValueError) as e:
            print(f"Error configuring monitor {monitor_index}: {e}")
            print("Using default monitor")
            self.monitor_manager.primary_monitor_index = 0

    def start_scheduler(self):
        """Start the scheduler service.

        This enables all registered schedules to begin execution
        according to their trigger configurations.
        """
        if not self.scheduler_executor:
            print("No scheduler initialized")
            return False

        self.scheduler_executor.start()
        print("Scheduler started")
        return True

    def stop_scheduler(self):
        """Stop the scheduler service.

        This stops all running schedules.
        """
        if not self.scheduler_executor:
            print("No scheduler initialized")
            return False

        self.scheduler_executor.stop()
        print("Scheduler stopped")
        return True

    def get_scheduler_statistics(self) -> dict[str, Any]:
        """Get scheduler statistics.

        Returns:
            Dictionary with scheduler statistics
        """
        if not self.scheduler_executor:
            return {}

        return self.scheduler_executor.get_statistics()

    def cleanup(self):
        """Clean up resources."""
        # Stop scheduler if running
        if self.scheduler_executor:
            try:
                self.scheduler_executor.shutdown()
            except (RuntimeError, OSError) as e:
                logger.error(f"Error shutting down scheduler: {e}")

        if self.state_executor:
            self.state_executor.close()
        self._navigation.unload()
        self.parser.cleanup()

    def __del__(self):
        """Destructor to ensure cleanup on object destruction."""
        try:
            self.cleanup()
        except (RuntimeError, OSError):
            # OK to silently ignore cleanup errors in destructor
            pass
        # KeyboardInterrupt and SystemExit now propagate

    def get_summary(self) -> dict[str, Any]:
        """Get execution summary."""
        if not self.config:
            return {}

        # Count transitions from all states
        transition_count = sum(
            len(s.outgoing_transitions) + len(s.incoming_transitions)
            for s in self.config.states
        )

        summary = {
            "config_name": self.config.metadata.get("name", "Unnamed"),
            "version": self.config.version,
            "states": len(self.config.states),
            # v2.0.0: workflows, v1.0.0: processes
            "workflows": len(self.config.workflows),
            "transitions": transition_count,
            "images": len(self.config.images),
            "schedules": len(self.config.schedules),
            "current_state": (
                self.state_executor.current_state if self.state_executor else None
            ),
            "active_states": (
                list(self.state_executor.active_states) if self.state_executor else []
            ),
        }

        # Add scheduler info if available
        if self.scheduler_executor:
            summary["scheduler"] = self.get_scheduler_statistics()

        return summary
