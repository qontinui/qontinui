"""Main runner for executing Qontinui JSON configurations."""

import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

from pydantic import ValidationError

from .. import navigation_api
from ..action_executors.registry import get_executor_class
from ..config import Workflow, get_typed_config
from ..config.mock_switches import real_run, use_headless_mode, use_mock_mode
from ..config.models.action import ACTION_CONFIG_MAP
from ..config_exceptions import NavigationConfigurationError
from ..execution.graph_executor import GraphExecutor
from ..execution.hooks import ExecutionHook
from ..execution.run_gate import RunGate
from ..execution.success_criteria import refusals
from ..monitor.monitor_manager import MonitorManager
from ..scheduling import SchedulerExecutor
from .config_parser import ConfigParser, QontinuiConfig, read_config_file
from .navigation_setup import NavigationSetup, TransitionWorkflowExecutor
from .state_executor import StateExecutor

logger = logging.getLogger(__name__)


def describe_problems(error: ValidationError) -> list[str]:
    """One line per problem, each with the place in the configuration it is at."""
    return [
        ": ".join(filter(None, [".".join(map(str, problem["loc"])), problem["msg"]]))
        for problem in error.errors()
    ]


class JSONRunner:
    """Main class for executing Qontinui automation workflows from JSON configuration.

    JSONRunner loads automation configurations exported from qontinui-web and executes
    them using state-based or workflow-based execution. It manages the complete lifecycle
    of automation including configuration loading, state management, and execution control.

    The runner supports:
        - Workflows run along their connections, each from its initial states
        - State machine navigation with automatic state transitions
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
        A configuration with the execution mode "mock" keeps every action off the
        real screen, mouse, keyboard and shell until cleanup(). No other one can run
        until then, unless the whole process simulates.
    """

    def __init__(self, config_path: str | None = None) -> None:
        self.config_path = config_path
        self.parser = ConfigParser()
        self.config: QontinuiConfig | None = None
        self.state_executor: StateExecutor | None = None
        self.scheduler_executor: SchedulerExecutor | None = None
        self._navigation = NavigationSetup()
        self.monitor_index: int = 0  # Default to primary monitor
        self.monitor_manager = MonitorManager()
        self._gate = RunGate()
        self._leave_mock_mode: Callable[[], None] | None = None
        self._leave_headless_mode: Callable[[], None] | None = None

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
            configuration to avoid resource leaks. A run in progress is stopped and
            waited for; it cannot load one itself.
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
            with self._gate.closed():
                return self._use(parser, config, data)

        except (FileNotFoundError, OSError) as e:
            print(f"Failed to load configuration file: {e}")
            return False
        except ValidationError as e:
            print("Invalid configuration format:")
            for problem in describe_problems(e):
                print(f"  - {problem}")
            return False
        except (ValueError, KeyError, NavigationConfigurationError) as e:
            print(f"Invalid configuration format: {e}")
            return False
        except RuntimeError as e:
            print(f"The configuration cannot be loaded now: {e}")
            return False

    def _use(
        self, parser: ConfigParser, config: QontinuiConfig, data: dict[str, Any]
    ) -> bool:
        """Replace the loaded configuration, and tell whether the new one is valid."""
        # Refused during a real run, and then the old configuration stays usable
        leave_mock_mode = (
            use_mock_mode(for_configuration=True)
            if config.execution_settings.execution_mode == "mock"
            else None
        )
        self._release()
        self._leave_mock_mode = leave_mock_mode
        self.parser = parser
        self.config = config

        loaded = False
        try:
            if not self._validate_configuration():
                return False
            if config.execution_settings.headless:
                self._leave_headless_mode = use_headless_mode()
            self._navigation.load(config, data)
            self._refuse_unchecked_expectations()
            self._warn_of_unusable_actions()
            self.reset()
            loaded = True
        finally:
            if not loaded:
                # The refused configuration must not run, and the old one is gone
                self._forget_configuration()

        # Skip HAL pre-initialization to avoid blocking on Windows
        # HAL backends will be lazily initialized on first use during execution
        # This prevents freezing when loading configs after running automation
        print("HAL backends will be initialized on first use")

        # Initialize scheduler if schedules exist
        if config.schedules:
            print(f"Initializing scheduler with {len(config.schedules)} schedules...")
            self.scheduler_executor = SchedulerExecutor(
                runner=self,
                active_states=self._active_states,
                schedules=config.schedules,
                gate=self._gate,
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
        state_keys = state_ids | {s.name for s in self.config.states}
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

        for schedule in self.config.schedules:
            if schedule.workflow_id not in workflow_ids:
                errors.append(
                    f"Schedule {schedule.id} references unknown workflow: {schedule.workflow_id}"
                )
            for state_key in schedule.states_named():
                if state_key not in state_keys:
                    errors.append(
                        f"Schedule {schedule.id} references unknown state: {state_key}"
                    )

        if self.config.execution_settings.execution_mode == "screenshot":
            errors.append("Only the desktop runner has the execution mode 'screenshot'")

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

    def _active_states(self) -> set[str]:
        """The names and the IDs of the active states."""
        names = set(navigation_api.get_active_states())
        states = self.config.states if self.config else []
        return names | {state.id for state in states if state.name in names}

    def _refuse_unchecked_expectations(self) -> None:
        """Refuse the configuration if a workflow expects what no run could check.

        Raises:
            ValueError: Names every such expectation and its workflow
        """
        assert self.config is not None
        state_names = {state.name for state in self.config.states}
        if problems := [
            f"workflow '{workflow.name}': {problem}"
            for workflow in self.config.workflow_map.values()
            for problem in refusals(workflow, state_names)
        ]:
            raise ValueError("; ".join(problems))

    def _warn_of_unusable_actions(self) -> None:
        """Name the actions that are bound to fail, before any workflow runs."""
        assert self.config is not None
        for workflow in self.config.workflow_map.values():
            for action in workflow.actions:
                if get_executor_class(action.type) is None:
                    problems = [f"unknown action type {action.type}"]
                elif action.type not in ACTION_CONFIG_MAP:
                    continue
                else:
                    try:
                        get_typed_config(action)
                        continue
                    except ValidationError as e:
                        problems = describe_problems(e)
                print(
                    f"Warning: action {action.id} of workflow {workflow.id} cannot run: "
                    + "; ".join(problems)
                )

    def request_stop(self) -> bool:
        """End the current run before its next action. Any thread may call this.

        The action that is running finishes. The next one, however deeply nested, does
        not start, and the run has failed.

        A run that waits for a stopped one does not begin any more, and a schedule does
        not repeat a run that failed. Its later runs go on; stop_scheduler() ends those.

        Returns:
            False if none of these is under way. A later run is not stopped.
        """
        stopping = self._gate.stop()
        if stopping:
            print("Stop requested - execution will stop before the next action")
        else:
            print("Stop requested, but nothing is running")
        return stopping

    @contextmanager
    def _running(
        self, stop: threading.Event | None = None
    ) -> Iterator[threading.Event]:
        """Run a workflow in the body of the with statement, and no other meanwhile.

        Args:
            stop: The event that asks the run to stop, by default a new one

        Yields:
            The event that asks the run to stop

        Raises:
            RuntimeError: If no workflow of the configuration can run now
        """
        with self._gate.run(stop) as stop:
            if not self.config:
                raise RuntimeError("No configuration loaded")
            simulated = self.config.execution_settings.execution_mode == "mock"
            with nullcontext() if simulated else real_run():
                yield stop

    def run(
        self,
        process_id: str,
        monitor_index: int | None = None,
        timeout: float | None = None,
        stop: threading.Event | None = None,
    ) -> bool:
        """Run a workflow, and tell whether it succeeded.

        It did if every action that ran succeeded or, if the workflow has a success
        criterion, if the run went on to its end and met that.

        Args:
            process_id: ID of the workflow/process to execute.
                Named 'process_id' for backward compatibility with v1.0.0.
            monitor_index: Index of monitor to run automation on (0-based)
            timeout: Seconds after which no action starts any more
            stop: Ends the run before its next action when set, as request_stop does

        Returns:
            False if it did not succeed. Without a success criterion any failed action
            has that effect, also when an error connection or the failure strategy let
            the run go on. False too if the workflow could not run, because another one
            is running for example, or request_stop ended it
        """
        try:
            with self._running(stop) as stop:
                assert self.config is not None
                workflow = self.config.workflow_map.get(process_id)
                if workflow is None:
                    print(f"Workflow '{process_id}' not found in configuration")
                    return False
                print(f"\n=== Running workflow: {workflow.name} ===\n")
                summary = self._execute(workflow, stop, monitor_index, timeout)
                active_states = navigation_api.get_active_states()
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

        if summary["unmet_criterion"]:
            print(f"The workflow failed: {summary['unmet_criterion']}")
        for failure in summary["errors"]:
            print(f"Action {failure['action_id']} failed: {failure['error']}")
        for failure in summary["tolerated_errors"]:
            print(f"Tolerated: {failure['action_id']} failed: {failure['error']}")
        print("\n=== Execution Complete ===")
        print(f"Active states: {active_states}")
        return bool(summary["success"])

    def execute_workflow(
        self,
        workflow: Workflow,
        monitor_index: int | None = None,
        timeout: float | None = None,
        hook: ExecutionHook | None = None,
        stop: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Run a workflow from its initial states and return its execution summary.

        It sees no variables of a workflow run before it. If the one before was asked
        to stop, this waits until it has.

        Args:
            workflow: Workflow of the loaded configuration
            monitor_index: Index of monitor to run automation on (0-based)
            timeout: Seconds after which no action starts any more
            hook: Is told of every action of the workflow
            stop: Ends the run before its next action when set, as request_stop does

        Returns:
            Summary of GraphExecutor.execute()

        Raises:
            ValueError: If the workflow cannot be walked, or is of another
                configuration
            RuntimeError: If no workflow can run now, because another one is running
                for example
        """
        with self._running(stop) as stop:
            assert self.config is not None
            if self.config.workflow_map.get(workflow.id) is not workflow:
                raise ValueError(
                    f"workflow '{workflow.name}' is not of the loaded configuration"
                )
            return self._execute(workflow, stop, monitor_index, timeout, hook)

    def _execute(
        self,
        workflow: Workflow,
        stop: threading.Event,
        monitor_index: int | None = None,
        timeout: float | None = None,
        hook: ExecutionHook | None = None,
    ) -> dict[str, Any]:
        action_executor = self.reset(workflow.initial_state_ids).action_executor
        if monitor_index is not None:
            # Of the new state executor, so not before the reset
            self.monitor_index = monitor_index
            self._configure_monitor(monitor_index)
        action_executor.context.stop_event = stop
        if timeout is not None:
            action_executor.context.deadline = time.monotonic() + timeout

        graph_executor = GraphExecutor(workflow, action_executor)
        if hook:
            graph_executor.add_hook(hook)
        with action_executor.context.inside_workflow(workflow):
            summary: dict[str, Any] = graph_executor.execute()["summary"]
        return summary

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
        """Let the schedules of the configuration run by themselves.

        Returns:
            False if there are none, or no configuration is loaded
        """
        if not self.scheduler_executor:
            print("No scheduler initialized")
            return False

        self.scheduler_executor.start()
        print("Scheduler started")
        return True

    def stop_scheduler(self):
        """End all schedules, and a workflow of theirs before its next action.

        Returns:
            False if there are none, or no configuration is loaded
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
        """Give back what the configuration took. Nothing can run until another loads.

        A run in progress is stopped, and waited for. If it calls this itself, or its
        action does not end, the configuration is given back when it ends.
        """
        self._gate.when_stopped(self._release)

    def _release(self) -> None:
        if self.scheduler_executor:
            try:
                self.scheduler_executor.shutdown()
            except (RuntimeError, OSError) as e:
                logger.error(f"Error shutting down scheduler: {e}")
            self.scheduler_executor = None

        self._forget_configuration()
        self.parser.cleanup()

    def _forget_configuration(self) -> None:
        if self.state_executor:
            self.state_executor.close()
        self._navigation.unload()
        self.config = None
        self.state_executor = None
        if self._leave_mock_mode:
            self._leave_mock_mode()
            self._leave_mock_mode = None
        if self._leave_headless_mode:
            self._leave_headless_mode()
            self._leave_headless_mode = None

    def __del__(self):
        """Destructor to ensure cleanup on object destruction."""
        try:
            self.cleanup()
        except (RuntimeError, OSError, ImportError):
            # OK to silently ignore cleanup errors in destructor. At the end of the
            # interpreter nothing can be imported any more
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
            "active_states": navigation_api.get_active_states(),
        }

        # Add scheduler info if available
        if self.scheduler_executor:
            summary["scheduler"] = self.get_scheduler_statistics()

        return summary
