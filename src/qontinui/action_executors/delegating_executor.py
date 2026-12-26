"""Delegating action executor that routes to specialized executors.

This module provides the main ActionExecutor that delegates execution to specialized
command pattern executors via the registry pattern.
"""

import logging
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from pydantic import ValidationError

from ..actions.control_flow import BreakLoop, ContinueLoop, inside_loop
from ..config import Action, get_typed_config
from ..exceptions import ActionExecutionError
from ..hal.services.accessibility_session import AccessibilitySession
from ..wrappers import Keyboard, Mouse, Screen, TimeWrapper
from .base import ExecutionContext
from .registry import create_executor, get_registered_action_types

logger = logging.getLogger(__name__)

_CONTROL_FLOW_TYPES = {"LOOP", "IF", "SWITCH", "TRY_CATCH", "BREAK", "CONTINUE"}


@dataclass(frozen=True)
class ActionOutcome:
    """How one action ended."""

    success: bool
    error: Exception | None = None
    """What the last attempt raised, or None if it raised nothing."""


def _cause(error: Exception) -> Exception:
    """The exception an executor wrapped in its ActionExecutionError, if any."""
    if isinstance(error, ActionExecutionError) and isinstance(
        error.__cause__, Exception
    ):
        return error.__cause__
    return error


class DelegatingActionExecutor:
    """Main action executor that delegates to specialized executors.

    Key responsibilities:
    - Action validation via get_typed_config
    - Retry logic with configurable attempts
    - Pre/post action pauses
    - Event emission for monitoring
    - Cross-cutting concerns

    Delegated responsibilities:
    - Actual action execution (to specialized executors)
    - Action-specific logic (click, type, find, etc.)

    Attributes:
        config: Parsed automation configuration containing states, workflows, images.
        state_executor: Reference to StateExecutor for GO_TO_STATE navigation.
        defaults: Default action configuration from system settings.
        context: Shared execution context passed to all specialized executors.
            Contains last_action_result with complete ActionResult objects.

    Example:
        >>> config = ConfigParser().parse_file("automation.json")
        >>> executor = DelegatingActionExecutor(config)
        >>> action = Action(type="CLICK", config={"x": 100, "y": 200})
        >>> success = await executor.execute_action(action)
    """

    def __init__(
        self,
        config: Any,  # QontinuiConfig
        state_executor: Any | None = None,
        workflow_executor: Any | None = None,
    ) -> None:
        """Initialize DelegatingActionExecutor.

        Args:
            config: Parsed automation configuration
            state_executor: Optional state executor for GO_TO_STATE navigation
            workflow_executor: Optional reference to workflow executor for RUN_WORKFLOW
        """
        self.config = config
        self.state_executor = state_executor
        self.workflow_executor = workflow_executor

        # Get action defaults configuration
        self.defaults = self._create_defaults()

        # Initialize wrappers (HAL components)
        self.time_wrapper = TimeWrapper()
        self.mouse_wrapper = Mouse()
        self.keyboard_wrapper = Keyboard()
        self.screen_wrapper = Screen()

        # Initialize variable context and executors for control flow and data operations
        from ..actions.control_flow import ControlFlowExecutor
        from ..actions.data_operations import DataOperationsExecutor, VariableContext

        self.variable_context = VariableContext()
        self.data_operations_executor = DataOperationsExecutor(self.variable_context)

        # Create action executor callback for control flow
        async def action_executor_callback(action_id: str, variables: dict) -> dict:
            """Execute an action by ID with given variable context."""
            # Find the action in config
            for workflow in self.config.workflows:
                for action in workflow.actions:
                    if action.id == action_id:
                        # Update variable context before execution
                        for key, value in variables.items():
                            self.variable_context.set(key, value, "local")

                        # Execute the action
                        success = await self.execute_action(action)
                        return {"success": success}

            logger.warning(f"Action ID '{action_id}' not found in config")
            return {"success": False, "error": f"Action ID '{action_id}' not found"}

        # Create execution context for specialized executors
        self.context = ExecutionContext(
            # Configuration access
            config=self.config,
            defaults=self.defaults,
            # HAL components (wrappers)
            mouse=self.mouse_wrapper,
            keyboard=self.keyboard_wrapper,
            screen=self.screen_wrapper,
            time=self.time_wrapper,
            # Shared state - stores complete ActionResult objects
            last_action_result=None,
            variable_context=self.variable_context,
            state_executor=self.state_executor,
            # Sub-executors for control flow and data operations
            control_flow_executor=None,  # Set below: it needs this context
            data_operations_executor=self.data_operations_executor,
            # Workflow execution
            workflow_executor=self.workflow_executor,
            execute_action=self.execute_action,
            # Event emission functions
            emit_event=self._emit_event,
            emit_action_event=self._emit_action_event,
            emit_image_recognition_event=self._emit_image_recognition_event,
            accessibility=AccessibilitySession(),
        )

        self.control_flow_executor = ControlFlowExecutor(
            action_executor=action_executor_callback,
            variables=self.variable_context.get_all_variables(),
            action_context=self.context,
        )
        self.context.control_flow_executor = self.control_flow_executor

        logger.info(
            f"DelegatingActionExecutor initialized with "
            f"{len(get_registered_action_types())} registered action types"
        )

    def close(self) -> None:
        """Release what the executor holds open: its accessibility connections."""
        if self.context.accessibility is not None:
            self.context.accessibility.close()

    def _create_defaults(self) -> SimpleNamespace:
        """Create default configuration for actions.

        Returns:
            SimpleNamespace with mouse and keyboard defaults
        """
        return SimpleNamespace(
            mouse=SimpleNamespace(
                click_hold_duration=50,  # ms
                click_release_delay=100,  # ms
                click_safety_release=True,
                safety_release_delay=0.05,  # seconds (50ms) - used directly without ms conversion
                drag_default_duration=1.0,  # seconds
                drag_start_delay=0.1,  # seconds
                drag_end_delay=0.1,  # seconds
            ),
            keyboard=SimpleNamespace(
                key_press_duration=50,  # ms
            ),
        )

    async def execute_action(self, action: Action) -> bool:
        """Execute a single automation action, and answer only whether it succeeded.

        Args:
            action: Action object containing type, configuration, and execution parameters

        Returns:
            bool: True if action executed successfully within retry attempts,
                False if all attempts failed. run_action() also tells why.
        """
        return (await self.run_action(action)).success

    async def run_action(self, action: Action) -> ActionOutcome:
        """Execute a single automation action with retry logic.

        Handles the complete lifecycle of action execution including:
        - Action validation via get_typed_config
        - Pre-action pauses
        - Retry logic with configurable attempts
        - Delegation to specialized executors
        - Post-action pauses
        - Event emission for real-time monitoring

        Args:
            action: Action object containing type, configuration, and execution parameters

        Returns:
            Whether the action succeeded within its retry attempts, and if not,
            the last attempt's exception

        Raises:
            BreakLoop, ContinueLoop: For the loop that encloses the action

        Example:
            >>> action = Action(
            ...     id="click_1",
            ...     type="CLICK",
            ...     config={"target": {"type": "coordinates", "coordinates": {"x": 100, "y": 200}}},
            ...     execution={"retryCount": 3, "continueOnError": False}
            ... )
            >>> outcome = await executor.run_action(action)
        """
        import time

        if self.context.is_past_deadline():
            return self._not_started()

        action_start_time = time.time()
        logger.debug(
            f"[TIMING] Action {action.type} (ID: {action.id}) started at {action_start_time:.3f}"
        )
        logger.info(f"Executing action: {action.type} (ID: {action.id})")

        # Validate action configuration using Pydantic schemas
        typed_config = None
        try:
            typed_config = get_typed_config(action)
            logger.debug(f"Action config validated: {type(typed_config).__name__}")
        except ValidationError as e:
            # Without the values, which may be secret
            problems = "\n".join(
                f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
                for error in e.errors()
            )
            logger.error(f"Action config validation failed: {problems}")
            self._emit_action_event(
                action.type,
                action.id,
                False,
                {"error": f"Validation failed: {problems}"},
            )
            invalid = ActionExecutionError(
                action_type=action.type,
                reason=f"Validation failed: {problems}",
                action_id=action.id,
            )
            return ActionOutcome(success=False, error=invalid)
        except ValueError as e:
            logger.warning(
                f"Unknown action type {action.type}, continuing without validation: {e}"
            )
            typed_config = None

        # Extract action details for logging
        action_details = {"config": action.config}

        # Get pause settings from base config
        pause_before = 0
        pause_after = 0
        if action.base:
            pause_before = action.base.pause_before_begin or 0
            pause_after = action.base.pause_after_end or 0
            logger.debug(
                "[PAUSE_DEBUG] Action %s has base: pause_before=%dms, pause_after=%dms",
                action.type,
                pause_before,
                pause_after,
            )
            logger.info(
                f"[PAUSE] Action {action.type} (ID: {action.id}) base settings: pause_before={pause_before}ms, pause_after={pause_after}ms"
            )
            logger.debug(
                f"[PAUSE] Action {action.type} base settings: pause_before={pause_before}ms, pause_after={pause_after}ms"
            )
        else:
            logger.debug("[PAUSE_DEBUG] Action %s has NO base settings", action.type)
            logger.debug(f"[PAUSE] Action {action.type} has no base settings")

        # Pause before action if specified
        if pause_before > 0:
            logger.debug(f"Waiting {pause_before}ms before action")
            self.time_wrapper.wait(pause_before / 1000.0)

        # Get retry count from execution settings
        # Note: Model-based GUI automation always continues on error - no stop-on-failure option
        retry_count = 0
        if action.execution:
            retry_count = action.execution.retry_count or 0

        logger.debug(f"Retry config: retry_count={retry_count}")

        # Retry logic: initial attempt + retry_count additional attempts on failure
        total_attempts = 1 + retry_count
        logger.debug(f"Starting retry loop: total_attempts={total_attempts}")

        for attempt in range(total_attempts):
            if self.context.is_past_deadline():
                return self._not_started()
            logger.debug(f"Retry attempt {attempt + 1}/{total_attempts}")
            try:
                # Delegate to specialized executor via registry
                result = await self._delegate_to_executor(action, typed_config)
                logger.debug(
                    f"Action {action.type} (ID: {action.id}) returned "
                    f"{type(result).__name__} {bool(result)}"
                )

                if result:
                    # Add execution details if available
                    if isinstance(result, dict):
                        action_details.update(result)
                        logger.debug(f"Action returned details: {sorted(result)}")
                        result = True

                    # Emit success event
                    event_data = {**action_details, "attempts": attempt + 1}
                    logger.debug(f"Emitting success event with: {sorted(event_data)}")
                    self._emit_action_event(action.type, action.id, True, event_data)

                    # Pause after action if specified
                    if pause_after > 0:
                        logger.debug(
                            "[PAUSE_DEBUG] About to pause for %dms after %s",
                            pause_after,
                            action.type,
                        )
                        logger.info(
                            f"[PAUSE] Applying pause_after_end: {pause_after}ms ({pause_after / 1000.0}s) for action {action.type}"
                        )
                        logger.debug(f"Waiting {pause_after}ms after action")
                        self.time_wrapper.wait(pause_after / 1000.0)
                        logger.debug(
                            "[PAUSE_DEBUG] Completed pause for %s", action.type
                        )
                        logger.info(
                            f"[PAUSE] Completed pause_after_end for action {action.type}"
                        )

                    # Log action completion time
                    action_end_time = time.time()
                    action_duration = action_end_time - action_start_time
                    logger.debug(
                        f"[TIMING] Action {action.type} (ID: {action.id}) completed at {action_end_time:.3f}"
                    )
                    logger.debug(
                        f"[TIMING] Action {action.type} (ID: {action.id}) took {action_duration:.3f} seconds ({action_duration * 1000:.1f}ms)"
                    )

                    return ActionOutcome(success=True)

                # Action failed, retry if attempts remain
                if attempt < total_attempts - 1:
                    logger.info(
                        f"Action failed, retrying... (attempt {attempt + 2}/{total_attempts})"
                    )
                    self.time_wrapper.wait(1)

            except (BreakLoop, ContinueLoop):
                # The action did its part; the enclosing loop does the rest
                self._emit_action_event(
                    action.type,
                    action.id,
                    True,
                    {**action_details, "attempts": attempt + 1},
                )
                raise

            except Exception as e:
                # Sanitize error message to remove unicode characters
                error_msg = str(e).encode("ascii", "replace").decode("ascii")
                logger.error(f"Error executing action: {error_msg}", exc_info=True)

                # Emit error event
                self._emit_action_event(
                    action.type,
                    action.id,
                    False,
                    {"error": error_msg, "attempts": attempt + 1},
                )

                # If this was the last attempt or we shouldn't continue on error, fail
                if attempt >= total_attempts - 1:
                    logger.error(
                        f"All {total_attempts} attempts failed for action {action.id}"
                    )
                    return ActionOutcome(success=False, error=_cause(e))

                # Otherwise, retry
                logger.info(
                    f"Retrying after error... (attempt {attempt + 2}/{total_attempts})"
                )
                self.time_wrapper.wait(1)

        # All attempts exhausted
        logger.error(f"Action {action.id} failed after {total_attempts} attempts")
        self._emit_action_event(
            action.type,
            action.id,
            False,
            {"error": "All retry attempts exhausted", "attempts": total_attempts},
        )
        return ActionOutcome(success=False)

    @staticmethod
    def _not_started() -> ActionOutcome:
        return ActionOutcome(
            success=False,
            error=TimeoutError("not started: the time limit was reached"),
        )

    async def _delegate_to_executor(self, action: Action, typed_config: Any) -> bool:
        """Delegate action execution to the appropriate specialized executor.

        This is the core delegation method that:
        1. Looks up the executor for the action type via registry
        2. Calls executor.execute()
        3. Executor can store ActionResult via context.update_last_action_result()

        Args:
            action: Action to execute
            typed_config: Validated configuration object for the action

        Returns:
            bool: True if action succeeded, False otherwise

        Raises:
            ActionExecutionError: If no executor is registered for the action type
        """
        # Get executor for action type via registry
        logger.debug(f"Looking up executor for action type: {action.type}")
        executor = create_executor(action.type, self.context)

        # Delegate execution to specialized executor
        logger.debug(f"Delegating to {executor.__class__.__name__}")
        if action.type in _CONTROL_FLOW_TYPES:
            return await executor.execute(action, typed_config)

        # Any other action, such as RUN_WORKFLOW, may run a workflow of its own,
        # whose BREAK must not end a loop of the workflow that called it
        token = inside_loop.set(False)
        try:
            return await executor.execute(action, typed_config)
        finally:
            inside_loop.reset(token)

    # Event emission methods (cross-cutting concern kept in delegating executor)

    def _emit_event(self, event_name: str, data: dict) -> None:
        """Emit event as JSON to stdout for Tauri to parse.

        Args:
            event_name: Name of the event
            data: Event data dictionary
        """
        import json

        event = {
            "type": "event",
            "event": event_name,
            "timestamp": self.time_wrapper.now().timestamp(),
            "sequence": 0,  # Can be managed by caller if needed
            "data": data,
        }
        # Output JSON events to stdout for Tauri IPC parsing
        # This is intentional stdout output for IPC, not debug logging
        print(json.dumps(event), flush=True)

    def _emit_image_recognition_event(self, data: dict) -> None:
        """Emit image recognition event.

        Args:
            data: Event data dictionary
        """
        self._emit_event("image_recognition", data)

    def _emit_action_event(
        self,
        action_type: str | None = None,
        action_id: str | None = None,
        success: bool | None = None,
        details: dict | None = None,
        data: dict | None = None,
        **kwargs,
    ) -> None:
        """Emit action execution event.

        Args:
            action_type: Type of action (e.g., "CLICK")
            action_id: Unique identifier for the action
            success: Whether the action succeeded
            details: Optional additional event details (legacy parameter)
            data: Optional additional event details (new parameter from base class)
            **kwargs: Additional keyword arguments for compatibility
        """
        # Support both 'details' and 'data' parameter names for compatibility
        event_data = {
            "action_type": action_type,
            "action_id": action_id,
            "success": success,
            "timestamp": time.time(),
        }
        if details:
            event_data.update(details)
        if data:
            event_data.update(data)
        self._emit_event("action_execution", event_data)
