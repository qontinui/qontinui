"""Delegating action executor that routes to specialized executors.

This module provides the main ActionExecutor that delegates execution to specialized
command pattern executors via the registry pattern.
"""

import logging
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel, ValidationError

from ..actions.control_flow import (
    BreakLoop,
    ContinueLoop,
    describe_failures,
    loop_iterators,
)
from ..config import Action, get_typed_config
from ..exceptions import ActionExecutionError
from ..hal.services.accessibility_session import AccessibilitySession
from ..wrappers import Keyboard, Mouse, Screen, TimeWrapper
from .base import ActionOutcome, ExecutionContext, failure_reason
from .registry import create_executor, get_registered_action_types

logger = logging.getLogger(__name__)

_CONTROL_FLOW_TYPES = {"LOOP", "IF", "SWITCH", "TRY_CATCH", "BREAK", "CONTINUE"}


def _cause(error: Exception) -> Exception:
    """The exception an executor wrapped in its ActionExecutionError, if any."""
    if isinstance(error, ActionExecutionError) and isinstance(
        error.__cause__, Exception
    ):
        return error.__cause__
    return error


def _as_json(value: object) -> Any:
    """Write a model in an event as a workflow in JSON has it, for json.dumps().

    Defaults but the type are left out, as a target that names a port means another tree
    than one with the default port. Nothing else is written, as its text could be a secret
    or hide a mistake.
    """
    if isinstance(value, BaseModel):
        copy = value.model_copy(deep=True)
        _set_types(copy)
        # A warning would show the value that does not fit
        return copy.model_dump(mode="json", by_alias=True, exclude_unset=True, warnings=False)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _set_types(value: object) -> None:
    """Have the types of a model, and of the models in it, count as given."""
    if isinstance(value, BaseModel):
        if "type" in type(value).model_fields:
            value.model_fields_set.add("type")
        _set_types([*value.__dict__.values(), value.model_extra])
    elif isinstance(value, dict):
        _set_types([*value.values()])
    elif isinstance(value, list | tuple | set | frozenset):
        for item in value:
            _set_types(item)


# The settings for every action hold for the actions inside these, not for these too
_RUNS_OTHER_ACTIONS = _CONTROL_FLOW_TYPES | {"RUN_WORKFLOW", "GO_TO_STATE"}

# A failed attempt of these only looked or waited, so another one repeats nothing
_WITHOUT_EFFECT = {
    "FIND",
    "FIND_STATE",
    "FIND_STATE_IMAGE",
    "EXISTS",
    "VANISH",
    "WAIT",
    "SCREENSHOT",
}

_RETRY_PAUSE_S = 1.0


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
        # By action ID, the error of the last failure event that was emitted
        self._reported_errors: dict[str | None, str] = {}

        # Whether an action began, so that the next one waits
        self._has_acted = False

        # Get action defaults configuration
        self.defaults = self._create_defaults()

        # Initialize wrappers (HAL components)
        self.time_wrapper = TimeWrapper()
        self.mouse_wrapper = Mouse()
        self.keyboard_wrapper = Keyboard()
        self.screen_wrapper = Screen()

        # Initialize variable context and executor for data operations
        from ..actions.data_operations import DataOperationsExecutor, VariableContext

        self.variable_context = VariableContext()
        self.data_operations_executor = DataOperationsExecutor(self.variable_context)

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
            # Sub-executor for data operations
            data_operations_executor=self.data_operations_executor,
            # Workflow execution
            workflow_executor=self.workflow_executor,
            run_action=self.run_action,
            # Event emission functions
            emit_event=self._emit_event,
            emit_action_event=self._emit_action_event,
            emit_image_recognition_event=self._emit_image_recognition_event,
            accessibility=AccessibilitySession(),
        )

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
            why the last attempt failed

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
        context = self.context
        limit = context.waits_until
        signal: BreakLoop | ContinueLoop | None = None
        try:
            outcome = await self._with_retries(action)
        except (BreakLoop, ContinueLoop) as e:
            signal = e
            raise
        finally:
            if context.waits_until != limit:
                # What its own timeout cut short is an ordinary failure around it
                context.cut_short = False
                if signal:
                    signal.errors = [{**e, "cut_short": False} for e in signal.errors]
            context.waits_until = limit
        if outcome.success:
            context.cut_short = False
            return outcome
        outcome = replace(outcome, cut_short=context.cut_short)
        if context.halt_reason():
            # Whatever it says itself, a stop may have made it fail
            return replace(outcome, halted=True)
        if not context.cut_short:
            return outcome
        if limit == context.finally_limit:
            # The other finally actions still run
            return replace(outcome, goes_on=True)
        return replace(outcome, halted=True)

    async def _with_retries(self, action: Action) -> ActionOutcome:
        """Run the action as run_action() does, without a look at why the run is over."""
        import time

        self.context.cut_short = False
        if halted := self._why_none_may_start(action):
            return self._not_started(halted)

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
        action_details: dict[str, Any] = {"config": action.config}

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

        settings = getattr(self.config, "execution_settings", None)
        runs_others = action.type in _RUNS_OTHER_ACTIONS
        if settings and settings.action_delay and not runs_others:
            if self._has_acted:
                self._pause(settings.action_delay / 1000.0)
            self._has_acted = True

        # Pause before action if specified
        if pause_before > 0:
            logger.debug(f"Waiting {pause_before}ms before action")
            self._pause(pause_before / 1000.0)

        if halted := self._why_none_may_start(action):
            return self._not_started(halted)

        limit_around = self.context.waits_until
        self.context.limit_waits(action.execution.timeout if action.execution else None)
        self.context.partly_done = None

        # The action's own retry count, else that of the configuration, which must not
        # repeat what a failed attempt did, a wait for a target, nor a search that
        # can never succeed
        retry_count = action.execution.retry_count if action.execution else None
        is_own = retry_count is not None
        may_repeat = is_own or action.type in _WITHOUT_EFFECT
        if retry_count is None and settings:
            retry_count = settings.default_retry_count
        retry_count = retry_count or 0
        handling = getattr(typed_config, "error_handling", None)
        if handling and handling.on_error == "retry":
            retry_count = handling.retries_or(retry_count)
            is_own = may_repeat = True

        logger.debug(f"Retry config: retry_count={retry_count}")

        # Retry logic: initial attempt + retry_count additional attempts on failure
        total_attempts = 1 + retry_count
        logger.debug(f"Starting retry loop: total_attempts={total_attempts}")

        outcome = ActionOutcome(success=False)
        for attempt in range(total_attempts):
            if attempt > 0:
                if not self.context.halt_reason():
                    self._pause(_RETRY_PAUSE_S)
                if halted := self.context.halt_reason():
                    return replace(outcome, error=outcome.error or halted)
                self.context.attempt_began = None
            self._reported_errors.pop(action.id, None)
            self.context.cut_short = False
            self.context.waited_in_vain = False
            self.context.search_failed_for_good = False
            logger.debug(f"Retry attempt {attempt + 1}/{total_attempts}")
            try:
                # Delegate to specialized executor via registry
                result = await self._delegate_to_executor(action, typed_config)
                logger.debug(
                    f"Action {action.type} (ID: {action.id}) returned "
                    f"{type(result).__name__} {bool(result)}"
                )
                outcome = self._outcome_of(action, result)

                if outcome.success:
                    # Add execution details if available
                    if isinstance(result, dict):
                        action_details.update(result)
                        logger.debug(f"Action returned details: {sorted(result)}")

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
                        # Its own timeout is for what comes before
                        self.context.waits_until = limit_around
                        self._pause(pause_after / 1000.0)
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

                    return outcome

                is_enough = not is_own and (
                    self.context.waited_in_vain or self.context.search_failed_for_good
                )
                is_last = attempt == total_attempts - 1
                may_repeat_this = may_repeat or outcome.did_nothing
                if (
                    is_last
                    or is_enough
                    or not may_repeat_this
                    or self._is_out_of_time(action)
                ):
                    total_attempts = attempt + 1
                    break

                logger.info(
                    f"Action failed, retrying... (attempt {attempt + 2}/{total_attempts})"
                )

            except (BreakLoop, ContinueLoop) as signal:
                # The action did its part; the enclosing loop does the rest
                if signal.errors:
                    action_details["error"] = describe_failures(signal.errors)
                self._emit_action_event(
                    action.type,
                    action.id,
                    not signal.errors,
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

                outcome = ActionOutcome(success=False, error=_cause(e))
                if (
                    attempt >= total_attempts - 1
                    or not may_repeat
                    or self._is_out_of_time(action)
                ):
                    logger.error(
                        f"Action {action.id} failed after {attempt + 1} attempts"
                    )
                    return outcome

                # Otherwise, retry
                logger.info(
                    f"Retrying after error... (attempt {attempt + 2}/{total_attempts})"
                )

        # All attempts exhausted
        logger.error(f"Action {action.id} failed after {total_attempts} attempts")
        self._emit_action_event(
            action.type,
            action.id,
            False,
            {
                "error": (
                    failure_reason(outcome.error)
                    if outcome.error
                    else "All retry attempts exhausted"
                ),
                "attempts": total_attempts,
            },
        )
        return outcome

    def _not_started(self, halted: Exception) -> ActionOutcome:
        self.context.cut_short = not self.context.halt_reason()
        return ActionOutcome(
            success=False, error=type(halted)(f"not started: {halted}"), started=False
        )

    def _why_none_may_start(self, action: Action) -> Exception | None:
        """Why this action may not start, or None if it may.

        After the timeout of an action around it none may. BREAK and CONTINUE may: they
        only say that an iteration is over. So may finally actions, which release what
        the action holds.
        """
        context = self.context
        if halted := context.halt_reason():
            return halted
        if action.type in ("BREAK", "CONTINUE") or context.may_try_again_in(0):
            return None
        if context.waits_until == context.finally_limit:
            return None
        return TimeoutError("the timeout of an action around it is over")

    def _is_out_of_time(self, action: Action) -> bool:
        """Whether the timeout of the action would be over before another attempt."""
        if self.context.may_try_again_in(_RETRY_PAUSE_S):
            return False
        logger.info(f"Action {action.id}: its timeout allows no other attempt")
        return True

    def _pause(self, seconds: float) -> None:
        """Wait between actions, no longer than the run and the actions around may."""
        seconds = self.context.within_time_limit(seconds)
        seconds = self.context.within_action_timeout(seconds)
        self.time_wrapper.wait(seconds, self.context.stop_event)

    def _outcome_of(self, action: Action, result: Any) -> ActionOutcome:
        """The outcome that an executor's answer means.

        Args:
            action: The action that was executed
            result: ActionOutcome, or something true if the action succeeded
        """
        if isinstance(result, ActionOutcome):
            return result
        reported = self._reported_errors.get(action.id)
        if result or reported is None:
            return ActionOutcome(success=bool(result))
        return ActionOutcome(
            success=False,
            error=ActionExecutionError(
                action_type=action.type, reason=reported, action_id=action.id
            ),
        )

    async def _delegate_to_executor(
        self, action: Action, typed_config: Any
    ) -> bool | ActionOutcome:
        """Delegate action execution to the appropriate specialized executor.

        This is the core delegation method that:
        1. Looks up the executor for the action type via registry
        2. Calls executor.execute()
        3. Executor can store ActionResult via context.update_last_action_result()

        Args:
            action: Action to execute
            typed_config: Validated configuration object for the action

        Returns:
            What the executor answered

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
        token = loop_iterators.set(None)
        try:
            return await executor.execute(action, typed_config)
        finally:
            loop_iterators.reset(token)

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
        print(json.dumps(event, default=_as_json), flush=True)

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
        if success is False:
            error = (details or {}).get("error") or (data or {}).get("error")
            if error:
                self._reported_errors[action_id] = str(error)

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
