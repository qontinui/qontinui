"""Base action executor for the command pattern refactoring.

This module provides the base class and execution context for all specialized
action executors, replacing the monolithic ActionExecutor god class.
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config.schema import Action
from ..control import ExecutionStoppedException
from ..exceptions import ActionExecutionError

if TYPE_CHECKING:
    from ..actions.action_result import ActionResult
    from ..hal.services.accessibility_session import AccessibilitySession

logger = logging.getLogger(__name__)

MAX_NESTED_WORKFLOWS = 50
"""How many workflows may be under way at once, each called by the one before."""


@dataclass(frozen=True)
class ChildRun:
    """How an action ended that a control-flow action ran itself."""

    outcome: ActionOutcome
    goes_on: bool
    """Whether the run went on after it. True if it succeeded."""


@dataclass(frozen=True)
class ActionOutcome:
    """How one action ended."""

    success: bool
    error: Exception | None = None
    """Why the last attempt failed, or None if it did not or gave no reason."""

    branch: str | None = None
    """Output that the action chose: "true" or "false", "case_N" or "default"."""

    children: Mapping[str, ChildRun] = field(default_factory=dict)
    """By ID, the last run of each action that this one ran itself."""

    tolerated: tuple[dict[str, str], ...] = ()
    """Failures inside the action that do not make it fail: "action_id", "error"."""

    goes_on: bool = False
    """Whether it failed only by failures inside it after which the run went on."""

    did_nothing: bool = False
    """Whether it failed without any effect, so that trying again repeats nothing."""

    started: bool = True
    """False if the run was over before the action began."""

    halted: bool = False
    """Whether the run was over when it had failed, by a stop or the time limit, or the
    timeout of an action around it cut it short: no loop, error connection or setting
    makes up for such a failure."""

    cut_short: bool = False
    """Whether it failed because the timeout of an action around it ended it or kept
    something in it from starting."""

    def __bool__(self) -> bool:
        """True if it succeeded, as the plain answer of an executor is."""
        return self.success


class TargetNotFoundError(RuntimeError):
    """An action did nothing, because its target is not there."""

    def __init__(self, target: Any, limit_ms: int | None = None) -> None:
        """Describe the target.

        Args:
            target: Target configuration
            limit_ms: How long it was looked for, if the timeout of the action ended
                that before the timeout of the target
        """
        names: list[str] = []
        for name in ("region_id", "location_id", "image_id", "text"):
            names += filter(None, [getattr(target, name, None)])
        if getattr(target, "type", None) == "accessibility":
            roles = target.role if isinstance(target.role, list) else [target.role]
            wanted = (target.ref, *roles, target.name, target.name_contains)
            names += [str(getattr(part, "value", part)) for part in wanted if part]
        for ids in ("image_ids", "string_ids"):
            names += getattr(target, ids, None) or []
        options = getattr(target, "search_options", None)
        timeout = options and options.timeout
        minimum = options and options.min_matches
        within = f" with a timeout of {timeout} ms" if timeout else ""
        if limit_ms is not None:
            within = f" in the {limit_ms} ms that the timeout of the action left"
        super().__init__(
            f"the {getattr(target, 'type', 'given')} target was not found"
            + (f" at least {minimum} times" if minimum and minimum > 1 else "")
            + within
            + (f": {', '.join(names)}" if names else "")
        )


def failure_reason(error: Exception) -> str:
    """What went wrong, without the wording that says which action it was."""
    if isinstance(error, ActionExecutionError):
        return str(error.context["reason"])
    return str(error) or type(error).__name__


@dataclass
class ExecutionContext:
    """Shared context for all action executors.

    This context provides access to all dependencies needed by action executors,
    including HAL components, configuration, state management, and event emission.

    The context stores complete ActionResult objects from executions, enabling
    subsequent actions to access all matches and execution details, not just
    a single location.
    """

    # Configuration access
    config: Any  # QontinuiConfig
    defaults: Any  # SimpleNamespace with timing defaults

    # HAL components (wrappers)
    mouse: Any  # Mouse wrapper
    keyboard: Any  # Keyboard wrapper
    screen: Any  # Screen wrapper
    time: Any  # TimeWrapper

    # Shared state - stores complete action results
    last_action_result: ActionResult | None
    variable_context: Any  # VariableContext
    state_executor: Any | None  # StateExecutor

    # Sub-executor for data operations
    data_operations_executor: Any  # DataOperationsExecutor

    # Workflow execution (for RUN_WORKFLOW action and navigation)
    workflow_executor: Any | None  # Reference to main workflow executor
    run_action: Callable[
        [Action], Awaitable[ActionOutcome]
    ]  # Callback to run nested actions

    # Event emission functions
    emit_event: Callable[[str, dict], None]
    # emit_action_event signature: (action_type, action_id, success, data)
    emit_action_event: Callable[[str, str, bool, dict], None]
    emit_image_recognition_event: Callable[[dict], None]

    # Finds, clicks and types into the elements of accessibility targets
    accessibility: AccessibilitySession | None = field(default=None)

    # The browser page element that typing goes to: the one clicked last or, when
    # the last click was not in a page, found last. The keyboard could reach
    # another window.
    page_field: ActionResult | None = field(default=None)
    page_field_clicked: bool = field(default=False)

    # The last FIND looked for an element of a browser page and did not find it
    page_field_missed: bool = field(default=False)

    # The last click or typing was in a browser page
    page_has_focus: bool = field(default=False)

    # What a click without a target is meant for: the result last found or clicked,
    # or None after the mouse went to a point on the screen
    pointed_at: ActionResult | None = field(default=None)

    # Project configuration
    project_root: Path | None = field(default=None)  # Root directory for code loading

    # Multi-monitor support
    monitor_index: int | None = field(default=None)  # Current target monitor (0-based)

    # time.monotonic() after which no action starts, however deeply nested
    deadline: float | None = field(default=None)

    # Until when the action under way may wait and try again, by the clock of `time`
    waits_until: datetime | None = field(default=None)

    # When the action under way began if it has a timeout, until its first wait: see
    # time_allowed()
    attempt_began: datetime | None = field(default=None)

    # A limit that is over does not keep the finally actions of a TRY_CATCH from
    # starting, if it is this one
    finally_limit: datetime | None = field(default=None)

    # Whether a timeout is why the action under way fails: its own or that of an action
    # around it. After run_action() only one around the action that ended counts
    cut_short: bool = field(default=False)

    # Once set, by any thread, no action starts, however deeply nested
    stop_event: threading.Event = field(default_factory=threading.Event)

    # The workflows under way, each called by the one before
    workflow_calls: list[Any] = field(default_factory=list)

    # Set once workflows are nested too deeply, which no error handling undoes:
    # going on would call them again at every level
    nesting_error: ExecutionStoppedException | None = field(default=None)

    # Whether the action under way waited for its target as long as its options say,
    # and did not find it
    waited_in_vain: bool = field(default=False)

    # Whether a search of the action under way failed in a way that looking again
    # cannot change, such as without an OCR engine
    search_failed_for_good: bool = field(default=False)

    # The matches that a failed attempt of the action under way was to act on, and how
    # many of them it did act on
    partly_done: tuple[list[ActionResult], int] | None = field(default=None)

    # How many matches the searches for targets have found so far
    matches_found: int = field(default=0)

    # What warn_once() has logged
    warnings_given: set[str] = field(default_factory=set)

    def warn_once(self, message: str) -> None:
        """Log a warning that a loop, a retry or a poll would repeat, only once a run."""
        if message not in self.warnings_given:
            self.warnings_given.add(message)
            logger.warning(message)

    @property
    def running_workflow(self) -> Any | None:
        """The innermost workflow under way, or None outside of any."""
        return self.workflow_calls[-1] if self.workflow_calls else None

    @contextmanager
    def inside_workflow(
        self, workflow: Any, arguments: Mapping[str, Any] | None = None
    ) -> Iterator[None]:
        """Run a workflow, with its own variables, in the body of the with statement.

        A calling workflow has its local variables back afterwards. Without a caller
        those of the workflow stay, so that they can be read after the run.

        Args:
            workflow: The workflow that the body runs
            arguments: Local variables that the caller passes to it

        Raises:
            ExecutionStoppedException: If too many workflows call each other
        """
        name = workflow.name
        calls = self.workflow_calls
        if len(calls) >= MAX_NESTED_WORKFLOWS:
            names = [call.name for call in calls]
            last_call = len(names) - 1 - names[::-1].index(name) if name in names else 0
            self.nesting_error = ExecutionStoppedException(
                f"workflows are nested more than {MAX_NESTED_WORKFLOWS} deep: "
                + " -> ".join(f"'{call}'" for call in [*names[last_call:], name])
            )
            raise self.nesting_error
        variables = self.variable_context
        callers = variables.start_workflow(workflow.variables, arguments)
        calls.append(workflow)
        try:
            yield
        finally:
            calls.pop()
            if calls:
                variables.local_vars = callers

    def limit_waits(self, timeout_ms: int | None) -> None:
        """Let the action under way wait and try again only for so long from now.

        An action inside another one has the limit of that one too.

        Args:
            timeout_ms: Its `execution.timeout`; None or 0 is no limit
        """
        self.attempt_began = None
        if timeout_ms:
            self.attempt_began = self.time.now()
            own = self.attempt_began + timedelta(milliseconds=timeout_ms)
            self.waits_until = min(own, self.waits_until or own)

    def within_action_timeout(self, seconds: float) -> float:
        """This long, or as long as the action may still wait if that is shorter."""
        if self.waits_until is None:
            return seconds
        left = (self.waits_until - self.time.now()).total_seconds()
        return float(max(0.0, min(seconds, left)))

    def time_allowed(self, seconds: float) -> float:
        """This long, or as long as a wait that starts now may take if that is shorter.

        The first wait of an action with a timeout counts from when the action began. So
        the time it takes to start does not shorten a wait as long as the timeout.
        """
        if self.waits_until is None:
            return seconds
        began = self.attempt_began or self.time.now()
        self.attempt_began = None
        left = (self.waits_until - began).total_seconds()
        return float(max(0.0, min(seconds, left)))

    def may_try_again_in(self, seconds: float) -> bool:
        """Whether the timeout of the action is not over yet after a wait this long."""
        if self.waits_until is None:
            return True
        return bool(self.time.now() + timedelta(seconds=seconds) < self.waits_until)

    def wait(self, seconds: float) -> None:
        """Wait as an action that takes this long, but no longer than until a stop.

        Raises:
            ExecutionStoppedException: If a stop was requested before the end
        """
        if not self.time.wait(seconds, self.stop_event):
            raise ExecutionStoppedException("a stop was requested")

    def within_time_limit(self, seconds: float) -> float:
        """This long, or as long as the run may still go on if that is shorter."""
        if self.deadline is None:
            return seconds
        return max(0.0, min(seconds, self.deadline - time.monotonic()))

    def halt_reason(self) -> Exception | None:
        """Why no action may start any more, or None if one may."""
        if self.nesting_error is not None:
            return self.nesting_error
        if self.stop_event.is_set():
            return ExecutionStoppedException("a stop was requested")
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return TimeoutError("the time limit was reached")
        return None

    def update_last_action_result(self, result: ActionResult | None) -> None:
        """Store complete action result for subsequent actions to reference.

        This method stores the full ActionResult object, preserving all matches
        and execution details. Subsequent actions can access any match from the
        result, not just the first/best one.

        Pass None to clear the last result (e.g., when FIND fails, to prevent
        subsequent CLICK from using stale data).

        Args:
            result: Complete ActionResult with all matches and execution data,
                    or None to clear.

        Example:
            # FIND action stores result with multiple matches
            result = ActionResultBuilder()
                .add_match(match1)
                .add_match(match2)
                .with_success(True)
                .build()
            context.update_last_action_result(result)

            # Later, CLICK action can access any match:
            # - result.matches[0] for best match
            # - result.matches[1] for second match
            # - result.matches for all matches

            # When FIND fails, clear the result:
            context.update_last_action_result(None)
        """
        self.last_action_result = result

    def note_find(self, result: ActionResult | None, in_page: bool) -> None:
        """Record what a FIND found.

        Args:
            result: What was found, or None
            in_page: It looked for an element of a browser page
        """
        self.pointed_at = result
        if not self.page_field_clicked:
            found_in_page = result and result.matches and not result.has_screen_position
            self.page_field = result if found_in_page else None
            self.page_field_missed = in_page and not found_in_page

    def note_press(self, element: ActionResult | None = None) -> None:
        """Record what a mouse button was pressed on, as typing goes there.

        Args:
            element: Result whose first match was clicked, or None for a point on
                the screen
        """
        in_page = element is not None and not element.has_screen_position
        self.page_field = element if in_page else None
        self.page_field_clicked = self.page_has_focus = in_page
        self.page_field_missed = False
        self.pointed_at = element

    def note_typing_in_page(self) -> None:
        """Record that a field of a browser page has the focus."""
        self.page_has_focus = True

    def note_focus_in_page(self) -> None:
        """Record that something in a browser page got the focus without this library.

        What it is is not known here, so typing needs a target until something is
        clicked. A FIND does not change that.
        """
        self.page_field, self.page_field_missed = None, False
        self.page_field_clicked = self.page_has_focus = True

    def forget_focus(self) -> None:
        """Forget where earlier actions put the focus, for a run that begins anew."""
        self.page_field, self.page_field_missed = None, False
        self.page_field_clicked = self.page_has_focus = False


class ActionExecutorBase(ABC):
    """Base class for all specialized action executors.

    Each executor handles one or more related action types (e.g., mouse actions,
    keyboard actions). Executors are focused classes that follow the Single
    Responsibility Principle.

    Attributes:
        context: Shared execution context with HAL, config, and state
    """

    def __init__(self, context: ExecutionContext) -> None:
        """Initialize with shared execution context.

        Args:
            context: Execution context containing all dependencies
        """
        self.context = context

    @abstractmethod
    async def execute(self, action: Action, typed_config: Any) -> bool | ActionOutcome:
        """Execute the action with validated configuration.

        This method contains the core logic for executing a specific action type.
        It should use the context to access HAL components and emit events.

        Args:
            action: Pydantic Action model with type, config, etc.
            typed_config: Type-specific validated configuration object

        Returns:
            Whether the action succeeded, or an ActionOutcome if there is more to
            tell. The error of an emitted failure is the reason for a plain False.

        Raises:
            ActionExecutionError: If action execution fails critically
        """
        pass

    @abstractmethod
    def get_supported_action_types(self) -> list[str]:
        """Get list of action types this executor handles.

        Returns:
            List of action type strings (e.g., ["CLICK", "DOUBLE_CLICK"])
        """
        pass

    def handles_action_type(self, action_type: str) -> bool:
        """Check if this executor handles the given action type.

        Args:
            action_type: Action type string (e.g., "CLICK")

        Returns:
            bool: True if this executor handles the action type
        """
        return action_type in self.get_supported_action_types()

    # Helper methods for common operations

    def _emit_action_start(self, action: Action) -> None:
        """Emit action start event.

        Args:
            action: Action being executed
        """
        # Note: emit_action_event signature is (action_type, action_id, success, data)
        self.context.emit_action_event(
            action.type,
            action.id or "unknown",
            True,
            {"status": "started"},
        )

    def _emit_action_success(self, action: Action, data: dict | None = None) -> None:
        """Emit action success event.

        Args:
            action: Action that succeeded
            data: Optional additional data
        """
        # Note: emit_action_event signature is (action_type, action_id, success, data)
        self.context.emit_action_event(
            action.type, action.id or "unknown", True, data or {}
        )

    def _emit_action_failure(
        self, action: Action, error: str, data: dict | None = None
    ) -> None:
        """Emit action failure event.

        Args:
            action: Action that failed
            error: Error message
            data: Optional additional data
        """
        failure_data = {"error": error}
        if data:
            failure_data.update(data)

        # Note: emit_action_event signature is (action_type, action_id, success, data)
        self.context.emit_action_event(
            action.type,
            action.id or "unknown",
            False,
            failure_data,
        )

    def _get_default_timing(
        self, category: str, key: str, default: float = 0.0
    ) -> float:
        """Get default timing value from configuration.

        Args:
            category: Category name (e.g., "mouse", "keyboard")
            key: Timing key (e.g., "click_hold_duration")
            default: Default value if not found

        Returns:
            Timing value in seconds
        """
        try:
            category_obj = getattr(self.context.defaults, category, None)
            if category_obj:
                return getattr(category_obj, key, default)
            return default
        except (AttributeError, TypeError):
            return default
