"""Base action executor for the command pattern refactoring.

This module provides the base class and execution context for all specialized
action executors, replacing the monolithic ActionExecutor god class.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config.schema import Action
from ..control import ExecutionStoppedException
from ..exceptions import ActionExecutionError

if TYPE_CHECKING:
    from ..actions.action_result import ActionResult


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

    started: bool = True
    """False if the run was over before the action, or an attempt of it, began."""

    def __bool__(self) -> bool:
        """True if it succeeded, as the plain answer of an executor is."""
        return self.success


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

    # HAL container — provides access to accessibility_capture and action_dispatch.
    # Optional: executors that need UIA pattern-based actions use this; others ignore it.
    hal_container: Any | None = field(default=None)  # HALContainer

    # Project configuration
    project_root: Path | None = field(default=None)  # Root directory for code loading

    # Multi-monitor support - tracks monitor offset for coordinate conversion
    # When automation targets a specific monitor, found coordinates need to be
    # adjusted to absolute screen coordinates for mouse operations
    monitor_index: int | None = field(default=None)  # Current target monitor (0-based)
    monitor_offset_x: int = field(
        default=0
    )  # Monitor's left position in virtual screen
    monitor_offset_y: int = field(default=0)  # Monitor's top position in virtual screen

    # time.monotonic() after which no action starts, however deeply nested
    deadline: float | None = field(default=None)

    # Once set, by any thread, no action starts, however deeply nested
    stop_event: threading.Event = field(default_factory=threading.Event)

    def halt_reason(self) -> Exception | None:
        """Why no action may start any more, or None if one may."""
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
