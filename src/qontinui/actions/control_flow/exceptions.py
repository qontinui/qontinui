"""Control flow exceptions for loop control.

This module defines custom exceptions used to control loop execution flow,
including breaking out of loops and continuing to the next iteration.
"""

from contextvars import ContextVar
from typing import Any

inside_loop: ContextVar[bool] = ContextVar("inside_loop", default=False)
"""Whether the running action is in the body of a loop that these can reach."""

loop_iterators: ContextVar[frozenset[str]] = ContextVar(
    "loop_iterators", default=frozenset()
)
"""The variables that the loops around the running action count with."""


class LoopSignal(Exception):
    """Ends an iteration of the enclosing loop from within its body.

    Attributes:
        message: Why it was raised
        errors: Failures of the actions that ran before it. What unwinds adds its
            own, because its result is never returned.
        branch: Output that the action it unwinds through chose: "true" or "false",
            "case_N" or "default"
        outcome: ActionOutcome of the action it came out of last
    """

    def __init__(self, message: str) -> None:
        self.message = message
        self.errors: list[dict[str, Any]] = []
        self.branch: str | None = None
        self.outcome: Any | None = None
        super().__init__(message)


class BreakLoop(LoopSignal):
    """Exception raised to break out of a loop.

    This exception is used to signal that a loop should be terminated early,
    similar to a 'break' statement in traditional programming. When raised
    during loop execution, the loop will exit immediately and control will
    return to the code following the loop.

    Attributes:
        message: A descriptive message explaining why the loop was broken
        iterations_completed: Iterations completed before the break. Loop
            executors set this while unwinding so that ``execute_loop`` can
            recover the count — the inner loop's partial result dict is
            never returned/merged on the exception-propagation path.

    Example:
        >>> if error_condition:
        ...     raise BreakLoop("Error detected, stopping loop")
    """

    def __init__(self, message: str = "Loop break triggered") -> None:
        """Initialize the BreakLoop exception.

        Args:
            message: A descriptive message explaining the break reason.
                    Defaults to "Loop break triggered".
        """
        super().__init__(message)
        self.iterations_completed: int = 0


class ContinueLoop(LoopSignal):
    """Exception raised to continue to the next loop iteration.

    This exception is used to signal that the current loop iteration should
    be skipped and execution should continue with the next iteration, similar
    to a 'continue' statement in traditional programming. Any remaining actions
    in the current iteration will be skipped.

    Attributes:
        message: A descriptive message explaining why the iteration was skipped

    Example:
        >>> if skip_condition:
        ...     raise ContinueLoop("Skipping invalid item")
    """

    def __init__(self, message: str = "Loop continue triggered") -> None:
        """Initialize the ContinueLoop exception.

        Args:
            message: A descriptive message explaining the continue reason.
                    Defaults to "Loop continue triggered".
        """
        super().__init__(message)
