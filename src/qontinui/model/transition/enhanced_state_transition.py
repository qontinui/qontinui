"""State transitions with multi-state activation support."""

import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, ClassVar

import numpy as np

logger = logging.getLogger(__name__)

FAILURE_HALF_LIFE = 60.0
"""Seconds after which one failure counts half. Each further one adds as many."""


def returned_false(outcome: Any) -> bool:
    """Whether a transition function said that it failed.

    Only a returned False does. None is what a function without a return gives. A
    comparison of numpy values gives numpy's own False.
    """
    return isinstance(outcome, bool | np.bool_) and not outcome


def times_failed(transitions: Iterable["StateTransition"]) -> int:
    """How often these transitions have failed, all together."""
    return sum(transition.times_failed for transition in transitions)


class StaysVisible(Enum):
    """Visibility behavior after transition."""

    NONE = "NONE"  # Inherit from StateTransitions container
    TRUE = "TRUE"  # Source state remains visible
    FALSE = "FALSE"  # Source state becomes hidden


@dataclass
class TransitionContext:
    """Context information for transition execution."""

    current_states: set[int]  # Currently active state IDs
    target_states: set[int]  # States to activate
    exit_states: set[int]  # States to exit
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, transition: "StateTransition") -> "TransitionContext":
        """Context for a caller that does not track active states by ID.

        It holds the states that the transition itself leaves, activates and exits.
        """
        return cls(
            current_states=transition.from_states.copy(),
            target_states=transition.activate.copy(),
            exit_states=transition.exit.copy(),
        )

    def add_metadata(self, key: str, value: Any) -> None:
        """Add metadata to the context."""
        self.metadata[key] = value

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Get metadata from the context."""
        return self.metadata.get(key, default)


@dataclass
class TransitionResult:
    """Result of a transition execution."""

    successful: bool
    activated_states: set[int] = field(default_factory=set)
    deactivated_states: set[int] = field(default_factory=set)
    hidden_states: set[int] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)
    execution_time: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    # The conditions were not met, so nothing was performed. Not successful either.
    refused: bool = False

    def add_error(self, error: str) -> None:
        """Add an error message."""
        self.errors.append(error)
        self.successful = False

    @property
    def has_errors(self) -> bool:
        """Check if there are any errors."""
        return len(self.errors) > 0


@dataclass
class StateTransition(ABC):
    """Enhanced base class for state transitions with multi-state support.

    This hybrid implementation combines:
    - Brobot's multi-state activation capability
    - Brobot's comprehensive state management
    - Qontinui's clean Python design

    Key features:
    - Transitions can activate multiple states simultaneously
    - All activated states participate in pathfinding
    - Incoming transitions execute for all activated states
    - Path costs influence route selection

    States are referred to by ID. A transition defined before its states have IDs
    names them in ``from_state``, ``activate_names`` and ``exit_names``, and
    resolve_names() adds the IDs.
    """

    # What the transition history and the healing context call this kind of transition
    transition_type: ClassVar[str] = "transition"

    # Identification
    id: int = field(default_factory=lambda: id(object()))  # Unique transition ID

    # Source states (where transition can originate from)
    from_states: set[int] = field(default_factory=set)

    # Multi-state activation (from Brobot)
    activate: set[int] = field(default_factory=set)
    exit: set[int] = field(default_factory=set)

    # Visibility control
    stays_visible: StaysVisible = StaysVisible.NONE

    # Path-finding integration
    path_cost: int = 1  # Higher cost discourages this transition

    # Success tracking for reliability
    times_successful: int = 0
    times_failed: int = 0
    _failed_at: float = field(default=0.0, init=False, repr=False, compare=False)

    # Optional name and description
    name: str = ""
    description: str = ""

    # States by name. to_state is the main target; without one given, it is the first
    # of activate_names in alphabetical order.
    from_state: str | None = None
    to_state: str | None = None
    activate_names: set[str] = field(default_factory=set)
    exit_names: set[str] = field(default_factory=set)

    # Among transitions between the same states, the one with the highest is preferred
    priority: int = 0

    def __post_init__(self) -> None:
        """Take the main target from the names, and failures given as of now."""
        if self.times_failed:
            self._failed_at = time.monotonic()
        if self.to_state is None and self.activate_names:
            self.to_state = min(self.activate_names)

    def resolve_names(self, state_ids: Mapping[str, int]) -> None:
        """Add the IDs of the states that this transition names.

        Args:
            state_ids: ID of each state by its name

        Raises:
            ValueError: If a name has no ID; the message lists them all
        """
        source = {self.from_state} if self.from_state else set()
        unknown = (source | self.activate_names | self.exit_names) - state_ids.keys()
        if unknown:
            raise ValueError(
                f"Transition '{self.name}' names unknown states: {', '.join(sorted(unknown))}"
            )
        self.from_states |= {state_ids[name] for name in source}
        self.activate |= {state_ids[name] for name in self.activate_names}
        self.exit |= {state_ids[name] for name in self.exit_names}

    @property
    def has_unresolved_names(self) -> bool:
        """Whether states are named whose IDs resolve_names() has not added."""
        return bool(
            (self.activate_names and not self.activate) or (self.exit_names and not self.exit)
        )

    @abstractmethod
    def execute(self, context: TransitionContext) -> TransitionResult:
        """Execute this transition with full state management.

        This method should:
        1. Check the conditions, once; the caller does not. If they are not met,
           return a refused result and record nothing
        2. Perform the transition action
        3. Handle state activation/deactivation
        4. Manage visibility changes
        5. Record success or failure; the caller does not

        Args:
            context: Transition execution context

        Returns:
            TransitionResult with execution details
        """
        pass

    @abstractmethod
    def can_execute(self, context: TransitionContext) -> bool:
        """Check if this transition can be executed.

        Args:
            context: Transition execution context

        Returns:
            True if transition can be executed
        """
        pass

    def get_success_rate(self, now: float | None = None) -> float:
        """Estimate how likely this transition is to succeed now.

        It is taken to succeed until it fails. Just after a failure, the estimate is
        the share of successes in its executions and that first assumption. It then
        rises towards 1.0, the slower the more often the transition has failed, so that
        a route that is avoided is tried again.

        Args:
            now: What time.monotonic() gave, the same for transitions that are compared.
                None reads it

        Returns:
            Success rate between 0.0 and 1.0
        """
        if not self.times_failed:
            return 1.0
        failures = self.times_failed / (self.times_successful + self.times_failed + 1)
        age = (time.monotonic() if now is None else now) - self._failed_at
        half_lives = age / (FAILURE_HALF_LIFE * self.times_failed)
        return 1.0 - failures * math.exp2(-half_lives)

    @property
    def probability(self) -> float:
        """Probability that this transition succeeds, from its executions."""
        return self.get_success_rate()

    def record_success(self) -> None:
        """Record a successful execution."""
        self.times_successful += 1

    def record_failure(self) -> None:
        """Record a failed execution."""
        self.times_failed += 1
        self._failed_at = time.monotonic()

    def record_failed_arrival(self) -> None:
        """Count the execution just recorded as a success as a failure instead.

        For a transition that did its part, but the states it leads to did not confirm
        that they were reached.
        """
        self.times_successful -= 1
        self.record_failure()

    def get_total_cost(self, now: float | None = None) -> float:
        """Get the total cost for pathfinding.

        Combines path cost with reliability factor.

        Args:
            now: As for get_success_rate()

        Returns:
            Total cost value
        """
        base_cost = float(self.path_cost)
        reliability_penalty = (1.0 - self.get_success_rate(now)) * 10.0
        return base_cost + reliability_penalty

    def activates_all(self, states: set[int]) -> bool:
        """Check if this transition activates all specified states.

        Args:
            states: Set of state IDs to check

        Returns:
            True if all states are activated by this transition
        """
        return states.issubset(self.activate)

    @property
    def score(self) -> int:
        """Get path-finding score as a property.

        Returns:
            Score value (path_cost)
        """
        return self.path_cost

    def __str__(self) -> str:
        """String representation."""
        name = self.name or self.__class__.__name__
        return (
            f"{name}(activate={len(self.activate)} states, "
            f"exit={len(self.exit)} states, cost={self.path_cost})"
        )


@dataclass
class TaskSequenceStateTransition(StateTransition):
    """Data-driven transition that names the workflows that perform it.

    The transition only carries the workflow IDs. EnhancedTransitionExecutor runs
    them, because running a workflow needs a workflow executor.
    """

    transition_type: ClassVar[str] = "workflow"

    workflow_ids: list[str] = field(
        default_factory=list
    )  # Workflows to execute for this transition

    def execute(self, context: TransitionContext) -> TransitionResult:
        """Fail: this transition has nothing that can run its workflows.

        Args:
            context: Transition execution context

        Returns:
            A failed TransitionResult that names the workflows, or a refused one if
            there is no active state to leave from
        """
        result = TransitionResult(successful=False)
        if not self.can_execute(context):
            result.refused = True
            result.add_error(f"Transition '{self.name}' has no active state to leave from")
            return result

        self.record_failure()
        result.add_error(
            f"Transition '{self.name}' was not performed: its workflows "
            f"{self.workflow_ids} run through EnhancedTransitionExecutor"
        )
        return result

    def can_execute(self, context: TransitionContext) -> bool:
        """Check if there is an active state to leave from.

        Args:
            context: Transition execution context

        Returns:
            True if transition can be executed
        """
        return bool(context.current_states)


@dataclass
class CodeStateTransition(StateTransition):
    """Code-based transition using callable functions.

    This is the Python equivalent of Brobot's JavaStateTransition,
    using Python callables instead of Java's BooleanSupplier. Each callable may be
    an ``async`` function, which is run to its end.
    """

    transition_type: ClassVar[str] = "code"

    # Condition to check if transition is possible
    condition: Callable[[], Any] | None = None

    # Action to perform during transition. One that returns False has failed; None,
    # which is what a function without a return gives, has not.
    action: Callable[[], Any] | None = None

    # Optional context-aware versions
    condition_with_context: Callable[[TransitionContext], Any] | None = None
    action_with_context: Callable[[TransitionContext], Any] | None = None

    def execute(self, context: TransitionContext) -> TransitionResult:
        """Execute the code-based transition.

        Args:
            context: Transition execution context

        Returns:
            TransitionResult with execution details
        """
        import time

        from qontinui.execution.coroutine_runner import resolve_awaitable

        start_time = time.time()

        result = TransitionResult(successful=True)

        try:
            # Check if we can execute
            if not self.can_execute(context):
                result.refused = True
                result.add_error(f"The condition of transition '{self.name}' is not met")
                return result

            # Execute the action
            outcome: Any = None
            if self.action_with_context:
                outcome = resolve_awaitable(self.action_with_context(context))
            elif self.action:
                outcome = resolve_awaitable(self.action())

            if returned_false(outcome):
                result.add_error(f"The action of transition '{self.name}' returned False")
                self.record_failure()
                return result

            # Update states
            result.activated_states = self.activate.copy()
            result.deactivated_states = self.exit.copy()

            # Handle visibility
            if self.stays_visible == StaysVisible.FALSE:
                result.hidden_states = context.current_states - self.exit

            # Record success
            self.record_success()
            result.execution_time = time.time() - start_time

        except Exception as e:
            logger.exception(f"Transition '{self.name}' raised an error")
            result.add_error(f"Code transition execution failed: {type(e).__name__}: {e}")
            self.record_failure()

        return result

    def can_execute(self, context: TransitionContext) -> bool:
        """Check if the transition condition is met.

        Args:
            context: Transition execution context

        Returns:
            True if transition can be executed

        Raises:
            Exception: What the condition raises; execute() reports it as a failure
        """
        from qontinui.execution.coroutine_runner import resolve_awaitable

        # Check context-aware condition first
        if self.condition_with_context:
            return bool(resolve_awaitable(self.condition_with_context(context)))

        # Check simple condition
        if self.condition:
            return bool(resolve_awaitable(self.condition()))

        # No condition means always executable
        return True
