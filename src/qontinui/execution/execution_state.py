"""What happened in one run of a workflow, and whether that is a success."""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Union

from .. import navigation_api
from ..config import Workflow
from .graph_traverser import GraphTraverser, TraversalState
from .success_criteria import names_of, unmet_criterion

if TYPE_CHECKING:
    from qontinui_schemas.config.models.workflow import Workflow as SchemaWorkflow

    from ..action_executors.base import ActionOutcome

# Accept both local and qontinui_schemas types
WorkflowType = Union[Workflow, "SchemaWorkflow"]

logger = logging.getLogger(__name__)


class ExecutionState:
    """Tracks state during workflow execution."""

    def __init__(self, workflow: WorkflowType) -> None:
        """Initialize execution state.

        Args:
            workflow: The workflow being executed (local or schema type)
        """
        self.workflow = workflow
        self.action_states: dict[str, TraversalState] = {}
        self.action_results: dict[str, dict[str, Any]] = {}
        self.execution_order: list[str] = []
        self.errors: list[dict[str, Any]] = []
        self.tolerated_errors: list[dict[str, str]] = []
        self.start_time: float | None = None
        self.end_time: float | None = None

        self.match_count = 0
        """How many matches the searches of the run found."""
        self.states_reached: set[str] = set()
        """Names of the states that were active at some time of the run."""
        self.ended_early = False
        """Whether a stop, or a failure with more actions still to come, ended the run."""
        self.unmet_criterion: str | None = None
        """Why the run did not meet the success criterion of the workflow, if so."""
        self._children_passed: dict[str, bool] = {}

        # Those that a control-flow action runs are part of it, and not counted
        children = GraphTraverser(workflow).find_control_flow_children()
        for action in workflow.actions:
            if action.id not in children:
                self.action_states[action.id] = TraversalState.PENDING

    def mark_executing(self, action_id: str):
        """Mark action as currently executing."""
        self.action_states[action_id] = TraversalState.EXECUTING
        logger.debug(f"Action '{action_id}' state: EXECUTING")

    def mark_completed(self, action_id: str, result: dict[str, Any]):
        """Mark action as completed."""
        self.action_states[action_id] = TraversalState.COMPLETED
        self.action_results[action_id] = result
        self.execution_order.append(action_id)
        logger.debug(
            f"Action '{action_id}' state: COMPLETED (success={result.get('success', False)})"
        )

    def mark_failed(self, action_id: str, error: Any):
        """Mark action as failed."""
        self.action_states[action_id] = TraversalState.FAILED
        self.execution_order.append(action_id)
        self.errors.append(
            {
                "action_id": action_id,
                "error": str(error) or type(error).__name__,
                "timestamp": time.time(),
            }
        )
        logger.error(f"Action '{action_id}' state: FAILED - {error}")

    def mark_skipped(self, action_id: str, reason: str):
        """Mark action as skipped."""
        self.action_states[action_id] = TraversalState.SKIPPED
        logger.debug(f"Action '{action_id}' state: SKIPPED - {reason}")

    def note_children(self, outcome: "ActionOutcome") -> None:
        """Record how the actions ended that a control-flow action ran."""
        for child_id, run in outcome.children.items():
            self._children_passed[child_id] = run.outcome.success
            self.note_children(run.outcome)

    def named_actions(self) -> tuple[set[str], set[str]]:
        """The names of the actions that ran, which are also those of checkpoints.

        An action has its own name and the checkpoint name of its expectations.

        Returns:
            Those that succeeded, and those that failed. A name that several actions
            have is with those that failed if one of them did. What counts of an action
            that a loop repeats is the last time
        """
        ended = {
            action_id: state == TraversalState.COMPLETED
            for action_id, state in self.action_states.items()
            if state in (TraversalState.COMPLETED, TraversalState.FAILED)
        }
        ended.update(self._children_passed)
        ran = [
            (name, ended[action.id])
            for action in self.workflow.actions
            if action.id in ended
            for name in names_of(action)
        ]
        failed = {name for name, passed in ran if not passed}
        return {name for name, _ in ran} - failed, failed

    @contextmanager
    def observing(self, context: Any) -> Iterator[None]:
        """Note what happens in the body of the with statement, which is the run.

        Args:
            context: Execution context of the actions, or None if they have none
        """
        reached = navigation_api.watch_active_states()
        found_before = getattr(context, "matches_found", 0)
        self.start_time = time.time()
        try:
            yield
        finally:
            self.end_time = time.time()
            self.match_count = getattr(context, "matches_found", 0) - found_before
            self.states_reached = reached()

    def conclude(self) -> None:
        """Decide at the end of the run whether it succeeded.

        Without a success criterion no action may have failed. A run that meets the
        criterion of its workflow succeeded, so what failed in it was tolerated.
        """
        for action_id in self.action_states:
            if self.is_pending(action_id):
                self.mark_skipped(action_id, "not reached")

        # The model of qontinui_schemas has no expectations
        expectations = getattr(self.workflow, "expectations", None)
        if expectations is None or expectations.success_criteria is None:
            return
        self.unmet_criterion = unmet_criterion(expectations.success_criteria, self)
        if self.unmet_criterion is None:
            self.tolerated_errors += [
                {"action_id": e["action_id"], "error": e["error"]} for e in self.errors
            ]
            self.errors = []

    @property
    def succeeded(self) -> bool:
        """Whether the run succeeded, once it is concluded."""
        return not self.errors and self.unmet_criterion is None

    def is_pending(self, action_id: str) -> bool:
        """Check if action is pending."""
        return self.action_states.get(action_id) == TraversalState.PENDING

    def is_completed(self, action_id: str) -> bool:
        """Check if action is completed."""
        return self.action_states.get(action_id) == TraversalState.COMPLETED

    def get_elapsed_time(self) -> float:
        """Get elapsed execution time in seconds."""
        if self.start_time is None:
            return 0.0
        end = self.end_time if self.end_time else time.time()
        return end - self.start_time

    def get_summary(self) -> dict[str, Any]:
        """Get execution summary."""
        completed = sum(1 for s in self.action_states.values() if s == TraversalState.COMPLETED)
        failed = sum(1 for s in self.action_states.values() if s == TraversalState.FAILED)
        skipped = sum(1 for s in self.action_states.values() if s == TraversalState.SKIPPED)
        pending = sum(1 for s in self.action_states.values() if s == TraversalState.PENDING)

        return {
            "workflow_id": self.workflow.id,
            "workflow_name": self.workflow.name,
            "total_actions": len(self.action_states),
            "completed": completed,
            "failed": failed,
            "skipped": skipped,
            "pending": pending,
            "execution_order": self.execution_order,
            "elapsed_time": self.get_elapsed_time(),
            "success": self.succeeded,
            "unmet_criterion": self.unmet_criterion,
            "errors": self.errors,
            "tolerated_errors": self.tolerated_errors,
        }
