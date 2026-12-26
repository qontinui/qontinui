"""Walks a workflow: which action runs next, and when the run ends.

GraphTraverser.walk is the only implementation of this. A workflow that is run
directly, one that RUN_WORKFLOW calls and one of a transition all go through it.
"""

import logging
from collections import deque
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Union

from ..config import Workflow
from ..config.models.nesting import child_ids
from .failure_rules import FailureRules, active_rules

if TYPE_CHECKING:
    from qontinui_schemas.config.models.workflow import Workflow as SchemaWorkflow

    from ..action_executors.base import ActionOutcome

# Accept both local Workflow and qontinui_schemas Workflow
WorkflowType = Union[Workflow, "SchemaWorkflow"]

logger = logging.getLogger(__name__)

class TraversalState(StrEnum):
    """State of action during traversal."""

    PENDING = "pending"
    EXECUTING = "executing"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


def _outputs_of(action: Any) -> set[str]:
    """The connection types that the walk can follow from an action."""
    outputs = {"main", "success", "error"}
    if action.type == "IF":
        outputs |= {"true", "false"}
    elif action.type == "SWITCH":
        cases = action.config.get("cases") or []
        outputs |= {"default", *(f"case_{i}" for i in range(len(cases)))}
    return outputs


class GraphTraverser:
    """Walks a workflow along its connections and answers questions about them.

    Attributes:
        workflow: The workflow to traverse
        connections: Connection graph from workflow
        action_map: Quick lookup for actions by ID
    """

    def __init__(self, workflow: WorkflowType) -> None:
        """Initialize graph traverser.

        Args:
            workflow: The workflow to traverse
        """
        self.workflow = workflow
        self.connections = workflow.connections
        self.action_map = {action.id: action for action in workflow.actions}

        logger.info(
            f"Initialized GraphTraverser for workflow '{workflow.name}' "
            f"with {len(workflow.actions)} actions"
        )

    def find_entry_points(self) -> list[str]:
        """Find all entry point actions (no incoming connections).

        Entry points are actions that have no incoming connections from other
        actions. These are the starting points for graph execution.

        Returns:
            List of action IDs that are entry points
        """
        target_actions = self._connection_targets()

        # Entry points are actions NOT in the target set
        entry_points = [
            action.id
            for action in self.workflow.actions
            if action.id not in target_actions
        ]

        logger.info(f"Found {len(entry_points)} entry points: {entry_points}")
        return entry_points

    def _connection_targets(self) -> set[str]:
        """IDs of the actions that a connection leads to."""
        return {
            connection.action
            for conn_types in self.connections.root.values()
            for conn_lists in conn_types.values()
            for conn_list in conn_lists
            for connection in conn_list
        }

    def find_control_flow_children(self) -> set[str]:
        """Find the actions that a control-flow action runs itself.

        They must run only through that parent (once per loop iteration, only in
        the branch taken), never as steps of the workflow.
        """
        return {
            child_id
            for action in self.workflow.actions
            for child_id in child_ids(action)
            if child_id in self.action_map
        }

    async def walk(
        self,
        run_action: Callable[[Any], Awaitable["ActionOutcome"]],
        config: Any = None,
    ) -> None:
        """Run the workflow's actions in connection order.

        An action that succeeded is followed by its "main" and "success" connections
        and by those of the branch it chose. One that failed is followed by its
        "error" connections and nothing else if it has any. Without them the run
        ends, or goes on with "main" and the branch, as FailureRules decides.

        A control-flow action is also followed by what the actions it ran lead to,
        each by how its last run ended. An action that such a parent runs is never a
        step of its own. Each action is a step at most once, so a cycle ends.

        Args:
            run_action: Runs one action and tells how it ended
            config: Configuration that sets the failure strategy; "stop" without one
        """
        children = self.find_control_flow_children()
        start_ids = [i for i in self.find_entry_points() if i not in children]
        led_to = self._reachable_from(start_ids)

        rules = FailureRules.of(config, self.connections)
        token = active_rules.set(rules)
        try:
            reached = set(children)
            if await self._walk_from(start_ids, reached, rules, run_action):
                cycle_starts = self._find_cycle_starts(children | led_to)
                await self._walk_from(cycle_starts, reached, rules, run_action)
        finally:
            active_rules.reset(token)

    def _find_cycle_starts(self, left_out: set[str]) -> list[str]:
        """Where to start on the actions that no entry point leads to.

        That is one action, the first in array order, of each cycle that nothing
        outside it leads to. An action behind a cycle or an error handler is not a
        start: it runs when the walk comes to it, or not at all. An error route back
        to the first action, to try again, does not make that one a handler.

        Args:
            left_out: Actions that are no start and lead to none
        """
        reachable = {
            i: self._reachable_from([i]) for i in self.action_map if i not in left_out
        }
        starts: list[str] = []
        for action_id, onward in reachable.items():
            leading_here = [i for i, found in reachable.items() if action_id in found]
            if (
                onward.issuperset(leading_here)
                and not any(i in leading_here for i in starts)
            ):
                starts.append(action_id)
        return starts

    def _reachable_from(self, action_ids: list[str]) -> set[str]:
        """The actions and all that they lead to, by any connection or as children."""
        found: set[str] = set()
        stack = list(action_ids)
        while stack:
            action_id = stack.pop()
            if action_id not in found:
                found.add(action_id)
                stack.extend(self.get_all_next_actions(action_id))
                stack.extend(
                    i
                    for i in child_ids(self.action_map[action_id])
                    if i in self.action_map
                )
        return found

    async def _walk_from(
        self,
        start_ids: list[str],
        reached: set[str],
        rules: FailureRules,
        run_action: Callable[[Any], Awaitable["ActionOutcome"]],
    ) -> bool:
        """Walk from these actions, leaving out and adding to those reached.

        Returns:
            Whether the run goes on
        """
        queue = deque(start_ids)
        while queue:
            action_id = queue.popleft()
            if action_id in reached:
                continue
            reached.add(action_id)

            action = self.action_map[action_id]
            outcome = await run_action(action)
            if not outcome.success and not rules.goes_on_after(action, outcome):
                logger.info(f"The run ends after action '{action_id}' failed")
                return False
            queue.extend(self._followers(action_id, outcome, goes_on=True))
        return True

    def _followers(
        self, action_id: str, outcome: "ActionOutcome", goes_on: bool
    ) -> list[str]:
        """The actions that come after one, by how it ended.

        Args:
            action_id: The action that ran
            outcome: How it ended
            goes_on: Whether the run went on if it failed
        """
        if not outcome.success:
            handlers = self.get_next_actions(action_id, "error")
            if handlers or not goes_on:
                return handlers

        outputs = ["main", "success"] if outcome.success else ["main"]
        if outcome.branch:
            outputs.append(outcome.branch)
        followers = [i for o in outputs for i in self.get_next_actions(action_id, o)]

        for child_id, run in outcome.children.items():
            if child_id in self.action_map:
                followers += self._followers(child_id, run.outcome, run.goes_on)
        return followers

    def find_exit_points(self) -> list[str]:
        """Find all exit point actions (no outgoing connections).

        Exit points are actions that have no outgoing connections to other
        actions. These indicate the end of execution paths.

        Returns:
            List of action IDs that are exit points
        """
        # Get all action IDs that have outgoing connections
        source_actions = set(self.connections.root.keys())

        # Exit points are actions NOT in the source set
        exit_points = [
            action.id
            for action in self.workflow.actions
            if action.id not in source_actions
        ]

        logger.info(f"Found {len(exit_points)} exit points: {exit_points}")
        return exit_points

    def get_next_actions(self, action_id: str, connection_type: str) -> list[str]:
        """The actions that connections of one type lead to from an action."""
        next_ids = []
        for conn_list in self.connections.get_connections(action_id, connection_type):
            for connection in conn_list:
                if connection.action in self.action_map:
                    next_ids.append(connection.action)
                else:
                    logger.warning(
                        f"Target action '{connection.action}' not found in workflow"
                    )
        return next_ids

    def get_all_next_actions(self, action_id: str) -> list[str]:
        """The actions that any connection leads to from an action."""
        return [
            next_id
            for connection_type in self.connections.get_all_connections(action_id)
            for next_id in self.get_next_actions(action_id, connection_type)
        ]

    def find_orphaned_actions(self) -> list[str]:
        """Find actions with no connections (neither incoming nor outgoing).

        Returns:
            List of orphaned action IDs
        """
        # Get all actions with incoming connections
        actions_with_incoming = set()
        for _source_id, conn_types in self.connections.root.items():
            for _conn_type, conn_lists in conn_types.items():
                for conn_list in conn_lists:
                    for connection in conn_list:
                        actions_with_incoming.add(connection.action)

        # Get all actions with outgoing connections
        actions_with_outgoing = set(self.connections.root.keys())

        # Orphans have neither incoming nor outgoing connections
        orphaned = [
            action.id
            for action in self.workflow.actions
            if action.id not in actions_with_incoming
            and action.id not in actions_with_outgoing
        ]

        if orphaned:
            logger.warning(f"Found {len(orphaned)} orphaned actions: {orphaned}")

        return orphaned

    def validate_workflow(self) -> tuple[bool, list[str]]:
        """Validate workflow structure.

        Checks for:
        - At least one action
        - All referenced actions exist

        An unconnected action is valid: it is an entry point or belongs to a
        control-flow action. So is a cycle, because each action runs at most once.

        Returns:
            Tuple of (is_valid, list of error messages)
        """
        errors = []

        if not self.action_map:
            errors.append("Workflow has no actions")

        # Check for invalid connections
        for source_id, conn_types in self.connections.root.items():
            if source_id not in self.action_map:
                errors.append(f"Connection source '{source_id}' does not exist")
                continue

            outputs = _outputs_of(self.action_map[source_id])
            for conn_type, conn_lists in conn_types.items():
                if any(conn_lists) and conn_type not in outputs:
                    logger.warning(
                        f"The '{conn_type}' connections of '{source_id}' are never "
                        f"followed: {self.action_map[source_id].type} has no such output"
                    )
                for conn_list in conn_lists:
                    for connection in conn_list:
                        if connection.action not in self.action_map:
                            errors.append(
                                f"Connection from '{source_id}' references non-existent "
                                f"action '{connection.action}'"
                            )

        is_valid = len(errors) == 0
        if is_valid:
            logger.info("Workflow validation passed")
        else:
            logger.error(f"Workflow validation failed with {len(errors)} errors")

        return is_valid, errors
