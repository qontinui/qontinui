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
from .connection_resolver import LOOP_EXIT, ConnectionResolver
from .failure_rules import FailureRules, active_rules
from .success_criteria import refusals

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


def _children_run(outcome: "ActionOutcome") -> set[str]:
    """IDs of the actions that ran inside one, however deeply nested."""
    ran = set(outcome.children)
    for child in outcome.children.values():
        ran |= _children_run(child.outcome)
    return ran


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
        self._resolver = ConnectionResolver(workflow)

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
    ) -> bool:
        """Run the workflow's actions in connection order.

        An action that succeeded is followed by its "main" and "success" connections
        and by those of the branch it chose. One that failed is followed by its
        "error" connections and nothing else if it has any. Without them the run
        ends, or goes on with "main" and the branch, as FailureRules decides.

        A control-flow action is also followed by what the actions it ran lead to,
        each by how its last run ended. One that failed leads to its "main" too when
        the run goes on after the parent, whose failure or success is what counts. An
        action that such a parent runs is never a step of its own; a connection that
        leads to one its parent did not run goes on to what that one leads to. Each
        action is a step at most once, so a cycle ends.

        Args:
            run_action: Runs one action and tells how it ended
            config: Configuration that sets the failure strategy; "stop" without one

        Returns:
            Whether the run came to its end. False if it was stopped or its time was up,
            or if a failure ended it while other actions were still to come. What a
            control-flow action leaves undone when it fails is part of its failure
        """
        children = self.find_control_flow_children()
        start_ids = [i for i in self.find_entry_points() if i not in children]
        led_to = self._reachable_from(start_ids)

        rules = FailureRules.of(config, self.connections)
        token = active_rules.set(rules)
        try:
            reached = set(children)
            unrun = set(children)
            cycle_starts = self._find_cycle_starts(children | led_to)
            for starts, later in ((start_ids, cycle_starts), (cycle_starts, [])):
                if not await self._walk_from(
                    starts, later, reached, unrun, rules, run_action
                ):
                    return False
            return True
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
            if onward.issuperset(leading_here) and not any(
                i in leading_here for i in starts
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
                stack.extend(self._resolver.all_targets(action_id))
                stack.extend(
                    i
                    for i in child_ids(self.action_map[action_id])
                    if i in self.action_map
                )
        return found

    async def _walk_from(
        self,
        start_ids: list[str],
        later: list[str],
        reached: set[str],
        unrun: set[str],
        rules: FailureRules,
        run_action: Callable[[Any], Awaitable["ActionOutcome"]],
    ) -> bool:
        """Walk from these actions, leaving out and adding to those reached.

        Args:
            start_ids: Where to start
            later: Where the next walk starts
            reached: Actions that are no step any more
            unrun: Children that their parents have not run
            rules: Whether the run goes on after a failure
            run_action: Runs one action and tells how it ended

        Returns:
            Whether nothing was cut off. False if the run was stopped, or if it does not
            go on after a failure although there is more to do, here or later
        """
        queue = deque(start_ids)
        while queue:
            action_id = queue.popleft()
            if action_id in unrun:
                unrun.remove(action_id)
                queue.extend(self._next_steps(action_id))
            if action_id in reached:
                continue
            reached.add(action_id)

            action = self.action_map[action_id]
            outcome = await run_action(action)
            unrun -= _children_run(outcome)
            if not outcome.success and not rules.goes_on_after(action, outcome):
                logger.info(f"The run ends after action '{action_id}' failed")
                waiting = [*queue, *self._followers(action_id, outcome), *later]
                return not (outcome.halted or self._any_to_run(waiting, reached, unrun))
            queue.extend(self._followers(action_id, outcome))
        return True

    def _any_to_run(
        self, action_ids: list[str], reached: set[str], unrun: set[str]
    ) -> bool:
        """Whether a walk from these actions would run any."""
        queue = deque(action_ids)
        left_out = set(unrun)
        while queue:
            action_id = queue.popleft()
            if action_id in left_out:
                left_out.remove(action_id)
                queue.extend(self._next_steps(action_id))
            if action_id not in reached:
                return True
        return False

    def _next_steps(self, action_id: str) -> list[str]:
        """The actions that come after one however it ended, or if it did not run."""
        followers = self._resolver.targets(action_id, "main")
        if self.action_map[action_id].type == "LOOP":
            followers += self._resolver.targets(action_id, LOOP_EXIT)
        return followers

    def _followers(
        self, action_id: str, outcome: "ActionOutcome", goes_on: bool = True
    ) -> list[str]:
        """The actions that come after one, by how it ended.

        Args:
            action_id: The action that ran
            outcome: How it ended
            goes_on: Whether its failure let the actions after it run. A child whose
                failure did not is followed only because the run goes on after its
                parent, so not along the branch it chose
        """
        if not outcome.success and (
            handlers := self._resolver.targets(action_id, "error")
        ):
            return handlers

        followers = self._next_steps(action_id)
        outputs = ["success"] if outcome.success else []
        if outcome.branch and goes_on:
            outputs.append(outcome.branch)
        followers += [i for o in outputs for i in self._resolver.targets(action_id, o)]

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
        - The body output of a loop leads to actions of the loop
        - A run can check everything that the workflow is expected to do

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

            errors.extend(self._resolver.check(source_id))
            for conn_lists in conn_types.values():
                for conn_list in conn_lists:
                    for connection in conn_list:
                        if connection.action not in self.action_map:
                            errors.append(
                                f"Connection from '{source_id}' references non-existent "
                                f"action '{connection.action}'"
                            )

        errors.extend(refusals(self.workflow))

        is_valid = len(errors) == 0
        if is_valid:
            logger.info("Workflow validation passed")
        else:
            logger.error(f"Workflow validation failed with {len(errors)} errors")

        return is_valid, errors
