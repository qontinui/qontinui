"""Which connections leave an action through which of its outputs.

A file names the outputs of an action that branches in one of two ways. The keys
"true", "false", "case_N" and "default" name them outright. The canvas of the web
app stores them as the lists under "main", in the order of the connection points it
draws: true and false for IF, the cases and then the default for SWITCH, the body
and then the exit for LOOP. The "error" key means the same in both.
"""

import logging
from typing import TYPE_CHECKING, Any, Union

from ..config import Workflow
from ..config.models.nesting import child_ids

if TYPE_CHECKING:
    from qontinui_schemas.config.models.workflow import Workflow as SchemaWorkflow

WorkflowType = Union[Workflow, "SchemaWorkflow"]

logger = logging.getLogger(__name__)

LOOP_BODY = "body"
LOOP_EXIT = "exit"


def branches_of(action: Any) -> list[str]:
    """The outputs of an action that branches, in the order the canvas draws them."""
    if action.type == "IF":
        return ["true", "false"]
    if action.type == "SWITCH":
        cases = action.config.get("cases") or []
        return [*(f"case_{i}" for i in range(len(cases))), "default"]
    if action.type == "LOOP":
        return [LOOP_BODY, LOOP_EXIT]
    return []


class ConnectionResolver:
    """Looks up where the outputs of a workflow's actions lead."""

    def __init__(self, workflow: WorkflowType) -> None:
        """Initialize the resolver.

        Args:
            workflow: The workflow whose connections to look up
        """
        self._connections = workflow.connections
        self._actions = {action.id: action for action in workflow.actions}
        metadata = workflow.metadata
        self._drawn_as_graph = metadata is not None and metadata.view_mode == "graph"

    def targets(self, action_id: str, output: str) -> list[str]:
        """The actions that one output of an action leads to.

        Args:
            action_id: The action the connections start at
            output: "main" for what follows whichever branch is taken, "success",
                "error", or one of branches_of()
        """
        lists = self._connections.get_connections(action_id, output)
        branches = self._branches_under_main(action_id)
        if branches:
            main = self._connections.get_connections(action_id, "main")
            if output == "main":
                lists = main[len(branches) :]
            elif output in branches:
                index = branches.index(output)
                lists = [*lists, *main[index : index + 1]]
        return self._known(lists)

    def all_targets(self, action_id: str) -> list[str]:
        """The actions that any output of an action leads to."""
        return [
            target
            for lists in self._connections.get_all_connections(action_id).values()
            for target in self._known(lists)
        ]

    def check(self, action_id: str) -> list[str]:
        """What makes the connections of an action impossible to follow.

        Connections of a kind that the action never uses are only warned about.
        """
        action = self._actions[action_id]
        used = {"main", "success", "error", *branches_of(action)}
        for kind, lists in self._connections.get_all_connections(action_id).items():
            if any(lists) and kind not in used:
                logger.warning(
                    f"The '{kind}' connections of '{action_id}' are never followed: "
                    f"{action.type} has no such output"
                )

        if action.type != "LOOP":
            return []
        body = child_ids(action)
        return [
            f"The body output of loop '{action_id}' leads to '{target}', which is not "
            "one of the loop's actions and would never run"
            for target in self.targets(action_id, LOOP_BODY)
            if target not in body
        ]

    def _branches_under_main(self, action_id: str) -> list[str]:
        """The branches that the lists under "main" belong to, or none.

        An action with named branches has a plain "main", and so has one with a single
        list there unless the workflow was drawn as a graph: a file made from a
        sequence of actions uses that list for the next action.
        """
        branches = branches_of(self._actions[action_id])
        outputs = self._connections.get_all_connections(action_id)
        if any(any(outputs.get(branch, [])) for branch in branches):
            return []
        if self._drawn_as_graph or len(outputs.get("main", [])) > 1:
            return branches
        return []

    def _known(self, lists: list[list[Any]]) -> list[str]:
        found = []
        for connection in (c for connections in lists for c in connections):
            if connection.action in self._actions:
                found.append(connection.action)
            else:
                logger.warning(
                    f"Target action '{connection.action}' not found in workflow"
                )
        return found
