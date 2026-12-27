"""Which actions a control-flow action runs itself, as its children."""

from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from typing import Any, Protocol

_CONTROL_FLOW_TYPES = {"IF", "LOOP", "SWITCH", "TRY_CATCH"}

# Config fields in which a control-flow action lists its children
_CHILD_FIELDS = {
    "actions",
    "then_actions",
    "thenActions",
    "else_actions",
    "elseActions",
    "default_actions",
    "defaultActions",
    "try_actions",
    "tryActions",
    "catch_actions",
    "catchActions",
    "finally_actions",
    "finallyActions",
}


class _Action(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def type(self) -> str: ...
    @property
    def config(self) -> dict[str, Any]: ...


class _Workflow(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def actions(self) -> Sequence[_Action]: ...


def _listed_in(config: Any) -> Iterator[str]:
    if isinstance(config, list):
        for item in config:
            yield from _listed_in(item)
    elif isinstance(config, dict):
        for field, value in config.items():
            if field in _CHILD_FIELDS and isinstance(value, list):
                yield from (item for item in value if isinstance(item, str))
            else:
                yield from _listed_in(value)


def child_ids(action: _Action) -> list[str]:
    """The IDs of the actions that this one runs itself, each once."""
    if action.type not in _CONTROL_FLOW_TYPES:
        return []
    return list(dict.fromkeys(_listed_in(action.config)))


def refuse_child_cycles(actions: Iterable[_Action]) -> None:
    """Refuse actions that are, directly or not, children of themselves.

    Running one would never end: it runs itself again.

    Raises:
        ValueError: Names the actions along the first cycle
    """
    by_id = {action.id: action for action in actions}
    _refuse_cycles_from(by_id, by_id.get)


def _refuse_cycles_from(
    roots: Iterable[str], find: Callable[[str], _Action | None]
) -> None:
    if cycle := _find_child_cycle(roots, find):
        raise ValueError(f"Control-flow actions run each other: {' -> '.join(cycle)}")


def _find_child_cycle(
    roots: Iterable[str], find: Callable[[str], _Action | None]
) -> list[str] | None:
    """The IDs along the first cycle, which starts and ends with the same one."""

    def children(action_id: str) -> Iterator[str]:
        action = find(action_id)
        return iter(child_ids(action) if action else ())

    done: set[str] = set()
    for root in roots:
        if root in done:
            continue
        path = [root]
        pending = [children(root)]
        while pending:
            child = next(pending[-1], None)
            if child is None:
                pending.pop()
                done.add(path.pop())
            elif child in path:
                return [*path[path.index(child) :], child]
            elif child not in done:
                path.append(child)
                pending.append(children(child))
    return None


class ActionIndex:
    """The actions of all workflows of a configuration, by ID.

    An action ID is unique in its workflow only. An action that runs another one by ID
    means that of the running workflow, or if this has none, that of the only other
    workflow which has one.
    """

    def __init__(self, workflows: Iterable[_Workflow] = ()) -> None:
        self._workflows: list[_Workflow] = []
        # By ID of the action, then by ID of the workflow that has it
        self._found: dict[str, dict[str, tuple[_Workflow, Any]]] = {}
        for workflow in workflows:
            self.add(workflow)

    def add(self, workflow: _Workflow) -> None:
        self._workflows.append(workflow)
        for action_id, action in {a.id: a for a in workflow.actions}.items():
            self._found.setdefault(action_id, {})[workflow.id] = (workflow, action)

    def find(self, action_id: str, running: _Workflow | None) -> Any | None:
        """The action that an action of the running workflow means, or None.

        Raises:
            ValueError: Names the workflows, if several others have such an action
        """
        action = self._meant(action_id, running)
        if action is None and (found := self._found.get(action_id)):
            names = ", ".join(f"'{w.name}' ({w.id})" for w, _ in found.values())
            if running is None:
                raise ValueError(
                    f"no workflow is running, and several have an action '{action_id}': "
                    f"{names}"
                )
            raise ValueError(
                f"the running workflow has no action '{action_id}', and several others "
                f"have one: {names}"
            )
        return action

    def _meant(self, action_id: str, running: _Workflow | None) -> Any | None:
        """The action, or None if there is none or if several others have one."""
        found = self._found.get(action_id, {})
        if running is not None and (own := found.get(running.id)):
            return own[1]
        if len(found) != 1:
            return None
        [(_, action)] = found.values()
        return action

    def _has(self, workflow: _Workflow, action_id: str) -> bool:
        return workflow.id in self._found.get(action_id, {})

    def refuse_child_cycles(self, still_to_come: Collection[str] = ()) -> None:
        """Refuse a workflow whose run would come to an action inside itself.

        Args:
            still_to_come: IDs of actions of workflows that are not added yet. One that
                the running workflow does not have itself may mean several actions then,
                so no cycle through it is certain

        Raises:
            ValueError: Names the actions along the first cycle
        """
        for workflow in self._workflows:

            def find(action_id: str, running: _Workflow = workflow) -> _Action | None:
                # None if several have it: running it fails, so it runs nothing
                action = self._meant(action_id, running)
                if action_id in still_to_come and not self._has(running, action_id):
                    return None
                return action

            _refuse_cycles_from((action.id for action in workflow.actions), find)
