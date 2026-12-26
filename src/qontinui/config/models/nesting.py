"""Which actions a control-flow action runs itself, as its children."""

from collections.abc import Iterable, Iterator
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
    if cycle := _find_child_cycle(actions):
        raise ValueError(f"Control-flow actions run each other: {' -> '.join(cycle)}")


def _find_child_cycle(actions: Iterable[_Action]) -> list[str] | None:
    """The IDs along the first cycle, which starts and ends with the same one."""
    children = {action.id: child_ids(action) for action in actions}
    done: set[str] = set()
    for root in children:
        path = [root]
        pending = [iter(children[root])]
        while pending:
            child = next(pending[-1], None)
            if child is None:
                pending.pop()
                done.add(path.pop())
            elif child in path:
                return [*path[path.index(child) :], child]
            elif child in children and child not in done:
                path.append(child)
                pending.append(iter(children[child]))
    return None
