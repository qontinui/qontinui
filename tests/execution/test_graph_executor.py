"""GraphExecutor and RUN_WORKFLOW walk a workflow's graph in the same way."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

from qontinui.action_executors.base import ActionOutcome, ChildRun
from qontinui.action_executors.navigation import NavigationActionExecutor
from qontinui.config import Action, Workflow
from qontinui.execution.graph_executor import GraphExecutor


class Recorder:
    """Action executor that records what runs; `failing` and `raising` do not succeed.

    An IF chooses "true" and runs its child "yes".
    """

    def __init__(self, failing: str = "", raising: str = "") -> None:
        self.failing = failing.split()
        self.raising = raising.split()
        self.ran: list[str] = []

    async def run_action(self, action: Action) -> ActionOutcome:
        self.ran.append(action.id)
        if action.id in self.raising:
            raise RuntimeError("boom")
        if action.type == "IF":
            yes = ChildRun(ActionOutcome(success=True), goes_on=True)
            return ActionOutcome(success=True, branch="true", children={"yes": yes})
        return ActionOutcome(success=action.id not in self.failing)


def _workflow(ids: str, routes: dict[str, str], **configs: Any) -> Workflow:
    """`routes` maps "source" or "source.type" to the target IDs."""
    connections: dict[str, Any] = {}
    for source, targets in routes.items():
        action_id, _, kind = source.partition(".")
        kind = kind or "main"
        connections.setdefault(action_id, {})[kind] = [
            [{"action": t, "type": kind, "index": 0} for t in targets.split()]
        ]
    actions = [
        {"id": i, **configs.get(i, {"type": "WAIT", "config": {}})} for i in ids.split()
    ]
    return Workflow.model_validate(
        {
            "id": "wf",
            "name": "wf",
            "version": "1.0.0",
            "actions": actions,
            "connections": connections,
        }
    )


IF = {"type": "IF", "config": {"condition": {}, "thenActions": ["yes"], "elseActions": ["no"]}}
SWITCH = {
    "type": "SWITCH",
    "config": {"expression": "", "cases": [{"value": 1, "actions": ["yes"]}]},
}

WALKS = {
    "connection order": (_workflow("c b a", {"a": "b", "b": "c"}), "", "a b c"),
    "failure ends the run": (_workflow("a b", {"a": "b"}), "a", "a"),
    "failure takes the error route": (
        _workflow("a b h", {"a": "b", "a.error": "h"}),
        "a",
        "a h",
    ),
    "success leaves the error route": (
        _workflow("a b h", {"a": "b", "a.error": "h"}),
        "",
        "a b",
    ),
    "a merge runs once": (_workflow("a b c d", {"a": "b c", "b": "d", "c": "d"}), "", "a b c d"),
    "a loop back ends": (_workflow("a b c", {"a": "b", "b": "c", "c": "b"}), "", "a b c"),
    "a full cycle ends": (_workflow("a b h", {"a": "b", "b": "a", "a.error": "h"}), "", "a b"),
    "a cycle beside the path runs last": (
        _workflow("b c h a d", {"b": "c", "c": "b", "b.error": "h", "a": "d"}),
        "",
        "a d b c",
    ),
    "a child leads back to its parent": (
        _workflow("if yes z", {"yes": "if", "if": "z"}, **{"if": IF}),
        "",
        "if z",
    ),
    "what follows an error handler of a cycle": (
        _workflow("a x b c h", {"b": "c", "c": "b", "b.error": "h", "h": "x"}),
        "",
        "a b c",
    ),
    "a failure in a cycle": (
        _workflow("a x b c h", {"b": "c", "c": "b", "b.error": "h", "h": "x"}),
        "b",
        "a b h x",
    ),
    "a handler that tries again": (
        _workflow("a h b", {"a": "b", "a.error": "h", "h": "a"}),
        "a",
        "a h",
    ),
    "an error route back to the start": (
        _workflow("a b c", {"a": "b", "b": "c", "c.error": "a"}),
        "",
        "a b c",
    ),
    "an error route to itself": (_workflow("a b", {"a": "b", "a.error": "a"}), "", "a b"),
    "two actions that handle each other": (
        _workflow("a b", {"a.error": "b", "b.error": "a"}),
        "a",
        "a b",
    ),
    "an action behind two cycles": (
        _workflow("d a b c e", {"a": "b", "b": "a d", "c": "e", "e": "c d"}),
        "",
        "a c b e d",
    ),
    "a child that fails tries its parent again": (
        _workflow("if yes z", {"yes.error": "if", "if": "z"}, **{"if": IF}),
        "",
        "if z",
    ),
    "a cycle behind the error route of a child": (
        _workflow("if yes h x", {"yes.error": "h", "h": "x", "x": "h"}, **{"if": IF}),
        "",
        "if",
    ),
    "what follows the child of a skipped parent": (
        _workflow("a if yes z", {"a.error": "if", "yes": "z"}, **{"if": IF}),
        "",
        "a",
    ),
    "what follows a child": (_workflow("z yes if", {"yes": "z"}, **{"if": IF}), "", "if z"),
    "the error handler of a child": (
        _workflow("if yes h x", {"yes": "if", "yes.error": "h", "h": "x"}, **{"if": IF}),
        "",
        "if",
    ),
    "IF children": (_workflow("if yes no z", {"if": "z"}, **{"if": IF}), "", "if z"),
    "SWITCH children": (_workflow("s yes", {}, s=SWITCH), "", "s"),
    "a path through a child": (_workflow("if yes z", {"if": "yes", "yes": "z"}, **{"if": IF}), "", "if z"),
}


@pytest.mark.parametrize("name", WALKS)
def test_graph_executor_walk(name: str):
    workflow, failing, expected = WALKS[name]
    recorder = Recorder(failing)

    result = GraphExecutor(workflow, recorder).execute()

    assert recorder.ran == expected.split()
    assert result["summary"]["execution_order"] == expected.split()
    assert result["success"] is not bool(failing)


@pytest.mark.parametrize("name", WALKS)
async def test_run_workflow_walk(name: str):
    workflow, failing, expected = WALKS[name]
    recorder = Recorder(failing)
    context: Any = SimpleNamespace(
        config=None,
        run_action=recorder.run_action,
        emit_event=lambda *_: None,
        inside_workflow=lambda _workflow: nullcontext(),
    )

    outcome = await NavigationActionExecutor(context)._execute_workflow_once(
        workflow, "wf", 1, 1
    )

    assert recorder.ran == expected.split()
    assert outcome.success is not bool(failing)


def test_the_summary_counts_every_action_once():
    workflow = _workflow("a b if yes h", {"a": "b", "b": "if", "a.error": "h"}, **{"if": IF})

    summary = GraphExecutor(workflow, Recorder(raising="b")).execute()["summary"]

    counts = {k: summary[k] for k in ("completed", "failed", "skipped", "pending")}
    assert counts == {"completed": 1, "failed": 1, "skipped": 2, "pending": 0}
    assert summary["total_actions"] == 4  # "yes" is part of "if"
    assert [(e["action_id"], e["error"]) for e in summary["errors"]] == [("b", "boom")]


async def test_execute_works_while_an_event_loop_runs():
    recorder = Recorder()

    assert GraphExecutor(_workflow("a", {}), recorder).execute()["success"]
    assert recorder.ran == ["a"]


def test_a_connection_to_a_missing_action_is_refused():
    recorder = Recorder()

    with pytest.raises(ValueError, match="nowhere"):
        GraphExecutor(_workflow("a", {"a": "nowhere"}), recorder).execute()
    assert recorder.ran == []
