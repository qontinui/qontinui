"""The CLI, JSONRunner and RUN_WORKFLOW run a workflow in one and the same way."""

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from click.testing import CliRunner

from qontinui import navigation_api, registry
from qontinui.action_executors import DelegatingActionExecutor
from qontinui.action_executors.target_resolver import TargetResolver
from qontinui.actions.action_result import ActionResult, ActionResultBuilder
from qontinui.cli.main import main
from qontinui.json_executor import JSONRunner
from qontinui.wrappers.time_wrapper import TimeWrapper

Spec = dict[str, Any]

TRUE = {"type": "expression", "expression": "True"}
FALSE = {"type": "expression", "expression": "False"}
SWITCH_CASES = [{"value": 1, "actions": ["t"]}, {"value": 2, "actions": ["u"]}]


def ok(**extra: Any) -> Spec:
    return {
        "type": "SET_VARIABLE",
        "config": {"variableName": "x", "value": 1},
        **extra,
    }


def fails(**extra: Any) -> Spec:
    source = {"type": "expression", "expression": "1 / 0"}
    config = {"variableName": "x", "valueSource": source}
    return {"type": "SET_VARIABLE", "config": config, **extra}


def fails_when(expression: str) -> Spec:
    source = {"type": "expression", "expression": f"1 / (0 if {expression} else 1)"}
    return {
        "type": "SET_VARIABLE",
        "config": {"variableName": "x", "valueSource": source},
    }


def if_(condition: Spec, then: str = "t", otherwise: str = "f", **extra: Any) -> Spec:
    config = {
        "condition": condition,
        "thenActions": then.split(),
        "elseActions": otherwise.split(),
    }
    return {"type": "IF", "config": config, **extra}


def switch(expression: str) -> Spec:
    config = {"expression": expression, "cases": SWITCH_CASES, "defaultActions": ["d"]}
    return {"type": "SWITCH", "config": config}


def loop(body: str, iterations: int = 2, **config: Any) -> Spec:
    config = {
        "loopType": "FOR",
        "iterations": iterations,
        "iteratorVariable": "i",
        **config,
    }
    return {"type": "LOOP", "config": {**config, "actions": body.split()}}


def try_(body: str, **blocks: list[str]) -> Spec:
    return {"type": "TRY_CATCH", "config": {"tryActions": body.split(), **blocks}}


def code(continue_on_error: bool) -> Spec:
    handling = {"onError": "fail", "continueOnError": continue_on_error}
    return {
        "type": "CODE_BLOCK",
        "config": {"code": "1 / 0", "errorHandling": handling},
    }


class Case(NamedTuple):
    actions: dict[str, Spec]
    routes: dict[str, str]
    """"source" or "source.type" to the IDs it leads to; "|" starts the next list."""
    ran: str
    succeeds: bool
    strategy: str | None = None
    tolerated: int = 0
    view: str | None = None
    """How the web app shows the workflow: "graph" or "sequential"."""


def drawn(case: Case) -> Case:
    """The case as the canvas of the web app exports it."""
    return case._replace(view="graph")


def oks(ids: str) -> dict[str, Spec]:
    return {i: ok() for i in ids.split()}


BREAK = {"type": "BREAK", "config": {}}
CONTINUE = {"type": "CONTINUE", "config": {}}
GOES_ON = fails(continueOnError=True)

LOOP_ACTIONS = {"l": loop("c", 2), "c": ok(), "z": ok()}

EXPORTED_CASES = {
    "drawn IF, true": drawn(
        Case({"if": if_(TRUE), **oks("t f y n")}, {"if": "y|n"}, "if t y", True)
    ),
    "drawn IF, false": drawn(
        Case({"if": if_(FALSE), **oks("t f y n")}, {"if": "y|n"}, "if f n", True)
    ),
    "drawn IF without a view, true": Case(
        {"if": if_(TRUE), **oks("t f y n")}, {"if": "y|n"}, "if t y", True
    ),
    "drawn IF with only true connected, false": drawn(
        Case({"if": if_(FALSE), **oks("t f y")}, {"if": "y"}, "if f", True)
    ),
    "drawn IF with only false connected, true": drawn(
        Case({"if": if_(TRUE), **oks("t f n")}, {"if": "|n"}, "if t", True)
    ),
    "drawn IF with only false connected, false": drawn(
        Case({"if": if_(FALSE), **oks("t f n")}, {"if": "|n"}, "if f n", True)
    ),
    "drawn IF whose outputs lead to its children": drawn(
        Case(
            {"if": if_(TRUE), "t": ok(), "f": ok(), "z": ok()},
            {"if": "t|f", "t": "z", "f": "z"},
            "if t z",
            True,
        )
    ),
    "drawn IF that failed": drawn(
        Case(
            {"if": if_(TRUE, "c"), "c": fails(), "y": ok(), "n": ok(), "h": ok()},
            {"if": "y|n", "if.error": "h"},
            "if c h",
            False,
        )
    ),
    "drawn SWITCH, a case": drawn(
        Case(
            {"s": switch("2"), **oks("t u d zero one none")},
            {"s": "zero|one|none"},
            "s u one",
            True,
        )
    ),
    "drawn SWITCH, the default": drawn(
        Case(
            {"s": switch("3"), **oks("t u d zero one none")},
            {"s": "zero|one|none"},
            "s d none",
            True,
        )
    ),
    "drawn SWITCH, a case that is not connected": drawn(
        Case(
            {"s": switch("2"), **oks("t u d zero none")},
            {"s": "zero||none"},
            "s u",
            True,
        )
    ),
    "drawn LOOP": drawn(Case(LOOP_ACTIONS, {"l": "c|z"}, "l c c z", True)),
    "drawn LOOP with only its exit connected": drawn(
        Case(LOOP_ACTIONS, {"l": "|z"}, "l c c z", True)
    ),
    "drawn LOOP with only its body connected": drawn(
        Case({"l": loop("c", 2), "c": ok()}, {"l": "c"}, "l c c", True)
    ),
    "drawn TRY_CATCH that succeeds": drawn(
        Case(
            {"try": try_("c"), "c": ok(), "z": ok(), "h": ok()},
            {"try": "z", "try.error": "h"},
            "try c z",
            True,
        )
    ),
    "drawn TRY_CATCH that fails": drawn(
        Case(
            {"try": try_("c"), "c": fails(), "z": ok(), "h": ok()},
            {"try": "z", "try.error": "h"},
            "try c h",
            False,
        )
    ),
    # A sequence is exported as one chain through all actions, children included
    "listed IF, true": Case(
        {"if": if_(TRUE), "t": ok(), "f": ok(), "z": ok()},
        {"if": "t", "t": "f", "f": "z"},
        "if t z",
        True,
        view="sequential",
    ),
    "listed IF, false": Case(
        {"if": if_(FALSE), "t": ok(), "f": ok(), "z": ok()},
        {"if": "t", "t": "f", "f": "z"},
        "if f z",
        True,
        view="sequential",
    ),
    "listed LOOP": Case(
        LOOP_ACTIONS, {"l": "c", "c": "z"}, "l c c z", True, view="sequential"
    ),
    # The web app chains the children of an action between it and the next one
    "a failed child of an IF that goes on, before the next action": Case(
        {"if": if_(TRUE, "c", "", continueOnError=True), "c": fails(), "z": ok()},
        {"if": "c", "c": "z"},
        "if c z",
        False,
        view="sequential",
    ),
    "a failed child of a LOOP that goes on, before the next action": Case(
        {"l": {**loop("c"), "continueOnError": True}, "c": fails(), "z": ok()},
        {"l": "c", "c": "z"},
        "l c z",
        False,
        view="sequential",
    ),
    "a caught child before the next action": Case(
        {"try": try_("c", catchActions=["d"]), **oks("d z"), "c": fails()},
        {"try": "d", "d": "c", "c": "z"},
        "try c d z",
        True,
        view="sequential",
    ),
    "a failed child of a failed child before the next action": Case(
        {
            "if": if_(TRUE, "if2", "", continueOnError=True),
            "if2": if_(TRUE, "c", ""),
            "c": fails(),
            "z": ok(),
        },
        {"if": "if2", "if2": "c", "c": "z"},
        "if if2 c z",
        False,
        view="sequential",
    ),
    "the branch of a child that failed before its parent went on": Case(
        {
            "if": if_(TRUE, "if2", "", continueOnError=True),
            "if2": if_(TRUE, "c", ""),
            "c": fails(),
            **oks("y z"),
        },
        {"if": "z", "if2.true": "y"},
        "if if2 c z",
        False,
    ),
    "the exit of a drawn LOOP that did not run": drawn(
        Case(
            {"if": if_(FALSE, "l", ""), "l": loop("c"), **oks("c z")},
            {"if": "l|l", "l": "c|z"},
            "if z",
            True,
        )
    ),
}

CASES = EXPORTED_CASES | {
    "connection order": Case({"b": ok(), "a": ok()}, {"a": "b"}, "a b", True),
    "no failure strategy ends the run": Case(
        {"a": fails(), "b": ok(), "other": ok()}, {"a": "b"}, "a", False
    ),
    "stop ends the run": Case(
        {"a": fails(), "b": ok()}, {"a": "b"}, "a", False, "stop"
    ),
    "continue goes on": Case(
        {"a": fails(), "b": ok()}, {"a": "b"}, "a b", False, "continue"
    ),
    "retry acts as stop": Case(
        {"a": fails(), "b": ok()}, {"a": "b"}, "a", False, "retry"
    ),
    "pause acts as stop": Case(
        {"a": fails(), "b": ok()}, {"a": "b"}, "a", False, "pause"
    ),
    "an error route goes on": Case(
        {"a": fails(), "b": ok(), "h": ok(), "z": ok()},
        {"a": "b", "a.error": "h", "h": "z"},
        "a h z",
        False,
    ),
    "an error route wins over continue": Case(
        {"a": fails(), "b": ok(), "h": ok()},
        {"a": "b", "a.error": "h"},
        "a h",
        False,
        "continue",
    ),
    "continueOnError wins over stop": Case(
        {"a": fails(continueOnError=True), "b": ok()}, {"a": "b"}, "a b", False
    ),
    "continueOnError false wins over continue": Case(
        {"a": fails(execution={"continueOnError": False}), "b": ok()},
        {"a": "b"},
        "a",
        False,
        "continue",
    ),
    "a code action that goes on has failed": Case(
        {"a": code(True), "b": ok()}, {"a": "b"}, "a b", False
    ),
    "a code action that does not": Case(
        {"a": code(False), "b": ok()}, {"a": "b"}, "a", False, "continue"
    ),
    "success beside main": Case(
        {"a": ok(), "b": ok(), "s": ok()}, {"a": "b", "a.success": "s"}, "a b s", True
    ),
    "no success after a failure": Case(
        {"a": fails(), "b": ok(), "s": ok()},
        {"a": "b", "a.success": "s"},
        "a b",
        False,
        "continue",
    ),
    "true": Case(
        {"if": if_(TRUE), "t": ok(), "f": ok(), "m": ok(), "y": ok(), "n": ok()},
        {"if": "m", "if.true": "y", "if.false": "n"},
        "if t m y",
        True,
    ),
    "false": Case(
        {"if": if_(FALSE), "t": ok(), "f": ok(), "m": ok(), "y": ok(), "n": ok()},
        {"if": "m", "if.true": "y", "if.false": "n"},
        "if f m n",
        True,
    ),
    "case_N": Case(
        {"s": switch("2"), "t": ok(), "u": ok(), "d": ok()}
        | {i: ok() for i in ("m", "zero", "one", "none")},
        {"s": "m", "s.case_0": "zero", "s.case_1": "one", "s.default": "none"},
        "s u m one",
        True,
    ),
    "default": Case(
        {"s": switch("3"), "t": ok(), "u": ok(), "d": ok()}
        | {i: ok() for i in ("m", "zero", "none")},
        {"s": "m", "s.case_0": "zero", "s.default": "none"},
        "s d m none",
        True,
    ),
    "what the child that ran leads to": Case(
        {"if": if_(TRUE), "t": ok(), "f": ok(), "aft": ok(), "aff": ok()},
        {"t": "aft", "f": "aff"},
        "if t aft",
        True,
    ),
    "what the other child leads to": Case(
        {"if": if_(FALSE), "t": ok(), "f": ok(), "aft": ok(), "aff": ok()},
        {"t": "aft", "f": "aff"},
        "if f aff",
        True,
    ),
    "what a child of a child leads to": Case(
        {
            "l": loop("if", 1),
            "if": if_(TRUE),
            "t": ok(),
            "f": ok(),
            "aft": ok(),
            "aff": ok(),
        },
        {"t": "aft", "f": "aff"},
        "l if t aft",
        True,
    ),
    "what a child that broke the loop leads to": Case(
        {
            "l": loop("if", 3),
            "if": if_(TRUE, "t stop"),
            "t": ok(),
            "f": ok(),
            "stop": {"type": "BREAK", "config": {}},
            "aft": ok(),
            "y": ok(),
        },
        {"t": "aft", "if.true": "y"},
        "l if t stop y aft",
        True,
    ),
    "the error route of a child": Case(
        {
            "if": if_(TRUE, "t u"),
            "t": fails(),
            "u": ok(),
            "f": ok(),
            "h": ok(),
            "m": ok(),
        },
        {"if": "m", "t.error": "h"},
        "if t u m h",
        False,
    ),
    "a failed child ends the run": Case(
        {"if": if_(TRUE, "t u"), "t": fails(), "u": ok(), "f": ok(), "m": ok()},
        {"if": "m"},
        "if t",
        False,
    ),
    "a failed child under continue": Case(
        {
            "if": if_(TRUE, "t u"),
            "t": fails(),
            "u": ok(),
            "f": ok(),
            "m": ok(),
            "y": ok(),
        },
        {"if": "m", "if.true": "y"},
        "if t u m y",
        False,
        "continue",
    ),
    "a child that lets the run go on": Case(
        {
            "if": if_(TRUE, "t u"),
            "t": fails(continueOnError=True),
            "u": ok(),
            "f": ok(),
            "m": ok(),
        },
        {"if": "m"},
        "if t u m",
        False,
    ),
    "a failed loop with an error route": Case(
        {"l": loop("c", breakOnError=True), "c": fails(), "h": ok(), "z": ok()},
        {"l.error": "h", "c": "z"},
        "l c h",
        False,
    ),
    "a failed loop with an error route under continue": Case(
        {"l": loop("c"), "c": fails(), "h": ok(), "z": ok()},
        {"l.error": "h", "c": "z"},
        "l c c h",
        False,
        "continue",
    ),
    "breakOnError ends the loop, which has failed": Case(
        {"l": loop("c d", breakOnError=True), "c": fails(), "d": ok(), "z": ok()},
        {"l": "z"},
        "l c d z",
        False,
        "continue",
    ),
    "breakOnError unset": Case(
        {"l": loop("c"), "c": fails(), "z": ok()}, {"l": "z"}, "l c", False
    ),
    "breakOnError false tolerates": Case(
        {"l": loop("c d", breakOnError=False), "c": fails(), "d": ok(), "z": ok()},
        {"l": "z"},
        "l c d c d z",
        True,
        tolerated=2,
    ),
    "a tolerated failure in a nested action": Case(
        {
            "if": if_(TRUE, "l"),
            "l": loop("c", breakOnError=False),
            "c": fails(),
            "f": ok(),
        },
        {},
        "if l c c",
        True,
        tolerated=2,
    ),
    "a FOR that its limit cuts short": Case(
        {"l": loop("c", 3, maxIterations=2), "c": ok(), "z": ok()},
        {"l": "z"},
        "l c c",
        False,
    ),
    "a FOREACH that its limit cuts short": Case(
        {
            "l": loop(
                "c",
                loopType="FOREACH",
                collection={"type": "range", "end": 3},
                maxIterations=2,
            ),
            "c": ok(),
        },
        {},
        "l c c",
        False,
    ),
    "a WHILE that its limit cuts short": Case(
        {"l": loop("c", loopType="WHILE", condition=TRUE, maxIterations=2), "c": ok()},
        {},
        "l c c",
        False,
    ),
    "a WHILE that is done at its limit": Case(
        {
            "a": {"type": "SET_VARIABLE", "config": {"variableName": "i", "value": -1}},
            "l": loop(
                "c",
                loopType="WHILE",
                condition={"type": "expression", "expression": "i < 1"},
                maxIterations=2,
            ),
            "c": ok(),
        },
        {"a": "l"},
        "a l c c",
        True,
    ),
    "a caught failure": Case(
        {
            "try": try_("c d", catchActions=["e"]),
            "c": fails(),
            "d": ok(),
            "e": ok(),
            "z": ok(),
        },
        {"try": "z"},
        "try c e z",
        True,
    ),
    "a failure in finally": Case(
        {"try": try_("c", finallyActions=["e"]), "c": ok(), "e": fails(), "z": ok()},
        {"try": "z"},
        "try c e",
        False,
    ),
    "a failure in the last iteration": Case(
        {
            "l": loop("c", breakOnError=False),
            "c": fails_when("i == 1"),
            "z": ok(),
            "h": ok(),
        },
        {"c": "z", "c.error": "h"},
        "l c c h",
        True,
        tolerated=1,
    ),
    "BREAK after a tolerated failure in a TRY without CATCH": Case(
        {
            "l": loop("t", 3, breakOnError=False),
            "t": try_("c b"),
            "c": GOES_ON,
            "b": BREAK,
            "z": ok(),
        },
        {"l": "z"},
        "l t c b z",
        True,
        tolerated=1,
    ),
    "CONTINUE after a tolerated failure in a TRY without CATCH": Case(
        {
            "l": loop("t", 2, breakOnError=False),
            "t": try_("c b"),
            "c": GOES_ON,
            "b": CONTINUE,
            "z": ok(),
        },
        {"l": "z"},
        "l t c b t c b z",
        True,
        tolerated=2,
    ),
    "BREAK after a failure in an earlier iteration": Case(
        {
            "l": loop("c b", 3),
            "c": {**fails_when("i == 0"), "continueOnError": True},
            "b": {
                "type": "BREAK",
                "config": {"condition": {"type": "expression", "expression": "i == 1"}},
            },
        },
        {},
        "l c b c b",
        False,
    ),
    "BREAK after the loop": Case(
        {"l": loop("c"), "c": ok(), "b": BREAK, "z": ok()},
        {"l": "b", "b": "z"},
        "l c c b",
        False,
    ),
    "an IF that failed before its BREAK": Case(
        {
            "l": loop("if", 3, breakOnError=False),
            "if": if_(TRUE, "c b", ""),
            "c": GOES_ON,
            "b": BREAK,
            "h": ok(),
        },
        {"if.error": "h"},
        "l if c b h",
        True,
        tolerated=1,
    ),
    "an IF with a tolerated failure before its BREAK": Case(
        {
            "l": loop("if", 3),
            "if": if_(TRUE, "m b", ""),
            "m": loop("c", 1, breakOnError=False),
            "c": fails(),
            "b": BREAK,
        },
        {},
        "l if m c b",
        True,
        tolerated=1,
    ),
    "breakOnError after a failure that goes on": Case(
        {"l": loop("c", breakOnError=True), "c": GOES_ON, "z": ok()},
        {"l": "z"},
        "l c",
        False,
    ),
    "a TRY without CATCH": Case(
        {"try": try_("c"), "c": fails(), "z": ok()}, {"try": "z"}, "try c", False
    ),
    "a cycle beside a failure that ends the run": Case(
        {"a": fails(), **oks("b d")}, {"b": "d", "d": "b"}, "a", False
    ),
}


def _config(case: Case) -> Spec:
    """The case as workflow "wf", and a workflow "caller" that runs it."""
    connections: dict[str, Any] = {}
    for source, targets in case.routes.items():
        action_id, _, kind = source.partition(".")
        kind = kind or "main"
        connections.setdefault(action_id, {})[kind] = [
            [{"action": t, "type": kind, "index": 0} for t in output.split()]
            for output in targets.split("|")
        ]
    call = {"id": "call", "type": "RUN_WORKFLOW", "config": {"workflowId": "wf"}}
    workflows = [
        ("wf", [{"id": i, **spec} for i, spec in case.actions.items()], connections),
        ("caller", [call], {}),
    ]
    config: Spec = {
        "version": "2.0.0",
        "metadata": {"name": "agreement"},
        "states": [{"id": "s1", "name": "Start", "isInitial": True}],
        "workflows": [
            {"id": i, "name": i, "version": "1.0.0", "actions": a, "connections": c}
            for i, a, c in workflows
        ],
    }
    if case.view:
        workflow = config["workflows"][0]
        workflow |= {"format": "graph", "metadata": {"viewMode": case.view}}
        for action_id in case.actions:
            workflow["connections"].setdefault(action_id, {"main": []})
    if case.strategy:
        config["settings"] = {"execution": {"failureStrategy": case.strategy}}
    return config


class Verdict(NamedTuple):
    success: bool
    tolerated: int


def _run_by_cli(path: str) -> Verdict:
    out = Path(path).parent / "out"
    result = CliRunner().invoke(main, ["run", path, "-w", "wf", "-o", str(out)])
    summary = json.loads((out / "results.json").read_text())["summary"]
    return Verdict(result.exit_code == 0, len(summary["tolerated_errors"]))


def _run_by_json_runner(path: str, workflow_id: str = "wf") -> Verdict:
    runner = JSONRunner(path)
    assert runner.load_configuration()
    summaries = []
    execute = runner._execute

    def keep_summary(*args: Any, **kwargs: Any) -> Spec:
        summaries.append(execute(*args, **kwargs))
        return summaries[-1]

    runner._execute = keep_summary  # type: ignore[method-assign]
    success = runner.run(workflow_id)
    return Verdict(success, len(summaries[0]["tolerated_errors"]))


def _run_by_run_workflow(path: str) -> Verdict:
    return _run_by_json_runner(path, "caller")


def _wait(**extra: Any) -> Spec:
    return {"type": "WAIT", "config": {"waitFor": "time", "duration": 60_000}, **extra}


_VANISH = {
    "type": "VANISH",
    "config": {
        "target": {"type": "coordinates", "coordinates": {"x": 1, "y": 2}},
        "maxWaitTime": 60_000,
        "pollInterval": 60_000,
    },
}
_CONTINUES = {"continueOnError": True}
_CALL = {"type": "RUN_WORKFLOW", "config": {"workflowId": "waits"}}
_REPEATED = {"enabled": True, "maxRepeats": 1, "untilSuccess": True}

# Each waits for a minute in "w", its last action, and would make up for a failure of it
STOPPED = {
    "loop": Case({"l": loop("w", 1, breakOnError=False), "w": _wait()}, {}, "", False),
    "vanish": Case(
        {"l": loop("w", 1, breakOnError=False), "w": _VANISH}, {}, "", False
    ),
    "loop in a loop": Case(
        {
            "l": loop("m", 1, breakOnError=False),
            "m": loop("w", 1, breakOnError=False),
            "w": _wait(),
        },
        {},
        "",
        False,
    ),
    "continueOnError": Case(
        {"l": loop("w", 1, breakOnError=False), "w": _wait(execution=_CONTINUES)},
        {},
        "",
        False,
    ),
    "TRY": Case(
        {
            "l": loop("t", 1, breakOnError=False),
            "t": try_("w", catchActions=["h"], finallyActions=["h"]),
            "w": _wait(),
            "h": ok(),
        },
        {},
        "",
        False,
    ),
    "TRY without CATCH": Case(
        {
            "l": loop("t", 1, breakOnError=False),
            "t": try_("w") | {"execution": _CONTINUES},
            "w": _wait(),
        },
        {},
        "",
        False,
    ),
    "error connection": Case({"w": _wait(), "h": ok()}, {"w.error": "h"}, "", False),
    "strategy": Case(
        {"i": if_(TRUE, "w", ""), "w": _wait()}, {}, "", False, "continue"
    ),
    "called workflow": Case(
        {"l": loop("c", 1, breakOnError=False), "c": _CALL}, {}, "", False
    ),
    "repeated workflow": Case(
        {
            "l": loop("c", 1, breakOnError=False),
            "c": {
                "type": "RUN_WORKFLOW",
                "config": {"workflowId": "waits", "workflowRepetition": _REPEATED},
            },
        },
        {},
        "",
        False,
    ),
}


ENTRY_POINTS: dict[str, Callable[[str], Verdict]] = {
    "CLI": _run_by_cli,
    "JSONRunner": _run_by_json_runner,
    "RUN_WORKFLOW": _run_by_run_workflow,
}


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    yield
    navigation_api.reset_for_tests()
    registry.clear_all()


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The IDs of all actions that run, nested ones too, but not the call itself."""
    ids: list[str] = []
    delegate = DelegatingActionExecutor._delegate_to_executor

    async def record(self: Any, action: Any, typed_config: Any) -> Any:
        if action.id != "call":
            ids.append(action.id)
        return await delegate(self, action, typed_config)

    monkeypatch.setattr(DelegatingActionExecutor, "_delegate_to_executor", record)
    return ids


@pytest.mark.parametrize("name", CASES)
def test_every_entry_point_runs_the_same_actions(
    name: str, tmp_path: Path, ran: list[str]
):
    case = CASES[name]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_config(case)))

    seen = {}
    for entry_point, run in ENTRY_POINTS.items():
        ran.clear()
        verdict = run(str(path))
        seen[entry_point] = (" ".join(ran), *verdict)

    expected = (case.ran, case.succeeds, case.tolerated)
    assert seen == dict.fromkeys(ENTRY_POINTS, expected)


@pytest.mark.parametrize("name", STOPPED)
def test_a_stop_is_no_failure_that_anything_makes_up_for(
    name: str, tmp_path: Path, ran: list[str], monkeypatch: pytest.MonkeyPatch
):
    config = _config(STOPPED[name])
    waits = {"id": "waits", "name": "waits", "version": "1.0.0", "connections": {}}
    config["workflows"].append({**waits, "actions": [{"id": "w", **_wait()}]})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr(TargetResolver, "resolve", _still_there)

    def stopped(_self: Any, seconds: float, stop: Any = None) -> bool:
        """Request a stop as soon as the action waits."""
        if seconds == 60:
            stop.set()
        return not (stop and stop.is_set())

    monkeypatch.setattr(TimeWrapper, "wait", stopped)

    for run in ENTRY_POINTS.values():
        ran.clear()
        assert run(str(path)) == Verdict(False, 0)
        assert ran[-1] == "w"  # Nothing after it, and it only once
        assert ran.count("w") == 1


async def _still_there(*_args: Any, **_kwargs: Any) -> ActionResult:
    return ActionResultBuilder().with_success(True).build()
