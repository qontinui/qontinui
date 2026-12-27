"""BREAK and CONTINUE reach the loop around them, whatever is nested in between."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from qontinui.action_executors.delegating_executor import ActionOutcome, DelegatingActionExecutor
from qontinui.action_executors.navigation import NavigationActionExecutor
from qontinui.actions.control_flow.condition_evaluator import ConditionEvaluator
from qontinui.actions.control_flow.loop_executor import LoopExecutor
from qontinui.config import Action, Workflow
from qontinui.config.models.nesting import ActionIndex
from qontinui.json_executor.config_parser import ExecutionSettings

TRUE = {"type": "expression", "expression": "True"}

SIGNALS = pytest.mark.parametrize("signal", ["BREAK", "CONTINUE"])


class Run:
    """One action of a configuration, run through DelegatingActionExecutor."""

    def __init__(
        self, actions: dict[str, Action], start: str, *called: Workflow, strategy: str = "stop"
    ) -> None:
        workflows = [SimpleNamespace(id="main", actions=list(actions.values())), *called]
        executor = DelegatingActionExecutor(
            SimpleNamespace(
                workflows=workflows,
                action_index=ActionIndex(workflows),
                workflow_map={w.id: w for w in called},
                execution_settings=ExecutionSettings(failure_strategy=strategy),
            )
        )
        self.events: list[dict[str, Any]] = []
        executor._emit_event = lambda _name, data: self.events.append(data)  # type: ignore[method-assign]
        self.outcome: ActionOutcome = asyncio.run(executor.run_action(actions[start]))
        self.steps = [
            e["action_id"]
            for e in self.events
            if e["action_type"] == "SET_VARIABLE" and "attempts" in e
        ]
        self.failed = {e["action_id"]: e["error"] for e in self.events if not e["success"]}

    def iterations(self, loop_id: str) -> list[int]:
        return [
            e["iterations_completed"]
            for e in self.events
            if e["action_id"] == loop_id and "iterations_completed" in e
        ]


def actions(**configs: tuple[str, dict[str, Any]]) -> dict[str, Action]:
    """Actions by ID, with steps that only leave a trace of having run."""
    steps = {
        i: ("SET_VARIABLE", {"variableName": i, "value": 1})
        for i in ("before", "after", "cleanup", "handler")
    }
    return {
        i: Action(id=i, type=action_type, config=config)
        for i, (action_type, config) in (steps | configs).items()
    }


def loop(*body: str, iterations: int = 3) -> tuple[str, dict[str, Any]]:
    return "LOOP", {
        "loopType": "FOR",
        "iterations": iterations,
        "iteratorVariable": "i",
        "actions": list(body),
    }


def try_catch(*body: str, **config: list[str]) -> tuple[str, dict[str, Any]]:
    return "TRY_CATCH", {"tryActions": list(body)} | config


NESTINGS = {
    "loop": {},
    "if": {"nest": ("IF", {"condition": TRUE, "thenActions": ["signal", "after"]})},
    "else": {
        "nest": (
            "IF",
            {
                "condition": {"type": "expression", "expression": "False"},
                "thenActions": [],
                "elseActions": ["signal", "after"],
            },
        )
    },
    "switch": {
        "nest": (
            "SWITCH",
            {"expression": "1", "cases": [{"value": 1, "actions": ["signal", "after"]}]},
        )
    },
    "try": {"nest": try_catch("signal", "after", catchActions=["handler"])},
    "if-in-switch-in-try": {
        "nest": try_catch("switch", "after", catchActions=["handler"]),
        "switch": (
            "SWITCH",
            {"expression": "1", "cases": [], "defaultActions": ["if", "after"]},
        ),
        "if": ("IF", {"condition": TRUE, "thenActions": ["signal", "after"]}),
    },
}


@SIGNALS
@pytest.mark.parametrize("nesting", NESTINGS.values(), ids=NESTINGS)
def test_the_signal_reaches_the_loop(signal: str, nesting: dict[str, Any]):
    body = ["before", "nest" if nesting else "signal", "after"]
    run = Run(actions(loop=loop(*body), signal=(signal, {}), **nesting), "loop")

    iterations = 1 if signal == "BREAK" else 3
    assert run.outcome.success
    assert run.iterations("loop") == [iterations]
    assert run.steps == ["before"] * iterations
    assert run.failed == {}


@SIGNALS
def test_finally_runs_before_the_loop_goes_on(signal: str):
    run = Run(
        actions(
            loop=loop("try", "after", iterations=2),
            **{"try": try_catch("signal", catchActions=["handler"], finallyActions=["cleanup"])},
            signal=(signal, {}),
        ),
        "loop",
    )
    assert run.steps == ["cleanup"] * (1 if signal == "BREAK" else 2)
    assert run.failed == {}


@pytest.mark.parametrize("block", ["catchActions", "finallyActions"])
def test_a_break_in_another_block_of_try_catch_ends_the_loop(block: str):
    config = {"catchActions": ["handler"], "finallyActions": ["cleanup"]} | {
        block: ["signal", "after"]
    }
    run = Run(
        actions(
            loop=loop("try", "after"),
            **{"try": try_catch("bad", **config)},
            bad=("SWITCH", {"expression": "1 / 0", "cases": []}),
            signal=("BREAK", {}),
        ),
        "loop",
    )
    assert set(run.failed) == {"bad"}
    assert run.iterations("loop") == [1]
    assert run.steps == ["cleanup" if block == "catchActions" else "handler"]


def test_a_break_ends_only_the_inner_loop():
    run = Run(
        actions(
            outer=loop("inner", "after", iterations=2),
            inner=loop("if", iterations=5),
            **{"if": ("IF", {"condition": TRUE, "thenActions": ["signal"]})},
            signal=("BREAK", {}),
        ),
        "outer",
    )
    assert run.iterations("inner") == [1, 1]
    assert run.iterations("outer") == [2]
    assert run.steps == ["after", "after"]


@pytest.mark.parametrize("signal, steps", [("BREAK", 2), ("CONTINUE", 4)])
def test_a_condition_of_its_own_decides(signal: str, steps: int):
    condition = {
        "type": "variable",
        "variableName": "i",
        "operator": "==",
        "expectedValue": 2,
    }
    run = Run(
        actions(
            loop=loop("if", "after", iterations=5),
            **{"if": ("IF", {"condition": TRUE, "thenActions": ["signal"]})},
            signal=(signal, {"condition": condition}),
        ),
        "loop",
    )
    assert run.steps == ["after"] * steps
    assert run.failed == {}


@SIGNALS
@pytest.mark.parametrize("start", ["signal", "if", "loop-before"])
def test_outside_a_loop_it_is_a_failure(signal: str, start: str):
    built = actions(
        signal=(signal, {}),
        **{"if": ("IF", {"condition": TRUE, "thenActions": ["signal"]}), "loop-before": loop("if")},
    )
    if start == "loop-before":
        assert Run(built, "loop-before").failed == {}
        start = "signal"  # A loop that ended leaves nothing to signal
    run = Run(built, start)

    assert not run.outcome.success
    assert f"{signal} is not inside a loop" in run.failed["signal"]
    if start == "signal":
        assert f"{signal} is not inside a loop" in str(run.outcome.error)
    assert not any(e["success"] for e in run.events)


@SIGNALS
def test_a_called_workflow_cannot_end_its_caller_s_loop(signal: str):
    called = Workflow.model_validate(
        {
            "id": "called",
            "name": "called",
            "version": "1.0.0",
            "format": "graph",
            "actions": [
                {"id": "called-signal", "type": signal, "config": {}},
                {
                    "id": "called-step",
                    "type": "SET_VARIABLE",
                    "config": {"variableName": "x", "value": 1},
                },
            ],
            "connections": {
                "called-signal": {"main": [[{"action": "called-step", "type": "main", "index": 0}]]}
            },
        }
    )
    run = Run(
        actions(
            loop=loop("call", "after", iterations=2),
            call=("RUN_WORKFLOW", {"workflowId": "called"}),
        ),
        "loop",
        called,
        strategy="continue",
    )
    assert run.iterations("loop") == [2]
    assert run.steps == ["called-step", "after"] * 2
    assert "is not inside a loop of its workflow" in run.failed["called-signal"]
    assert "call" in run.failed


def test_a_called_workflow_s_own_loop_can_be_ended():
    called = Workflow.model_validate(
        {
            "id": "called",
            "name": "called",
            "version": "1.0.0",
            "format": "graph",
            "actions": [
                {"id": "own", "type": "LOOP", "config": loop("own-break")[1]},
                {"id": "own-break", "type": "BREAK", "config": {}},
            ],
            "connections": {},
        }
    )
    run = Run(actions(call=("RUN_WORKFLOW", {"workflowId": "called"})), "call", called)
    assert run.outcome.success
    assert run.iterations("own") == [1]
    assert run.failed == {}


def test_a_loop_of_a_called_workflow_keeps_its_iterator_to_itself():
    """Its caller's loop, which counts with the same name, has variables of its own."""
    has_stopped_at_two = {"type": "expression", "expression": "1 / (i == 2)"}
    called = Workflow.model_validate(
        {
            "id": "called",
            "name": "called",
            "version": "1.0.0",
            "format": "graph",
            "actions": [
                {"id": "own", "type": "LOOP", "config": loop()[1]},
                {
                    "id": "own-step",
                    "type": "SET_VARIABLE",
                    "config": {"variableName": "x", "valueSource": has_stopped_at_two},
                },
            ],
            "connections": {"own": {"main": [[{"action": "own-step", "type": "main", "index": 0}]]}},
        }
    )
    run = Run(
        actions(loop=loop("call"), call=("RUN_WORKFLOW", {"workflowId": "called"})),
        "loop",
        called,
    )
    assert run.outcome.success, run.failed
    assert run.steps == ["own-step"] * 3


FAILS = ("SET_VARIABLE", {"variableName": "x", "expression": "1 / 0"})


@SIGNALS
def test_a_failure_before_the_signal_is_caught(signal: str):
    run = Run(
        actions(
            loop=loop("try"),
            **{"try": try_catch("fails", "signal", catchActions=["handler"])},
            fails=FAILS,
            signal=(signal, {}),
        ),
        "loop",
        strategy="continue",
    )

    assert run.steps == ["fails", "handler"] * (1 if signal == "BREAK" else 3)
    assert run.outcome.success


@SIGNALS
@pytest.mark.parametrize(
    "nest, failures",
    [
        (("IF", {"condition": TRUE, "thenActions": ["fails", "signal"]}), 1),
        (("SWITCH", {"expression": "1", "cases": [], "defaultActions": ["fails", "signal"]}), 1),
        (try_catch("fails", "signal"), 1),
        (try_catch("fails", finallyActions=["signal"]), 1),
        (try_catch("fails", "signal", finallyActions=["fails", "signal"]), 2),
        (try_catch("fails", catchActions=["fails", "signal"], finallyActions=["signal"]), 1),
    ],
    ids=["if", "switch", "try", "finally", "try-and-finally", "catch-and-finally"],
)
def test_a_failure_before_the_signal_reaches_the_loop(
    monkeypatch: pytest.MonkeyPatch, signal: str, nest: tuple[str, dict], failures: int
):
    results = []
    execute_loop = LoopExecutor.execute_loop

    async def record(self: LoopExecutor, *args: Any) -> dict[str, Any]:
        results.append(await execute_loop(self, *args))
        return results[-1]

    monkeypatch.setattr(LoopExecutor, "execute_loop", record)
    outer = loop("nest")
    outer[1]["breakOnError"] = True
    built = actions(loop=outer, nest=nest, fails=FAILS, signal=(signal, {}))
    run = Run(built, "loop", strategy="continue")

    # breakOnError ends the loop for a CONTINUE as well
    assert run.iterations("loop") == [1]
    assert len(results[0]["errors"]) == failures
    assert not run.outcome.success


@pytest.mark.parametrize("until_success", [True, False])
def test_no_repetition_starts_after_the_time_limit(
    monkeypatch: pytest.MonkeyPatch, until_success: bool
):
    called = Workflow(id="w", name="w", version="1.0", format="graph", actions=[], connections={})
    repetition = {
        "enabled": True,
        "maxRepeats": 5,
        "delay": 1000,
        "untilSuccess": until_success,
    }
    action = Action(
        id="run",
        type="RUN_WORKFLOW",
        config={"workflowId": "w", "workflowRepetition": repetition},
    )
    executor = DelegatingActionExecutor(
        SimpleNamespace(action_index=ActionIndex(), workflow_map={"w": called})
    )
    runs, waits = [], []

    async def once(*_: Any) -> ActionOutcome:
        runs.append(1)
        if len(runs) == 2:
            executor.context.deadline = 0.0
        return ActionOutcome(success=not until_success)

    monkeypatch.setattr(NavigationActionExecutor, "_execute_workflow_once", once)
    monkeypatch.setattr(executor.context.time, "wait", lambda seconds, _stop: waits.append(seconds))

    outcome = asyncio.run(executor.run_action(action))

    assert not outcome.success
    assert (len(runs), waits) == (2, [1.0])


def test_a_while_loop_ends_at_the_time_limit(monkeypatch: pytest.MonkeyPatch):
    seen = []

    async def condition(_self: Any, _config: Any) -> bool:
        seen.append(1)
        return True

    monkeypatch.setattr(ConditionEvaluator, "evaluate_condition", condition)
    loop_action = Action(
        id="loop",
        type="LOOP",
        config={"loopType": "WHILE", "condition": TRUE, "maxIterations": 50, "actions": ["w"]},
    )
    wait = Action(id="w", type="SET_VARIABLE", config={"variableName": "w", "value": 1})
    executor = DelegatingActionExecutor(
        SimpleNamespace(
            action_index=ActionIndex([SimpleNamespace(id="main", actions=[loop_action, wait])]),
            workflow_map={},
        )
    )
    executor.context.deadline = 100.0
    clock = iter([0.0] * 5)
    monkeypatch.setattr(
        "qontinui.action_executors.base.time",
        SimpleNamespace(monotonic=lambda: next(clock, 200.0)),
    )

    outcome = asyncio.run(executor.run_action(loop_action))

    assert not outcome.success
    assert len(seen) < 5


def test_no_retry_starts_after_the_time_limit(monkeypatch: pytest.MonkeyPatch):
    action = Action(id="a", type="WAIT", config={}, execution={"retryCount": 5})
    executor = DelegatingActionExecutor(
        SimpleNamespace(action_index=ActionIndex(), workflow_map={})
    )
    attempts = []

    async def attempt(*_: Any) -> bool:
        attempts.append(1)
        executor.context.deadline = 0.0
        return False

    monkeypatch.setattr(executor, "_delegate_to_executor", attempt)
    monkeypatch.setattr(executor.time_wrapper, "wait", lambda *_args: None)

    outcome = asyncio.run(executor.run_action(action))

    assert isinstance(outcome.error, TimeoutError)
    assert len(attempts) == 1
