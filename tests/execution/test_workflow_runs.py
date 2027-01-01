"""What a run of JSONRunner reports, where it starts, and how it is stopped."""

import copy
import json
import logging
import pickle
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qontinui import navigation_api
from qontinui.action_executors import DelegatingActionExecutor
from qontinui.config.models.nesting import ActionIndex
from qontinui.exceptions import ActionExecutionError
from qontinui.json_executor import JSONRunner
from qontinui.json_executor.config_parser import ConfigParser, QontinuiConfig

from .._work_counter import count_lines
from .test_entry_points_agree import (
    TRUE,
    _clean_registry,
    fails,
    fails_when,
    if_,
    loop,
    ok,
    ran,
    switch,
    try_,
)

__all__ = ["_clean_registry", "ran"]

Spec = dict[str, Any]


def workflow(
    workflow_id: str, connections: Spec | None = None, **actions: Spec
) -> Spec:
    routes: Spec = {}
    for (source, kind), target in (connections or {}).items():
        route = [[{"action": target, "type": "main", "index": 0}]]
        routes.setdefault(source, {})[kind] = route
    return {
        "id": workflow_id,
        "name": workflow_id,
        "version": "1.0.0",
        "actions": [{"id": i.rstrip("_"), **spec} for i, spec in actions.items()],
        "connections": routes,
    }


def call(workflow_id: str, **repetition: Any) -> Spec:
    config: Spec = {"workflowId": workflow_id}
    if repetition:
        config["repetition"] = {"enabled": True, **repetition}
    return {"type": "RUN_WORKFLOW", "config": config}


Load = Callable[..., JSONRunner]


@pytest.fixture
def load(tmp_path: Path) -> Load:
    def load(*workflows: Spec, loads: bool = True, **config: Any) -> JSONRunner:
        data = {
            "version": "2.0.0",
            "metadata": {"name": "runs"},
            "states": [
                {"id": "s1", "name": "Start", "isInitial": True},
                {"id": "s2", "name": "Other"},
            ],
            "workflows": list(workflows),
            **config,
        }
        path = tmp_path / "config.json"
        path.write_text(json.dumps(data))
        runner = JSONRunner(str(path))
        assert runner.load_configuration() is loads
        return runner

    return load


def summary_of(runner: JSONRunner, workflow_id: str = "wf") -> Spec:
    assert runner.config is not None
    return runner.execute_workflow(runner.config.workflow_map[workflow_id])


# Why a run failed

DIVISION = "ZeroDivisionError"


@pytest.mark.parametrize(
    "actions",
    [
        {"if_": if_(TRUE, "c", ""), "c": fails()},
        {
            "s": {
                **switch("9"),
                "config": {
                    **switch("9")["config"],
                    "cases": [],
                    "defaultActions": ["c"],
                },
            },
            "c": fails(),
        },
        {"l": loop("c"), "c": fails()},
        {"l": loop("c", breakOnError=True), "c": fails()},
        {"try_": try_("c"), "c": fails()},
        {"try_": try_("d", catchActions=["c"]), "c": fails(), "d": fails()},
        {"l": loop("if"), "if_": if_(TRUE, "c", ""), "c": fails()},
        {"call": call("called")},
        {"call": call("called", maxRepeats=1)},
        {"call": call("called", maxRepeats=1, untilSuccess=True)},
        {"l": loop("call"), "call": call("called")},
    ],
    ids=["if", "switch", "loop", "break-on-error", "try", "catch", "nested", "call"]
    + ["repeated-call", "call-until-success", "call-in-a-loop"],
)
def test_a_failure_names_the_action_that_caused_it(
    load: Load, actions: dict[str, Spec]
):
    runner = load(workflow("wf", **actions), workflow("called", c=fails()))

    [error] = summary_of(runner)["errors"]

    assert "action 'c' failed" in error["error"]
    assert DIVISION in error["error"]


async def test_the_reason_an_executor_only_reports_is_the_error(
    monkeypatch: pytest.MonkeyPatch,
):
    from qontinui.action_executors import delegating_executor
    from qontinui.config import Action

    executor = DelegatingActionExecutor(SimpleNamespace(workflows=[]))

    async def execute(action: Any, _config: Any) -> bool:
        executor.context.emit_action_event(
            action.type, action.id, False, {"error": "too slow"}
        )
        return False

    monkeypatch.setattr(
        delegating_executor,
        "create_executor",
        lambda *_: SimpleNamespace(execute=execute),
    )

    outcome = await executor.run_action(Action(id="w", type="WAIT", config={}))

    assert isinstance(outcome.error, ActionExecutionError)
    assert outcome.error.context["reason"] == "too slow"


def test_a_missing_child_is_named(load: Load):
    [error] = summary_of(load(workflow("wf", l=loop("gone"))))["errors"]

    assert "action 'gone' failed: there is no such action" in error["error"]


def test_tolerated_failures_are_listed_apart(load: Load):
    runner = load(
        workflow("wf", l=loop("c", breakOnError=False), c=fails_when("i == 1"))
    )

    summary = summary_of(runner)

    assert (summary["success"], summary["errors"]) == (True, [])
    [tolerated] = summary["tolerated_errors"]
    assert tolerated["action_id"] == "c"
    assert DIVISION in tolerated["error"]


def test_a_called_workflow_that_cannot_be_walked_fails(load: Load, ran: list[str]):
    broken = workflow("called", {("a", "main"): "nowhere"}, a=ok())

    [error] = summary_of(load(workflow("wf", call=call("called")), broken))["errors"]

    assert "nowhere" in error["error"]
    assert "a" not in ran


def test_a_connection_that_is_never_followed_is_reported(
    load: Load, caplog: pytest.LogCaptureFixture
):
    runner = load(workflow("wf", {("a", "true"): "b"}, a=ok(), b=ok()))
    with caplog.at_level(logging.WARNING):
        summary_of(runner)
    assert "'true' connections of 'a' are never followed" in caplog.text


def test_a_loop_body_drawn_to_another_action_is_refused(load: Load, ran: list[str]):
    called = workflow("called", {("l", "main"): "z"}, l=loop("c"), c=ok(), z=ok())
    called["metadata"] = {"viewMode": "graph"}

    [error] = summary_of(load(workflow("wf", call=call("called")), called))["errors"]

    assert "body output of loop 'l' leads to 'z'" in error["error"]
    assert not {"l", "z"} & set(ran)


@pytest.mark.parametrize("signal", ["BREAK", "CONTINUE"])
def test_a_loop_that_is_over_cannot_be_signalled(
    load: Load, ran: list[str], signal: str
):
    late = {"type": signal, "config": {}}
    runner = load(
        workflow(
            "wf",
            {("l", "main"): "late", ("late", "main"): "z"},
            l=loop("c", 1),
            c=ok(),
            late=late,
            z=ok(),
        )
    )

    [error] = summary_of(runner)["errors"]

    assert f"{signal} is not inside a loop" in error["error"]
    assert "z" not in ran


# Repetition


def count_up(name: str = "n") -> Spec:
    source = {"type": "expression", "expression": f"{name} + 1"}
    return {
        "type": "SET_VARIABLE",
        "config": {"variableName": name, "valueSource": source, "scope": "global"},
    }


def counted(expression: str) -> Spec:
    """Workflow "called", which fails when the expression holds for its run number."""
    return workflow(
        "called", {("count", "main"): "c"}, count=count_up(), c=fails_when(expression)
    )


START: Spec = {
    "type": "SET_VARIABLE",
    "config": {"variableName": "n", "value": 0, "scope": "global"},
}


@pytest.mark.parametrize(
    "expression, repetition, strategy, runs, success, tolerated",
    [
        ("False", {}, "stop", 3, True, 0),
        ("n == 2", {}, "stop", 2, False, 0),
        ("n == 2", {}, "continue", 3, False, 0),
        ("n < 3", {"untilSuccess": True}, "stop", 3, True, 2),
        ("True", {"untilSuccess": True}, "stop", 3, False, 0),
        ("False", {"untilSuccess": True}, "stop", 1, True, 0),
    ],
)
def test_a_repeated_workflow_succeeds_only_if_its_runs_did(
    load: Load,
    ran: list[str],
    expression: str,
    repetition: Spec,
    strategy: str,
    runs: int,
    success: bool,
    tolerated: int,
):
    runner = load(
        workflow(
            "wf",
            {("start", "main"): "rep"},
            start=START,
            rep=call("called", maxRepeats=2, **repetition),
        ),
        counted(expression),
        settings={"execution": {"failureStrategy": strategy}},
    )

    summary = summary_of(runner)

    assert ran.count("c") == runs
    assert summary["success"] is success
    assert len(summary["tolerated_errors"]) == tolerated


def test_a_repetition_is_read_as_the_format_defines_it(load: Load, ran: list[str]):
    repetition = {"enabled": True, "maxRepeats": 2, "delay": None, "untilSuccess": None}
    rep = {"type": "RUN_WORKFLOW", "config": {"workflowId": "called", "repetition": repetition}}
    runner = load(workflow("wf", rep=rep), workflow("called", c=ok()))

    assert summary_of(runner)["success"]
    assert ran.count("c") == 3


@pytest.mark.parametrize(
    "repeats, runs",
    [
        # what qontinui-web's exporter writes
        ({"workflowRepetition": 2}, 3),
        # the format's name wins, in either order
        ({"repetition": 1, "workflowRepetition": 3}, 2),
        ({"workflowRepetition": 3, "repetition": 1}, 2),
    ],
)
def test_a_repetition_is_also_read_as_the_web_exporter_writes_it(
    load: Load, ran: list[str], repeats: dict[str, int], runs: int
):
    config: Spec = {"workflowId": "called"}
    for key, max_repeats in repeats.items():
        config[key] = {"enabled": True, "maxRepeats": max_repeats}
    rep = {"type": "RUN_WORKFLOW", "config": config}
    runner = load(workflow("wf", rep=rep), workflow("called", c=ok()))

    assert summary_of(runner)["success"]
    assert ran.count("c") == runs


@pytest.mark.parametrize("key", ["repetition", "workflowRepetition"])
@pytest.mark.parametrize(
    "repetition, field",
    [
        ({"maxRepeats": -1}, "maxRepeats"),
        ({"maxRepeats": -3, "untilSuccess": True}, "maxRepeats"),
        ({"maxRepeats": 2, "delay": -1}, "delay"),
        ({"enabled": False, "maxRepeats": -1}, "maxRepeats"),
    ],
)
def test_a_negative_repetition_is_refused(
    load: Load,
    capsys: pytest.CaptureFixture[str],
    key: str,
    repetition: Spec,
    field: str,
):
    config = {"workflowId": "called", key: {"enabled": True, **repetition}}
    rep = {"type": "RUN_WORKFLOW", "config": config}
    load(workflow("wf", rep=rep), workflow("called", c=ok()), loads=False)

    problem = f"{key}.{field}: Input should be greater than or equal to 0"
    assert f"action 'rep': {problem}" in capsys.readouterr().out


@pytest.mark.parametrize("key", ["repetition", "workflowRepetition"])
@pytest.mark.parametrize(
    "repetition", [{"enabled": False}, {"enabled": True, "maxRepeats": 2.5}, False]
)
def test_another_invalid_repetition_fails_only_its_action(
    load: Load,
    ran: list[str],
    capsys: pytest.CaptureFixture[str],
    key: str,
    repetition: Any,
):
    config = {"workflowId": "called", key: repetition}
    rep = {"type": "RUN_WORKFLOW", "config": config}
    runner = load(workflow("wf", rep=rep), workflow("called", c=ok()))

    assert "action rep of workflow wf cannot run" in capsys.readouterr().out
    assert summary_of(runner, "called")["success"]
    assert ran == ["c"]
    assert not summary_of(runner)["success"]


def test_a_repetition_of_zero_runs_the_workflow_once(load: Load, ran: list[str]):
    rep = call("called", maxRepeats=0, delay=0)
    runner = load(workflow("wf", rep=rep), workflow("called", c=ok()))

    assert summary_of(runner)["success"]
    assert ran.count("c") == 1


@pytest.mark.parametrize("repetition, runs", [({}, 1), ({"untilSuccess": True}, 3)])
@pytest.mark.parametrize("strategy", ["stop", "continue"])
def test_a_repeated_workflow_with_an_error_route_goes_only_there(
    load: Load, ran: list[str], strategy: str, repetition: Spec, runs: int
):
    runner = load(
        workflow(
            "wf",
            {("rep", "error"): "h", ("rep", "main"): "z"},
            rep=call("called", maxRepeats=2, **repetition),
            h=ok(),
            z=ok(),
        ),
        workflow("called", c=fails()),
        settings={"execution": {"failureStrategy": strategy}},
    )

    assert not summary_of(runner)["success"]
    assert [i for i in ran if i != "rep"] == ["c"] * runs + ["h"]


# Workflows that call themselves


@pytest.mark.parametrize(
    "workflows, names",
    [
        ([workflow("wf", c=call("wf"))], "'wf' -> 'wf'"),
        (
            [workflow("wf", c=call("other")), workflow("other", c=call("wf"))],
            "'wf' -> 'other' -> 'wf'",
        ),
        (
            [
                workflow(
                    "wf",
                    i=if_(TRUE, "l", ""),
                    l=loop("t", 1),
                    t=try_("c"),
                    c=call("wf"),
                )
            ],
            "'wf' -> 'wf'",
        ),
        # Would call the workflow again at every level
        ([workflow("wf", c=call("wf", maxRepeats=3, untilSuccess=True))], "'wf'"),
        (
            [
                workflow(
                    "wf", l=loop("c", 3, breakOnError=False), c=call("wf"), after=ok()
                )
            ],
            "'wf' -> 'wf'",
        ),
        (
            [workflow("wf", c={**call("wf"), "execution": {"retryCount": 2}})],
            "'wf' -> 'wf'",
        ),
    ],
    ids=["itself", "each other", "control flow", "repeated", "loop", "retried"],
)
def test_endless_recursion_ends_the_run_and_names_the_workflows(
    load: Load, ran: list[str], workflows: list[Spec], names: str
):
    summary = summary_of(load(*workflows))

    assert not summary["success"]
    reason = summary["errors"][0]["error"]
    assert "workflows are nested more than 50 deep" in reason
    assert names in reason
    assert len(reason) < 5000
    assert ran.count("after") == 0


def test_recursion_that_a_condition_ends_is_no_failure(load: Load, ran: list[str]):
    recursive = workflow(
        "called",
        {("count", "main"): "if"},
        count=count_up(),
        if_=if_({"type": "expression", "expression": "n < 40"}, "again", ""),
        again=call("called"),
    )
    runner = load(
        workflow("wf", {("start", "main"): "go"}, start=START, go=call("called")),
        recursive,
    )

    # The depth is counted anew in the second run
    for _ in range(2):
        ran.clear()
        assert summary_of(runner)["success"]
        assert ran.count("count") == 40


# Stopping


def stop_at(
    monkeypatch: pytest.MonkeyPatch, runner: JSONRunner, action_id: str
) -> None:
    """Ask the runner to stop while it runs this action."""
    delegate = DelegatingActionExecutor._delegate_to_executor

    async def stop(self: Any, action: Any, config: Any) -> Any:
        if action.id == action_id:
            runner.request_stop()
        return await delegate(self, action, config)

    monkeypatch.setattr(DelegatingActionExecutor, "_delegate_to_executor", stop)


@pytest.mark.parametrize(
    "actions",
    [
        {"stop": ok(), "after": ok()},
        {"l": loop("stop after", 5, breakOnError=False), "stop": ok(), "after": ok()},
        {"l": loop("stop", 5, breakOnError=False), "stop": ok()},
        {"try_": try_("stop c", catchActions=["d"], finallyActions=["e"])}
        | {i: ok() for i in ("stop", "c", "d", "e")},
        {"call": call("called"), "after": ok()},
        {"call": call("stopping", maxRepeats=4), "after": ok()},
        {"call": call("stopping", maxRepeats=4, untilSuccess=True), "after": ok()},
    ],
    ids=[
        "sequence",
        "loop",
        "iterations",
        "try",
        "called",
        "repeated",
        "until-success",
    ],
)
def test_a_stop_request_ends_the_run_before_the_next_action(
    load: Load,
    monkeypatch: pytest.MonkeyPatch,
    ran: list[str],
    actions: dict[str, Spec],
):
    route = {("stop", "main"): "after"} if list(actions) == ["stop", "after"] else {}
    if "call" in actions:
        route = {("call", "main"): "after"}
    runner = load(
        workflow("wf", route, **actions),
        workflow("called", {("stop", "main"): "x"}, stop=ok(), x=ok()),
        workflow("stopping", {("stop", "main"): "x"}, stop=ok(), x=ok()),
        # Goes on after any failure, but not after a stop
        settings={"execution": {"failureStrategy": "continue"}},
    )
    stop_at(monkeypatch, runner, "stop")

    summary = summary_of(runner)

    assert ran[-1] == "stop"
    assert ran.count("stop") == 1
    assert not summary["success"]
    assert "a stop was requested" in str(summary["errors"])


@pytest.mark.parametrize("strategy", ["stop", "continue"])
@pytest.mark.parametrize(
    "body, inner, reason",
    [
        ("stop after", {}, "action 'after' failed: not started: a stop was requested"),
        ("after stop", {}, "a stop was requested"),
        (
            "if",
            {"if_": if_(TRUE, "stop after", "")},
            "a stop was requested",
        ),
    ],
    ids=["within an iteration", "between iterations", "nested"],
)
def test_a_stop_is_no_failure_that_a_loop_tolerates(
    load: Load,
    monkeypatch: pytest.MonkeyPatch,
    ran: list[str],
    strategy: str,
    body: str,
    inner: dict[str, Spec],
    reason: str,
):
    runner = load(
        workflow(
            "wf",
            {("l", "main"): "z", ("z", "main"): "last", ("z", "error"): "last"},
            l=loop(body, 5, breakOnError=False),
            stop=ok(),
            after=ok(),
            z=ok(),
            last=ok(),
            **inner,
        ),
        settings={"execution": {"failureStrategy": strategy}},
    )
    stop_at(monkeypatch, runner, "stop")

    summary = summary_of(runner)

    assert ran[-1] == "stop"
    assert not summary["success"]
    [error] = summary["errors"]
    assert error["action_id"] == "l"
    assert error["error"].endswith(reason)


def test_a_stopped_runner_can_run_again(load: Load, ran: list[str]):
    runner = load(workflow("wf", a=ok()))
    runner.request_stop()

    assert runner.run("wf")
    assert ran == ["a"]


# Where a run starts


def test_a_run_starts_in_the_workflow_s_initial_states_without_variables(load: Load):
    first = {**workflow("first", a=ok()), "initialStateIds": ["s2"]}
    # x is what the first workflow set
    second = workflow("second", a=fails_when("x == 1"), b=ok())
    runner = load(first, second)

    assert runner.run("first")
    assert navigation_api.get_active_states() == ["Other"]
    assert not runner.run("second")
    assert navigation_api.get_active_states() == ["Start"]
    assert runner.state_executor is not None
    assert not runner.state_executor.action_executor.variable_context.exists("x")


def test_the_monitor_is_that_of_the_run(load: Load, monkeypatch: pytest.MonkeyPatch):
    runner = load(workflow("wf", a=ok()))
    info = SimpleNamespace(width=8, height=6, x=-8, y=0)
    monkeypatch.setattr(runner.monitor_manager, "get_monitor_info", lambda _i: info)
    before = runner.state_executor

    assert runner.run("wf", monitor_index=1)

    assert runner.state_executor is not None
    assert runner.state_executor is not before
    assert runner.state_executor.action_executor.context.monitor_index == 1


# Loading


@pytest.mark.parametrize(
    "workflows, cycle",
    [
        ([workflow("wf", l=loop("l"))], "l -> l"),
        ([workflow("wf", l=loop("if"), if_=if_(TRUE, "l", ""))], "l -> if -> l"),
        (
            [
                workflow(
                    "wf",
                    a=ok(),
                    l=loop("a m"),
                    m=try_("a", catchActions=["n"]),
                    n=loop("l"),
                )
            ],
            "l -> m -> n -> l",
        ),
        ([workflow("wf", l=loop("m")), workflow("other", m=loop("l"))], "l -> m -> l"),
    ],
    ids=["itself", "two", "three", "two workflows"],
)
def test_control_flow_actions_that_run_each_other_are_refused(
    load: Load, capsys: pytest.CaptureFixture[str], workflows: list[Spec], cycle: str
):
    load(*workflows, loads=False)
    assert cycle in capsys.readouterr().out


def test_an_inline_workflow_is_refused_too(
    load: Load, capsys: pytest.CaptureFixture[str]
):
    transitions = [inline(workflow("inline", m=loop("l")))]
    load(workflow("wf", l=loop("m")), transitions=transitions, loads=False)
    assert "l -> m -> l" in capsys.readouterr().out


def test_a_shared_child_is_no_cycle(load: Load, ran: list[str]):
    runner = load(workflow("wf", l=loop("a b", 1), a=try_("c"), b=try_("c"), c=ok()))
    assert runner.run("wf")
    assert ran == ["l", "a", "c", "b", "c"]


# Actions of several workflows with one ID


@pytest.fixture
def values(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """What the actions that run set a variable to."""
    seen: list[Any] = []
    delegate = DelegatingActionExecutor._delegate_to_executor

    async def record(self: Any, action: Any, typed_config: Any) -> Any:
        if action.type == "SET_VARIABLE":
            seen.append(action.config["value"])
        return await delegate(self, action, typed_config)

    monkeypatch.setattr(DelegatingActionExecutor, "_delegate_to_executor", record)
    return seen


def sets(value: str) -> Spec:
    return {"type": "SET_VARIABLE", "config": {"variableName": "x", "value": value}}


def inline(*specs: Spec) -> Spec:
    return {
        "id": "t1",
        "type": "OutgoingTransition",
        "fromState": "s1",
        "toState": "s2",
        "workflows": [],
        "inlineWorkflows": list(specs),
    }


def test_a_child_is_that_of_the_running_workflow(load: Load, values: list[Any]):
    runner = load(
        workflow(
            "wf",
            {("l", "main"): "call"},
            l=loop("c", 1),
            c=sets("wf"),
            call=call("other"),
        ),
        workflow("other", l=loop("c", 1), c=sets("other")),
        transitions=[inline(workflow("inline", l=loop("c", 1), c=sets("inline")))],
    )
    assert summary_of(runner)["success"]
    assert values == ["wf", "other"]

    values.clear()
    assert summary_of(runner, "other")["success"]
    assert summary_of(runner, "inline")["success"]
    assert values == ["other", "inline"]


def test_after_a_call_a_child_is_that_of_the_caller_again(
    load: Load, values: list[Any]
):
    runner = load(
        workflow("wf", l=loop("call c", 2), call=call("other"), c=sets("wf")),
        workflow("other", c=sets("other")),
    )
    assert summary_of(runner)["success"]
    assert values == ["other", "wf"] * 2


def test_a_child_may_be_in_the_only_other_workflow_that_has_it(
    load: Load, values: list[Any]
):
    runner = load(
        workflow("wf", l=loop("c d", 1)),
        workflow("other", c=sets("other")),
        transitions=[inline(workflow("inline", d=sets("inline")))],
    )
    assert summary_of(runner)["success"]
    assert values == ["other", "inline"]


def test_a_child_that_several_other_workflows_have_is_refused(
    load: Load, values: list[Any]
):
    runner = load(
        workflow("wf", l=loop("c", 1)),
        workflow("second", c=sets("second")),
        workflow("third", c=sets("third")),
    )

    [error] = summary_of(runner)["errors"]

    assert "'second' (second), 'third' (third)" in error["error"]
    assert "action 'c'" in error["error"]
    assert values == []


def test_an_id_in_two_workflows_makes_no_cycle(load: Load, values: list[Any]):
    runner = load(
        workflow("wf", l=loop("m", 1), m=sets("wf")),
        workflow("other", m=loop("l", 1), l=sets("other")),
    )
    assert summary_of(runner)["success"]
    assert summary_of(runner, "other")["success"]
    assert values == ["wf", "other"]


def test_a_cycle_that_a_later_workflow_hides_is_refused(
    load: Load, capsys: pytest.CaptureFixture[str]
):
    load(
        workflow("wf", l=loop("m")),
        workflow("other", m=loop("l"), l=sets("other")),
        loads=False,
    )
    assert "l -> m -> l" in capsys.readouterr().out


@pytest.mark.parametrize("inline_ids", ["b c", "c b", "c"])
def test_the_order_of_the_workflows_decides_nothing(
    load: Load, values: list[Any], inline_ids: str
):
    """With b alone l would run itself, but which m it means is open with c."""
    others = {
        "b": workflow("b", m=loop("l", 1), l=sets("b")),
        "c": workflow("c", m=sets("c")),
    }
    inlined = [others.pop(workflow_id) for workflow_id in inline_ids.split()]

    runner = load(
        workflow("wf", l=loop("m", 1)), *others.values(), transitions=[inline(*inlined)]
    )

    [error] = summary_of(runner)["errors"]
    assert "several others have one" in error["error"]
    assert summary_of(runner, "b")["success"]
    assert values == ["b"]


def test_a_cycle_beside_an_inline_workflow_is_refused(
    load: Load, capsys: pytest.CaptureFixture[str]
):
    load(
        workflow("wf", l=loop("m")),
        workflow("other", m=loop("l")),
        transitions=[inline(workflow("inline", x=sets("inline")))],
        loads=False,
    )
    assert "l -> m -> l" in capsys.readouterr().out


def parse(*workflows: Spec, inlined: Sequence[Spec] = ()) -> QontinuiConfig:
    """Only parse a configuration, as a program does that loads navigation itself."""
    return ConfigParser().parse_config(
        {
            "version": "2.0.0",
            "metadata": {"name": "runs"},
            "workflows": list(workflows),
            "transitions": [inline(*inlined)],
        }
    )


@pytest.mark.parametrize(
    "inlined",
    [
        [],
        [workflow("inline", x=sets("inline"))],
        # Has an l too, but wf runs its own
        [workflow("inline", l=sets("inline"))],
    ],
    ids=["none", "unrelated", "only what the workflow has itself"],
)
def test_parsing_refuses_a_cycle_that_no_inline_workflow_undoes(inlined: list[Spec]):
    workflows = [workflow("wf", l=loop("m")), workflow("other", m=loop("l"))]
    with pytest.raises(ValueError, match="l -> m -> l"):
        parse(*workflows, inlined=inlined)


def test_parsing_accepts_a_cycle_that_an_inline_workflow_undoes():
    workflows = [workflow("wf", l=loop("m")), workflow("b", m=loop("l"), l=sets("b"))]
    with pytest.raises(ValueError, match="l -> m -> l"):
        parse(*workflows)
    config = parse(*workflows, inlined=[workflow("c", m=sets("c"))])
    assert QontinuiConfig.model_validate(config).workflows == config.workflows


def test_a_workflow_that_another_of_the_same_id_replaces_lends_no_action():
    config = parse(
        workflow("wf", c=sets("replaced")),
        workflow("wf", l=loop("c")),
        workflow("other", c=sets("other")),
    )
    running = config.workflow_map["wf"]
    assert config.action_index.find("c", running) is config.workflows[2].actions[0]


@pytest.mark.parametrize(
    "copied",
    [
        lambda config: config.model_copy(deep=True),
        copy.deepcopy,
        lambda config: pickle.loads(pickle.dumps(config)),
    ],
    ids=["model_copy", "deepcopy", "pickle"],
)
def test_a_copied_configuration_finds_the_actions_of_its_workflows(
    copied: Callable[[QontinuiConfig], QontinuiConfig],
):
    config = copied(
        parse(workflow("wf", c=sets("wf")), workflow("other", c=sets("other")))
    )
    for running in config.workflows:
        assert config.workflow_map[running.id] is running
        assert config.action_index.find("c", running) is running.actions[0]


@pytest.mark.asyncio
async def test_without_a_running_workflow_an_ambiguous_child_is_refused():
    """As in a program that runs single actions."""
    config = parse(
        workflow("wf", l=loop("c", 1), c=sets("wf")), workflow("other", c=sets("other"))
    )
    wf = config.workflow_map["wf"]
    executor = DelegatingActionExecutor(config)

    outcome = await executor.run_action(wf.actions[0])

    assert not outcome.success
    assert "no workflow is running, and several have an action 'c'" in str(
        outcome.error
    )
    assert "'wf' (wf), 'other' (other)" in str(outcome.error)
    with executor.context.inside_workflow(wf):
        assert (await executor.run_action(wf.actions[0])).success


def _index_of(number: int) -> ActionIndex:
    """Workflows that all have an l, which runs m; every other one has an m."""
    actions = [
        SimpleNamespace(id="l", type="LOOP", config={"actions": ["m"]}),
        SimpleNamespace(id="m", type="WAIT", config={}),
    ]
    workflows = [
        SimpleNamespace(id=f"w{i}", name="", actions=actions[: 1 + i % 2])
        for i in range(number)
    ]
    return ActionIndex(workflows)


def test_finding_an_action_costs_the_same_however_many_workflows_have_it():
    costs = []
    for number in (10, 1000):
        index = _index_of(number)
        running = index._workflows[-1]  # A search would come to it last
        with count_lines() as lines:
            assert index.find("l", running) is running.actions[0]
        costs.append(lines.number)
    assert costs[0] == costs[1]


def test_looking_for_cycles_costs_the_same_for_every_workflow():
    costs = []
    for number in (100, 200, 300):
        index = _index_of(number)
        with count_lines() as lines:
            index.refuse_child_cycles()
        costs.append(lines.number)
    assert costs[2] - costs[1] == costs[1] - costs[0]
