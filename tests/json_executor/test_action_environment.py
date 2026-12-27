"""What the actions of a configuration find when JSONRunner runs them."""

import json
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from qontinui import navigation_api, registry
from qontinui.action_executors import function_registry
from qontinui.action_executors.code_executor import CodeExecutor
from qontinui.action_executors.function_registry import (
    FunctionContext,
    register_function,
    register_function_code,
)
from qontinui.config.mock_switches import is_mock_mode_requested
from qontinui.json_executor import JSONRunner
from qontinui.wrappers.time_wrapper import TimeWrapper

from ..cli.test_cli_execution import (
    BUTTON_CENTRE,
    FakeInput,
    click,
    click_image,
    invoke,
    mouse,
    to,
    workflow,
    write_config,
)

__all__ = ["mouse"]

Spec = dict[str, Any]


@pytest.fixture(autouse=True)
def _own_functions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(function_registry, "_function_registry", {})


Load = Callable[..., JSONRunner]


@pytest.fixture
def load(tmp_path: Path) -> Iterator[Load]:
    runners = []

    def load(*workflows: Spec, **config: Any) -> JSONRunner:
        path = tmp_path / f"config-{len(runners)}.json"
        runner = JSONRunner(write_config(path, list(workflows), **config))
        runners.append(runner)
        assert runner.load_configuration()
        return runner

    yield load
    for runner in runners:
        runner.cleanup()


def errors_of(runner: JSONRunner, workflow_id: str = "wf") -> list[str]:
    assert runner.config is not None
    summary = runner.execute_workflow(runner.config.workflow_map[workflow_id])
    assert summary["success"] is not bool(summary["errors"])
    return [error["error"] for error in summary["errors"]]


def code(action_id: str, source: str, **config: Any) -> Spec:
    return {
        "id": action_id,
        "type": "CODE_BLOCK",
        "config": {"code": source, **config},
    }


def steps(*actions: Spec, workflow_id: str = "wf", **workflow_config: Any) -> Spec:
    """A workflow that runs the actions one after the other."""
    ids = [action["id"] for action in actions]
    routes = {a: {"main": to(b)} for a, b in zip(ids, ids[1:], strict=False)}
    return {**workflow(*actions, workflow_id=workflow_id, **routes), **workflow_config}


def call(workflow_id: str, **config: Any) -> Spec:
    return {
        "id": "call",
        "type": "RUN_WORKFLOW",
        "config": {"workflowId": workflow_id, **config},
    }


# Regions and locations

PLACES = {
    "regions": [
        {
            "id": "drawn",
            "name": "Drawn",
            "bounds": {"x": 100, "y": 200, "width": 40, "height": 20},
        },
        {"id": "flat", "name": "", "x": 10, "y": 20, "width": 4, "height": 6},
        {
            "id": "monitor",
            "name": "",
            "bounds": {"x": 10, "y": 20, "width": 4, "height": 6},
            "monitors": [0],
        },
        {"id": "empty", "name": ""},
    ],
    "locations": [
        {"id": "point", "name": "Point", "x": 30, "y": 40},
        {"id": "on-monitor", "name": "", "x": 31, "y": 41, "monitors": [0]},
    ],
}
STATES = [{"id": "s1", "name": "Start", "isInitial": True, **PLACES}]


def click_place(kind: str, place_id: str) -> Spec:
    target = {"type": f"state{kind}", f"{kind.lower()}Id": place_id}
    return {"id": "a", "type": "CLICK", "config": {"target": target}}


@pytest.mark.parametrize(
    "kind, place_id, at",
    [
        ("Region", "drawn", (120, 210)),
        ("Region", "flat", (12, 23)),
        ("Region", "monitor", (12, 23)),
        ("Location", "point", (30, 40)),
        ("Location", "on-monitor", (31, 41)),
    ],
)
def test_a_click_on_a_place_of_a_state(
    load: Load, mouse: FakeInput, kind: str, place_id: str, at: tuple[int, int]
):
    runner = load(workflow(click_place(kind, place_id)), states=STATES)

    assert errors_of(runner) == []
    assert mouse.clicks == [at]


def test_a_region_without_an_area_is_not_clicked(load: Load, mouse: FakeInput):
    [error] = errors_of(load(workflow(click_place("Region", "empty")), states=STATES))

    assert "no area" in error
    assert mouse.clicks == []


def test_the_monitors_of_a_place_are_registered(load: Load):
    load(workflow(click("a", 1)), states=STATES)

    for place in (registry.get_region("monitor"), registry.get_location("on-monitor")):
        assert place is not None
        assert place["monitors"] == [0]


def test_cleanup_takes_out_only_the_places_that_are_its_own(load: Load):
    # A host program may register the same ones, before or after
    registry.register_region("drawn", 1, 1, 1, 1)
    registry.register_location("point", 1, 1)
    runner = load(workflow(click("a", 1)), states=STATES)
    registry.register_region("flat", 2, 2, 2, 2)
    registry.register_location("on-monitor", 2, 2)

    runner.cleanup()

    assert registry.get_region("drawn") is None
    assert registry.get_location("point") is None
    assert (registry.get_region("flat") or {})["x"] == 2
    assert (registry.get_location("on-monitor") or {})["x"] == 2


# Variables

DECLARED = {
    "variables": {
        "local": {"a": "local", "items": [1]},
        "process": {"a": "process", "b": "process"},
        "global": {"a": "global", "b": "global", "c": "global"},
    }
}


def test_a_workflow_starts_with_its_variables_in_their_scopes(load: Load):
    read = """
assert variables == {"a": "local", "items": [1], "b": "process", "c": "global"}
assert execution_vars == {"a": "local", "items": [1]}
assert workflow_vars == {"a": "process", "b": "process"} == workflow_state
assert global_vars == {"a": "global", "b": "global", "c": "global"}
"""
    # The change must not reach the next run
    runner = load(
        steps(code("x", read), code("y", "variables['items'].append(2)"), **DECLARED)
    )

    assert errors_of(runner) == []
    assert errors_of(runner) == []


def test_the_command_line_gives_a_workflow_its_variables(tmp_path: Path):
    read = "assert variables['b'] == 'process'"

    result = invoke(tmp_path, "run", workflows=[steps(code("x", read), **DECLARED)])

    assert result.exit_code == 0, result.output


def test_hooks_and_the_result_see_the_current_variables(load: Load):
    from qontinui.execution.hooks import ExecutionHook

    seen = []

    class Hook(ExecutionHook):
        def before_action(self, action: Any, context: Any) -> None:
            seen.append(context.get("n"))

        def after_action(self, action: Any, context: Any, result: Any) -> None:
            seen.append(context.get("n"))

        def on_error(self, action: Any, context: Any, error: Any) -> None: ...

    runner = load(
        steps(
            code("x", "execution_vars['n'] = 1"),
            code("y", "execution_vars['n'] = 2"),
        )
    )
    assert runner.config is not None

    runner.execute_workflow(runner.config.workflow_map["wf"], hook=Hook())

    assert seen == [None, 1, 1, 2]


def test_a_called_workflow_has_local_variables_of_its_own(load: Load):
    called = steps(
        code(
            "x",
            """
assert execution_vars == {"a": "called", "mine": 1}
execution_vars["a"] = execution_vars["left"] = "changed"
workflow_vars["shared"] = "set by the called one"
""",
        ),
        workflow_id="called",
        variables={"local": {"a": "called", "mine": 1}},
    )
    after = """
assert execution_vars == {"a": "caller"}
assert workflow_vars == {"shared": "set by the called one"}
"""
    caller = steps(
        call("called"), code("y", after), variables={"local": {"a": "caller"}}
    )

    assert errors_of(load(caller, called)) == []


def test_a_called_workflow_only_initializes_shared_variables(load: Load):
    count = steps(
        code("x", "workflow_vars['n'] += 1; global_vars['g'] += 1"),
        workflow_id="called",
        variables={"process": {"n": 0}, "global": {"g": 0}},
    )
    twice = {"enabled": True, "maxRepeats": 1}
    after = "assert (workflow_vars, global_vars) == ({'n': 12}, {'g': 2})"
    caller = steps(
        call("called", workflowRepetition=twice),
        code("y", after),
        variables={"process": {"n": 10}},
    )

    assert errors_of(load(caller, count)) == []


def test_the_caller_passes_variables_and_is_told_the_result(load: Load):
    called = steps(
        code("x", "assert execution_vars == {'who': 'Ada', 'n': 3, 'other': 1}"),
        workflow_id="called",
        variables={"local": {"who": "nobody", "other": 1}},
    )
    caller = steps(
        call(
            "called",
            variables={"who": "${name}", "n": 3},
            outputVariable="worked",
        ),
        code("y", "assert variables == {'name': 'Ada', 'worked': True}"),
        variables={"local": {"name": "Ada"}},
    )

    assert errors_of(load(caller, called)) == []


def test_a_failed_call_sets_its_output_variable_too(load: Load):
    failing = steps(code("x", "1 / 0"), workflow_id="called")
    going_on = {**call("called", outputVariable="worked"), "continueOnError": True}
    caller = steps(going_on, code("y", "assert variables == {'worked': False}"))

    [error] = errors_of(load(caller, failing))

    assert "division by zero" in error


def test_passing_a_variable_that_does_not_exist_fails(load: Load, mouse: FakeInput):
    caller = steps(call("called", variables={"who": "${nobody}"}))
    called = steps(click("c", 1), workflow_id="called")

    [error] = errors_of(load(caller, called))

    assert "there is no variable 'nobody'" in error
    assert mouse.clicks == []


# Code


def test_code_changes_the_variables_of_each_scope(load: Load):
    change = """
execution_vars["a"] = 1
workflow_vars["b"] = 2
workflow_state["c"] = 3
del global_vars["old"]
result = {"a": 4, "d": 5}
"""
    check = """
assert execution_vars == {"a": 4, "d": 5}
assert workflow_vars == {"b": 2, "c": 3}
assert global_vars == {}
"""
    runner = load(
        steps(
            code("x", change, outputVariable=["a", "d"]),
            code("y", check),
            variables={"global": {"old": 0}},
        )
    )

    assert errors_of(runner) == []


@pytest.mark.parametrize(
    "source, config, reason",
    [
        ("variables['a'] = 1", {}, "only for reading"),
        ("workflow_vars = 3", {}, "replaced 'workflow_vars'"),
        ("result = 3", {"outputVariable": ["a", "b"]}, "has no a, b"),
        ("result = {'a': 1}", {"outputVariable": ["a", "b"]}, "has no b"),
        ("workflow_vars = {}; workflow_state = {}", {}, "replaced both"),
        ("variables = 3; global_vars = 3", {}, "replaced 'global_vars'"),
        ("x = 1", {"inputs": {"workflow_vars": "3"}}, "cannot be called workflow_vars"),
        ("result = n", {"inputs": {"n": "${gone}"}}, "no variable 'gone'"),
        ("raise SystemExit(3)", {}, "SystemExit: 3"),
        ("while True: pass", {"timeout": 1}, "exceeded 1s timeout"),
    ],
)
def test_code_whose_work_is_lost_fails(
    load: Load, source: str, config: Spec, reason: str
):
    [error] = errors_of(load(steps(code("x", source, **config))))

    assert reason in error


def test_code_that_fails_changes_no_variable(load: Load):
    failing = {**code("x", "execution_vars['a'] = 1; 1 / 0"), "continueOnError": True}

    errors = errors_of(load(steps(failing, code("y", "assert variables == {}"))))

    assert len(errors) == 1
    assert "division by zero" in errors[0]


@pytest.mark.parametrize(
    "source, config",
    [
        ("execution_vars['L'].append(1)", {}),
        ("variables['L'][0]['k'] = 2", {}),
        ("workflow_state['P']['k'] = 2", {}),
        ("given.append(1)", {"inputs": {"given": "${L}"}}),
        ("given.append(1)", {"inputs": {"given": "${mixed}"}}),
        ("workflow_vars['new'] = 1; result = 3", {"outputVariable": ["a", "b"]}),
    ],
)
@pytest.mark.parametrize("keeps", [False, True])
def test_code_changes_the_inside_of_a_variable_only_if_it_succeeds(
    load: Load, source: str, config: Spec, keeps: bool
):
    if keeps:
        config = {**config, "outputVariable": None}
    else:
        source = source if "outputVariable" in config else f"{source}; 1 / 0"
    change = {**code("x", source, **config), "continueOnError": True}
    check = """
before = (L, P, len(mixed), "new" in variables) == ([{"k": 1}], {"k": 1}, 1, False)
assert before is not keeps, (L, P, mixed)
"""
    names = {name: f"${{{name}}}" for name in ("L", "P", "mixed")}
    runner = load(
        steps(
            function("w", lambda context: threading.Lock(), result="lock"),
            code("m", "execution_vars['mixed'] = [variables['lock']]"),
            change,
            code("y", f"keeps = {keeps}\n{check}", inputs=names),
            variables={"local": {"L": [{"k": 1}]}, "process": {"P": {"k": 1}}},
        )
    )

    assert len(errors_of(runner)) == (0 if keeps else 1)


@pytest.mark.parametrize("name", ["workflow_vars", "workflow_state"])
def test_code_can_replace_the_process_variables(load: Load, name: str):
    runner = load(
        steps(
            code("x", f"{name} = {{**{name}, 'k': 1}}"),
            code("y", "assert workflow_state == workflow_vars == {'old': 0, 'k': 1}"),
            variables={"process": {"old": 0}},
        )
    )

    assert errors_of(runner) == []


def function(action_id: str, body: Any, **config: Any) -> Spec:
    """A custom function, with the outputs that the keywords name."""
    register_function(action_id)(body)
    handling = config.pop("errorHandling", None)
    timeout = config.pop("timeout", None)
    return {
        "id": action_id,
        "type": "CUSTOM_FUNCTION",
        "config": {
            "functionId": action_id,
            "functionName": action_id,
            "outputs": config,
            "errorHandling": handling,
            "timeout": timeout,
        },
    }


def test_a_custom_function_cannot_change_variables_in_place(load: Load):
    def change(context: FunctionContext, given: list[int]) -> int:
        given.append(2)
        context.variables["L"].append(2)
        context.workflow_state["P"].append(2)
        return len(given)

    action = function("f", change, result="n")
    action["config"]["inputs"] = {"given": "${L}"}
    check = "assert (variables['L'], variables['P'], variables['n']) == ([1], [1], 3)"
    declared = {"local": {"L": [1]}, "process": {"P": [1]}}

    assert errors_of(load(steps(action, code("y", check), variables=declared))) == []


def endless(context: FunctionContext) -> None:
    while True:
        pass


def exits(context: FunctionContext) -> None:
    raise SystemExit(3)


@pytest.mark.parametrize(
    "body, reason", [(endless, "exceeded 1s timeout"), (exits, "SystemExit: 3")]
)
@pytest.mark.parametrize("on_error", [None, "fail", "skip", "fallback"])
def test_a_custom_function_that_does_not_return_is_a_failure_like_others(
    load: Load, mouse: FakeInput, body: Any, reason: str, on_error: str | None
):
    handling = on_error and {"onError": on_error, "fallbackValue": {"result": 7}}
    action = function("f", body, result="r", timeout=1, errorHandling=handling)
    expected = {"fallback": 7}.get(on_error or "")
    check = code("y", f"assert variables.get('r') == {expected}, variables")

    errors = errors_of(load(steps(action, check, click("z", 1))))

    if on_error in ("skip", "fallback"):
        assert errors == []
        assert mouse.clicks == [(1, 1)]
    else:
        assert reason in errors[0]
        assert mouse.clicks == []


def test_a_fallback_without_the_outputs_fails_for_both_reasons(load: Load):
    handling = {"onError": "fallback", "fallbackValue": {"a": 1}}
    action = code("x", "1 / 0", outputVariable=["a", "b"], errorHandling=handling)

    [error] = errors_of(load(steps(action)))

    assert "division by zero" in error
    assert "has no b" in error


@pytest.mark.parametrize(
    "handling, execution, default, attempts",
    [
        ({"retries": 2}, None, 0, 3),
        ({"retries": 0}, {"retryCount": 2}, 2, 1),
        ({}, {"retryCount": 2}, 0, 3),
        ({}, None, 2, 3),
        ({}, None, 0, 2),
    ],
)
@pytest.mark.parametrize("kind", ["CUSTOM_FUNCTION", "CODE_BLOCK"])
def test_code_is_tried_again(
    load: Load,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    handling: Spec,
    execution: Spec | None,
    default: int,
    attempts: int,
):
    monkeypatch.setattr(TimeWrapper, "wait", lambda *_: None)
    tried = []

    def fail(context: FunctionContext) -> None:
        tried.append(1)
        raise ValueError("not yet")

    on_error = {"onError": "retry", **handling}
    action = function("f", fail, errorHandling=on_error)
    if kind == "CODE_BLOCK":
        run = CodeExecutor._execute_with_timeout

        def count(self: Any, *args: Any, **kwargs: Any) -> Any:
            tried.append(1)
            return run(self, *args, **kwargs)

        monkeypatch.setattr(CodeExecutor, "_execute_with_timeout", count)
        action = code("f", "raise ValueError('not yet')", errorHandling=on_error)
    if execution:
        action["execution"] = execution
    settings = {"execution": {"defaultRetryCount": default}}

    [error] = errors_of(load(steps(action), settings=settings))

    assert len(tried) == attempts
    assert "not yet" in error


def test_code_that_succeeds_when_tried_again_is_no_failure(
    load: Load, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(TimeWrapper, "wait", lambda *_: None)
    answers = iter([ValueError("not yet"), 5])

    def answer(context: FunctionContext) -> int:
        value = next(answers)
        if isinstance(value, Exception):
            raise value
        return value

    action = function("f", answer, result="r", errorHandling={"onError": "retry"})

    assert errors_of(load(steps(action, code("y", "assert variables['r'] == 5")))) == []


def test_the_functions_of_code_see_each_other_and_its_imports(load: Load):
    source = """
import math

def twice(x):
    return 2 * x

def floor(x):
    return twice(math.floor(x))

result = floor(n)
"""
    runner = load(
        steps(
            code("x", source, inputs={"n": "${size}"}, outputVariable="r"),
            code("y", "assert variables['r'] == 4"),
            variables={"local": {"size": 2.5}},
        )
    )

    assert errors_of(runner) == []


def test_a_function_of_a_file_gets_its_inputs(
    load: Load, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "helper.py").write_text(
        "import json\n\ndef names(items):\n    return json.dumps(sorted(items))\n"
    )
    monkeypatch.chdir(tmp_path)
    from_file = code("x", "", outputVariable="r", inputs={"items": "${found}"})
    from_file["config"] |= {
        "codeSource": "file",
        "filePath": "helper.py",
        "functionName": "names",
    }
    runner = load(
        steps(
            code("w", "execution_vars['found'] = {'b', 'a'}"),
            from_file,
            code("y", "assert variables['r'] == '[\"a\", \"b\"]', variables"),
        )
    )

    assert errors_of(runner) == []


def test_code_reads_the_previous_result(load: Load, mouse: FakeInput):
    find = click_image("f", "button") | {"type": "FIND"}
    x, y = BUTTON_CENTRE
    read = f"""
[match] = action_result["matches"]
assert (match["x"], match["y"]) == ({x}, {y}), match
assert match["score"] > 0.9
"""
    runner = load(steps(find, code("x", read, includePreviousResult=True)))

    assert errors_of(runner) == []


# States

TWO_STATES: Spec = {
    "states": [
        {"id": "s1", "name": "Start", "isInitial": True},
        {"id": "s2", "name": "Menu"},
    ],
}


def opening(*actions: Spec) -> Spec:
    """A transition from Start to Menu that runs the actions."""
    return {
        **TWO_STATES,
        "transitions": [
            {
                "id": "t1",
                "type": "OutgoingTransition",
                "fromState": "s1",
                "toState": "s2",
                "activateStates": ["s2"],
                "workflows": [],
                "inlineWorkflows": [steps(*actions, workflow_id="opener")],
            }
        ],
    }


GO: Spec = {"id": "go", "type": "GO_TO_STATE", "config": {"stateIds": ["s2"]}}


def test_code_gets_the_names_of_the_active_states(load: Load):
    @register_function("states")
    def states(context: FunctionContext) -> Spec:
        return {"names": context.active_states, "variables": context.variables}

    custom = {
        "id": "f",
        "type": "CUSTOM_FUNCTION",
        "config": {
            "functionId": "states",
            "functionName": "states",
            "outputs": {"names": "names", "variables": "seen"},
        },
    }
    runner = load(
        steps(
            code("x", "assert active_states == {'Start'}, active_states"),
            GO,
            code("y", "assert active_states == {'Menu'}, active_states"),
            custom,
            code("z", "assert variables['names'] == {'Menu'}, variables"),
        ),
        **opening(click("c", 1)),
    )

    assert errors_of(runner) == []
    assert runner.get_summary()["active_states"] == ["Menu"]


def test_code_of_a_transition_runs_with_its_time_limit(load: Load):
    register_function_code("one", "import math\ndef main(context):\n    return math.pi")
    custom = {
        "id": "f",
        "type": "CUSTOM_FUNCTION",
        "config": {
            "functionId": "one",
            "functionName": "one",
            "outputs": {"result": "pi"},
        },
    }
    opener = opening(code("c", "global_vars['ran'] = True", timeout=5), custom)
    runner = load(steps(GO, code("x", "assert global_vars == {'ran': True}")), **opener)

    assert errors_of(runner) == []


def test_a_function_that_returns_no_such_output_fails(load: Load):
    register_function_code("one", "def main(context):\n    return {'a': 1}")
    config = {"functionId": "one", "functionName": "one", "outputs": {"b": "x"}}
    custom = {"id": "f", "type": "CUSTOM_FUNCTION", "config": config}

    [error] = errors_of(load(steps(custom)))

    assert "the result has no b" in error


# Cleaning up


def test_cleanup_forgets_the_states(load: Load):
    runner = load(workflow(click("a", 1)))
    assert navigation_api.get_active_states() == ["Start"]

    runner.cleanup()

    assert navigation_api.get_active_states() == []
    assert not navigation_api.open_state("Start")


def test_cleanup_keeps_a_configuration_that_was_loaded_since(
    load: Load, mouse: FakeInput
):
    first = load(workflow(click("a", 1)))
    second = load(steps(GO), **opening(click("c", 7)))

    first.cleanup()

    assert navigation_api.get_active_states() == ["Start"]
    assert errors_of(second) == []
    assert mouse.clicks == [(7, 7)]


def test_nothing_runs_after_cleanup(load: Load, mouse: FakeInput):
    runner = load(workflow(click("a", 1)))

    runner.cleanup()

    assert not runner.run("wf")
    assert mouse.clicks == []


# Execution mode

SIMULATED = {"settings": {"execution": {"executionMode": "mock"}}}


def test_a_configuration_can_ask_for_simulation(load: Load, mouse: FakeInput):
    simulated = load(workflow(click("a", 1)), **SIMULATED)
    assert errors_of(simulated) == []
    assert mouse.clicks == []

    simulated.cleanup()

    assert not is_mock_mode_requested()
    assert errors_of(load(workflow(click("a", 2)))) == []
    assert mouse.clicks == [(2, 2)]


def test_the_command_line_says_that_a_run_is_simulated(
    tmp_path: Path, mouse: FakeInput
):
    result = invoke(tmp_path, "run", workflows=[workflow(click("a", 1))], **SIMULATED)

    assert "Running in MOCK mode" in result.output
    assert mouse.clicks == []


def test_the_mode_that_only_the_desktop_runner_has_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    path = tmp_path / "config.json"
    write_config(path, [workflow(click("a", 1))])
    data = json.loads(path.read_text())
    data["settings"] = {"execution": {"executionMode": "screenshot"}}
    path.write_text(json.dumps(data))

    assert not JSONRunner(str(path)).load_configuration()
    assert "'screenshot'" in capsys.readouterr().out
