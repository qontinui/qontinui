"""One run at a time on a runner, and simulation as long as anybody asked for it."""

import builtins
import gc
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from qontinui import navigation_api
from qontinui.action_executors import DelegatingActionExecutor, function_registry
from qontinui.action_executors.function_registry import register_function
from qontinui.config.framework_settings import get_settings
from qontinui.config.mock_switches import (
    is_mock_mode_requested,
    use_headless_mode,
    use_mock_mode,
)
from qontinui.json_executor import JSONRunner

from ..cli.test_cli_execution import FakeInput, click, mouse, write_config
from .test_action_environment import GO, opening, steps

__all__ = ["mouse"]

Spec = dict[str, Any]
Load = Callable[..., JSONRunner]
MOCK: Spec = {"settings": {"execution": {"executionMode": "mock"}}}
SOON = 20  # Seconds, for what happens at once unless something hangs


@pytest.fixture(autouse=True)
def _own_functions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(function_registry, "_function_registry", {})


@pytest.fixture
def load(tmp_path: Path) -> Iterator[Load]:
    """Loads a configuration; the caller has the only reference to its runner."""
    paths = iter(range(100))

    def load(*workflows: Spec, **config: Any) -> JSONRunner:
        path = write_config(tmp_path / f"{next(paths)}.json", list(workflows), **config)
        runner = JSONRunner(path)
        assert runner.load_configuration()
        return runner

    yield load


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool]]:
    """Each action that runs, with whether it is simulated."""
    actions: list[tuple[str, bool]] = []
    delegate = DelegatingActionExecutor._delegate_to_executor

    async def record(self: Any, action: Any, typed_config: Any) -> Any:
        actions.append((action.id, is_mock_mode_requested()))
        return await delegate(self, action, typed_config)

    monkeypatch.setattr(DelegatingActionExecutor, "_delegate_to_executor", record)
    return actions


def function(action_id: str, body: Callable[[], object]) -> Spec:
    """An action that calls a function of the test."""

    @register_function(action_id)
    def call(context: Any) -> None:
        body()

    config = {"functionId": action_id, "functionName": action_id}
    return {"id": action_id, "type": "CUSTOM_FUNCTION", "config": config}


class Slow:
    """An action that takes until it is told to end."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.end = threading.Event()
        self.action = function("slow", self._wait)

    def _wait(self) -> None:
        self.started.set()
        self.end.wait(SOON)

    def end_soon(self) -> None:
        threading.Timer(0.3, self.end.set).start()


class InBackground:
    """Calls a function on a thread of its own."""

    def __init__(self, function: Callable[[], Any]) -> None:
        self._result: Any = None

        def call() -> None:
            self._result = function()

        self._thread = threading.Thread(target=call, daemon=True)
        self._thread.start()

    @property
    def is_done(self) -> bool:
        return not self._thread.is_alive()

    def result(self) -> Any:
        self._thread.join(SOON)
        assert self.is_done, "it hangs"
        return self._result


# Simulation


@pytest.mark.parametrize("first, second", [(0, 1), (1, 0)])
def test_simulation_lasts_until_the_last_runner_is_done(
    load: Load, first: int, second: int
):
    runners = [load(steps(click("a", 1)), **MOCK) for _ in range(2)]

    runners[first].cleanup()
    assert is_mock_mode_requested()
    runners[first].cleanup()
    assert is_mock_mode_requested()
    runners[second].cleanup()
    assert not is_mock_mode_requested()


def test_a_replaced_runner_takes_no_simulation_with_it(load: Load, mouse: FakeInput):
    runner = load(steps(click("a", 1)), **MOCK)
    runner = load(steps(click("a", 1)), **MOCK)
    gc.collect()

    assert is_mock_mode_requested()
    assert runner.run("wf")
    assert mouse.clicks == []


@pytest.mark.parametrize("first, second", [(0, 1), (1, 0)])
def test_no_window_opens_until_the_last_headless_runner_is_done(
    load: Load, first: int, second: int
):
    core = get_settings().core
    headless = {"settings": {"execution": {"headless": True}}}
    runners = [load(steps(click("a", 1)), **headless) for _ in range(2)]
    assert core.headless

    runners[first].cleanup()
    assert core.headless
    runners[second].cleanup()
    assert not core.headless


def test_headless_mode_and_simulation_do_not_undo_each_other(load: Load):
    core = get_settings().core
    runner = load(steps(click("a", 1)), **MOCK)
    leave = use_headless_mode()

    runner.cleanup()
    assert core.headless
    assert not is_mock_mode_requested()

    leave()
    leave()
    assert not core.headless


def test_cleanup_waits_for_the_run_before_it_ends_simulation(
    load: Load, ran: list[tuple[str, bool]], mouse: FakeInput
):
    slow = Slow()
    runner = load(steps(slow.action, click("next", 1)), **MOCK)
    run = InBackground(lambda: runner.run("wf"))
    assert slow.started.wait(SOON)

    cleanup = InBackground(runner.cleanup)
    slow.end.wait(0.3)
    assert not cleanup.is_done
    assert is_mock_mode_requested()

    slow.end.set()
    cleanup.result()
    assert run.result() is False
    assert ran == [("slow", True)]
    assert not is_mock_mode_requested()
    assert mouse.clicks == []


@pytest.mark.parametrize("in_transition", [False, True])
def test_a_run_can_clean_up_its_own_runner(
    load: Load, ran: list[tuple[str, bool]], in_transition: bool
):
    runner: JSONRunner
    cleanup = function("cleanup", lambda: runner.cleanup())
    if in_transition:
        opener = opening(cleanup, click("next", 1))
        runner = load(steps(GO, click("last", 1)), **opener, **MOCK)
    else:
        runner = load(steps(cleanup, click("next", 1)), **MOCK)

    assert InBackground(lambda: runner.run("wf")).result() is False

    assert ran[-1] == ("cleanup", True)
    assert runner.config is None
    assert not is_mock_mode_requested()
    assert navigation_api.get_active_states() == []


def test_a_run_cannot_load_a_configuration_into_its_own_runner(
    load: Load, mouse: FakeInput
):
    runner: JSONRunner
    loaded = []
    reload = function("reload", lambda: loaded.append(runner.load_configuration()))
    runner = load(steps(reload, click("next", 1)))

    assert InBackground(lambda: runner.run("wf")).result() is True

    assert loaded == [False]
    assert mouse.clicks == [(1, 1)]


def test_a_real_run_is_refused_while_another_configuration_is_simulated(
    load: Load, mouse: FakeInput, capsys: pytest.CaptureFixture[str]
):
    simulated = load(steps(click("a", 1)), **MOCK)
    real = load(steps(click("a", 2)))

    assert not real.run("wf")
    assert "another loaded configuration" in capsys.readouterr().out

    simulated.cleanup()
    assert real.run("wf")
    assert mouse.clicks == [(2, 2)]


def test_any_run_is_simulated_when_the_whole_process_is(load: Load, mouse: FakeInput):
    leave = use_mock_mode()
    simulated = load(steps(click("a", 1)), **MOCK)
    real = load(steps(click("a", 2)))

    assert real.run("wf")
    leave()
    assert simulated.run("wf")

    simulated.cleanup()
    assert mouse.clicks == []


def test_simulation_cannot_begin_during_a_real_run(load: Load, mouse: FakeInput):
    slow = Slow()
    real = load(steps(slow.action, click("next", 1)))
    run = InBackground(lambda: real.run("wf"))
    assert slow.started.wait(SOON)

    with pytest.raises(AssertionError):
        load(steps(click("a", 2)), **MOCK)

    assert not is_mock_mode_requested()
    slow.end.set()
    assert run.result() is True
    assert mouse.clicks == [(1, 1)]
    load(steps(click("a", 2)), **MOCK).cleanup()


# One run at a time


def test_a_run_waits_for_the_stopped_one(load: Load, ran: list[tuple[str, bool]]):
    slow = Slow()
    runner = load(
        steps(slow.action, click("next", 1)),
        steps(click("other", 2), workflow_id="second"),
    )
    old = InBackground(lambda: runner.run("wf"))
    assert slow.started.wait(SOON)
    assert runner.request_stop()
    slow.end_soon()

    assert runner.run("second")

    assert old.result() is False
    assert [action_id for action_id, _ in ran] == ["slow", "other"]


def test_a_second_run_is_refused(
    load: Load, mouse: FakeInput, capsys: pytest.CaptureFixture[str]
):
    slow = Slow()
    runner = load(
        steps(slow.action, click("next", 1)),
        steps(click("other", 2), workflow_id="second"),
    )
    first = InBackground(lambda: runner.run("wf"))
    assert slow.started.wait(SOON)

    assert not runner.run("second")
    assert "another workflow is running" in capsys.readouterr().out

    slow.end.set()
    assert first.result() is True
    assert mouse.clicks == [(1, 1)]


def test_a_stop_just_after_the_start_counts(
    load: Load, mouse: FakeInput, monkeypatch: pytest.MonkeyPatch
):
    runner = load(steps(click("a", 1)))
    say = builtins.print

    def stop_at_once(*args: Any, **kwargs: Any) -> None:
        if "Running workflow" in str(args):
            runner.request_stop()
        say(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", stop_at_once)

    assert not runner.run("wf")
    assert mouse.clicks == []


def test_a_stop_tells_whether_there_was_a_run(load: Load):
    runner = load(steps(click("a", 1)))

    assert runner.request_stop() is False
    assert runner.run("wf")
    assert runner.request_stop() is False


def test_a_workflow_of_another_configuration_is_refused(load: Load, mouse: FakeInput):
    runner = load(steps(click("a", 1)))
    other = load(steps(click("a", 2)))
    assert other.config is not None

    with pytest.raises(ValueError, match="not of the loaded configuration"):
        runner.execute_workflow(other.config.workflow_map["wf"])
    assert mouse.clicks == []


def test_cleanup_ends_the_run_of_a_schedule(load: Load, mouse: FakeInput):
    slow = Slow()
    schedules = [
        {
            "id": f"sch-{workflow_id}",
            "name": workflow_id,
            "workflowId": workflow_id,
            "triggerType": "MANUAL",
            "enabled": True,
        }
        for workflow_id in ("wf", "second")
    ]
    runner = load(
        steps(slow.action, click("next", 1)),
        steps(click("other", 2), workflow_id="second"),
        schedules=schedules,
    )
    assert runner.scheduler_executor is not None
    assert runner.scheduler_executor.execute_schedule("sch-wf")
    assert slow.started.wait(SOON)
    # Waits for its turn
    assert runner.scheduler_executor.execute_schedule("sch-second")
    slow.end_soon()

    InBackground(runner.cleanup).result()

    assert mouse.clicks == []
