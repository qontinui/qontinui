"""One run at a time on a runner, and simulation as long as anybody asked for it."""

import builtins
import gc
import threading
import time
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
from qontinui.execution.run_gate import RunGate
from qontinui.json_executor import JSONRunner
from qontinui.mock import MockModeManager
from qontinui.wrappers.time_wrapper import TimeWrapper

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


@pytest.fixture
def impatient(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RunGate.__init__, "__defaults__", (0.4,))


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


def test_a_simulated_run_stays_simulated_until_it_ends(load: Load, mouse: FakeInput):
    leave = use_mock_mode()
    slow = Slow()
    runner = load(steps(slow.action, click("next", 1)))
    run = InBackground(lambda: runner.run("wf"))
    assert slow.started.wait(SOON)

    leave()
    assert is_mock_mode_requested()
    slow.end.set()

    assert run.result() is True
    assert mouse.clicks == []
    assert not is_mock_mode_requested()
    assert runner.run("wf")
    assert mouse.clicks == [(1, 1)]


def test_a_program_that_set_the_switches_itself_can_run_anything(
    load: Load, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(get_settings().core, "mock", True)
    simulated = load(steps(click("a", 1)), **MOCK)

    assert load(steps(click("a", 2))).run("wf")

    simulated.cleanup()
    assert is_mock_mode_requested()


def test_a_refused_simulation_leaves_the_old_configuration(
    load: Load, mouse: FakeInput, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    slow = Slow()
    other = load(steps(slow.action))
    runner = load(steps(click("a", 1)))
    run = InBackground(lambda: other.run("wf"))
    assert slow.started.wait(SOON)

    path = write_config(tmp_path / "mock.json", [steps(click("a", 2))], **MOCK)
    assert runner.load_configuration(path) is False
    assert "running on the real machine" in capsys.readouterr().out

    slow.end.set()
    assert run.result() is True
    assert runner.run("wf")
    assert mouse.clicks == [(1, 1)]


def test_an_invalid_configuration_leaves_no_simulation(load: Load, tmp_path: Path):
    runner = load(steps(click("a", 1)), **MOCK)
    path = write_config(
        tmp_path / "bad.json", [steps(click("a", 2))], states=[], **MOCK
    )

    assert runner.load_configuration(path) is False

    assert not is_mock_mode_requested()


def test_a_headless_program_stays_headless(load: Load, monkeypatch: pytest.MonkeyPatch):
    core = get_settings().core
    monkeypatch.setattr(core, "headless", True)
    leave = use_headless_mode()
    assert core.headless
    leave()
    assert core.headless
    # Also while only simulation has ended
    leave = use_headless_mode()
    use_mock_mode()()
    leave()
    assert core.headless


def test_a_change_while_the_switches_are_set_counts(monkeypatch: pytest.MonkeyPatch):
    """A runner that is garbage-collected meanwhile ends its use."""
    leave = use_mock_mode()
    core = get_settings().core
    set_mock_mode = MockModeManager.set_mock_mode
    depths: list[int] = []

    def set_and_leave(enabled: bool) -> None:
        depths.append(len(depths))
        set_mock_mode(enabled)
        leave()

    monkeypatch.setattr(MockModeManager, "set_mock_mode", set_and_leave)
    leave_headless = use_headless_mode()

    # Set once for each change, one after the other
    assert not is_mock_mode_requested()
    assert core.headless
    assert len(depths) == 2
    leave_headless()
    assert not core.headless


def test_a_runner_can_end_with_the_interpreter(
    load: Load, monkeypatch: pytest.MonkeyPatch
):
    runner = load(steps(click("a", 1)))

    def cleanup() -> None:
        raise ImportError("sys.meta_path is None, Python is likely shutting down")

    with monkeypatch.context() as patch:
        patch.setattr(runner, "cleanup", cleanup)
        runner.__del__()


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


def test_a_stop_also_reaches_a_run_that_waits(
    load: Load, mouse: FakeInput, capsys: pytest.CaptureFixture[str]
):
    slow = Slow()
    runner = load(
        steps(slow.action, click("next", 1)),
        steps(click("other", 2), workflow_id="second"),
    )
    old = InBackground(lambda: runner.run("wf"))
    assert slow.started.wait(SOON)
    assert runner.request_stop()
    waiting = InBackground(lambda: runner.run("second"))
    slow.end.wait(0.3)
    assert not waiting.is_done

    assert runner.request_stop()

    assert waiting.result() is False
    assert "stopped before it began" in capsys.readouterr().out
    slow.end.set()
    assert old.result() is False
    assert mouse.clicks == []


def test_nobody_waits_for_ever_for_an_action_that_does_not_end(
    load: Load, impatient: None, mouse: FakeInput, capsys: pytest.CaptureFixture[str]
):
    slow = Slow()
    runner = load(steps(slow.action, click("next", 1)), **MOCK)
    run = InBackground(lambda: runner.run("wf"))
    assert slow.started.wait(SOON)
    assert runner.request_stop()

    assert InBackground(lambda: runner.run("wf")).result() is False
    assert "its last action has not ended" in capsys.readouterr().out
    assert InBackground(runner.load_configuration).result() is False
    assert "its last action has not ended" in capsys.readouterr().out
    InBackground(runner.cleanup).result()

    # The run still needs them
    assert runner.config is not None
    assert is_mock_mode_requested()
    slow.end.set()
    assert run.result() is False
    assert runner.config is None
    assert not is_mock_mode_requested()
    assert mouse.clicks == []


# Schedules and other runs


def scheduled(*workflow_ids: str, **fields: Any) -> list[Spec]:
    return [
        {
            "id": f"sch-{workflow_id}",
            "name": workflow_id,
            "workflowId": workflow_id,
            "triggerType": "MANUAL",
            "enabled": True,
            **fields,
        }
        for workflow_id in workflow_ids
    ]


def execute(runner: JSONRunner, workflow_id: str) -> None:
    assert runner.scheduler_executor is not None
    assert runner.scheduler_executor.execute_schedule(f"sch-{workflow_id}")


def records(runner: JSONRunner) -> list[tuple[str, str | None]]:
    assert runner.scheduler_executor is not None
    history = runner.scheduler_executor.get_execution_history()
    return [(record.status, record.error_message) for record in history]


def eventually(condition: Callable[[], bool]) -> bool:
    end = time.monotonic() + SOON
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


def test_a_schedule_waits_for_a_run(load: Load, ran: list[tuple[str, bool]]):
    slow = Slow()
    runner = load(
        steps(slow.action, click("next", 1)),
        steps(click("other", 2), workflow_id="second"),
        # Its time does not begin before it does
        schedules=scheduled("second", timeoutSeconds=3),
    )
    run = InBackground(lambda: runner.run("wf"))
    assert slow.started.wait(SOON)

    execute(runner, "second")
    slow.end.wait(3.5)
    assert records(runner) == []
    slow.end.set()

    assert run.result() is True
    assert eventually(lambda: records(runner) == [("success", None)])
    assert [action_id for action_id, _ in ran] == ["slow", "next", "other"]
    runner.cleanup()


def test_a_run_is_refused_during_that_of_a_schedule(
    load: Load, mouse: FakeInput, capsys: pytest.CaptureFixture[str]
):
    slow = Slow()
    runner = load(
        steps(slow.action, click("next", 1)),
        steps(click("other", 2), workflow_id="second"),
        schedules=scheduled("wf"),
    )
    execute(runner, "wf")
    assert slow.started.wait(SOON)

    assert runner.run("second") is False
    assert "another workflow is running" in capsys.readouterr().out

    slow.end.set()
    assert eventually(lambda: records(runner) == [("success", None)])
    assert mouse.clicks == [(1, 1)]
    runner.cleanup()


@pytest.mark.parametrize("stop", ["request_stop", "stop_scheduler"])
def test_either_stop_ends_the_run_of_a_schedule(
    load: Load, mouse: FakeInput, stop: str
):
    slow = Slow()
    runner = load(steps(slow.action, click("next", 1)), schedules=scheduled("wf"))
    execute(runner, "wf")
    assert slow.started.wait(SOON)

    assert getattr(runner, stop)()
    slow.end.set()

    assert eventually(
        lambda: [status for status, _ in records(runner)] == ["cancelled"]
    )
    assert mouse.clicks == []
    runner.cleanup()


@pytest.mark.parametrize("waits_for", ["the delay", "its turn"])
def test_a_stop_cancels_the_retry_of_a_schedule(
    load: Load, ran: list[tuple[str, bool]], waits_for: str
):
    def fail() -> None:
        raise ValueError("no")

    slow = Slow()
    delay = 0.3 if waits_for == "its turn" else 1
    runner = load(
        steps(function("fails", fail)),
        steps(slow.action, workflow_id="second"),
        schedules=scheduled("wf", maxRetries=1, retryDelaySeconds=delay),
    )
    execute(runner, "wf")
    assert eventually(lambda: [status for status, _ in records(runner)] == ["failed"])
    other = None
    if waits_for == "its turn":
        other = InBackground(lambda: runner.run("second"))
        assert slow.started.wait(SOON)
        time.sleep(2 * delay)

    assert runner.request_stop()
    slow.end.set()
    time.sleep(1.2)

    assert [action_id for action_id, _ in ran].count("fails") == 1
    # The schedule itself goes on
    execute(runner, "wf")
    assert eventually(lambda: len(records(runner)) == 2)
    if other:
        other.result()
    runner.cleanup()


@pytest.mark.parametrize("retries", [0, 1])
def test_there_is_nothing_to_stop_after_a_schedule(load: Load, retries: int):
    def fail() -> None:
        raise ValueError("no")

    runner = load(
        steps(function("fails", fail)),
        schedules=scheduled("wf", maxRetries=retries, retryDelaySeconds=0),
    )
    execute(runner, "wf")

    assert eventually(lambda: len(records(runner)) == 1 + retries)
    assert eventually(lambda: not runner.request_stop())
    runner.cleanup()


def test_a_stop_cancels_the_retry_after_a_run_that_does_not_end(
    load: Load, impatient: None, ran: list[tuple[str, bool]]
):
    slow = Slow()
    runner = load(
        steps(slow.action),
        steps(click("other", 2), workflow_id="second"),
        schedules=scheduled("second", maxRetries=1, retryDelaySeconds=1.5),
    )
    run = InBackground(lambda: runner.run("wf"))
    assert slow.started.wait(SOON)
    runner.request_stop()
    execute(runner, "second")
    assert eventually(lambda: [status for status, _ in records(runner)] == ["failed"])

    runner.request_stop()
    slow.end.set()
    run.result()
    time.sleep(2)

    assert [action_id for action_id, _ in ran] == ["slow"]
    assert len(records(runner)) == 1
    runner.cleanup()


LONG = 1000 * SOON  # Milliseconds


@pytest.mark.parametrize(
    "action_type, config",
    [
        ("WAIT", {"waitFor": "time", "duration": LONG}),
        (
            "VANISH",
            {
                "target": {"type": "image", "imageIds": ["button"]},
                "maxWaitTime": LONG,
                "pollInterval": LONG,
            },
        ),
        (
            "RUN_WORKFLOW",
            {
                "workflowId": "second",
                "workflowRepetition": {
                    "enabled": True,
                    "maxRepeats": 2,
                    "delay": LONG,
                },
            },
        ),
    ],
)
def test_a_stop_ends_a_wait(
    load: Load,
    mouse: FakeInput,
    monkeypatch: pytest.MonkeyPatch,
    action_type: str,
    config: Spec,
):
    waits = threading.Event()
    real_wait = TimeWrapper.wait

    def wait_and_tell(self: TimeWrapper, seconds: float, *stop: Any) -> bool:
        if seconds == LONG / 1000:
            waits.set()
        return real_wait(self, seconds, *stop)

    monkeypatch.setattr(TimeWrapper, "wait", wait_and_tell)
    wait = {"id": "wait", "type": action_type, "config": config}
    runner = load(
        steps(wait),
        steps(function("other", lambda: None), workflow_id="second"),
    )
    assert runner.config is not None
    workflow = runner.config.workflow_map["wf"]
    run = InBackground(lambda: runner.execute_workflow(workflow))
    # VANISH looks once before it waits, and a stop does not end a look
    assert waits.wait(SOON)
    time.sleep(0.1)
    assert not run.is_done
    stopped = time.monotonic()

    assert runner.request_stop()
    summary = run.result()

    assert time.monotonic() - stopped < SOON / 4
    assert not summary["success"]
    assert "a stop was requested" in summary["errors"][0]["error"]


def test_a_schedule_fails_when_a_stopped_run_does_not_end(load: Load, impatient: None):
    slow = Slow()
    runner = load(
        steps(slow.action),
        steps(click("other", 2), workflow_id="second"),
        schedules=scheduled("second", maxRetries=1, retryDelaySeconds=0),
    )
    run = InBackground(lambda: runner.run("wf"))
    assert slow.started.wait(SOON)
    runner.request_stop()
    execute(runner, "second")

    assert eventually(
        lambda: [status for status, _ in records(runner)] == ["failed"] * 2
    )
    assert "its last action has not ended" in str(records(runner)[0][1])
    slow.end.set()
    run.result()
    assert runner.scheduler_executor is not None
    [schedule] = runner.scheduler_executor.get_execution_history("sch-second")[:1]
    assert schedule.iteration_count == 1
    runner.cleanup()


def test_cleanup_ends_the_run_of_a_schedule(load: Load, mouse: FakeInput):
    slow = Slow()
    runner = load(
        steps(slow.action, click("next", 1)),
        steps(click("other", 2), workflow_id="second"),
        schedules=scheduled("wf", "second"),
    )
    execute(runner, "wf")
    assert slow.started.wait(SOON)
    execute(runner, "second")  # Waits for its turn
    slow.end_soon()

    InBackground(runner.cleanup).result()

    assert mouse.clicks == []


@pytest.mark.parametrize("on_a_worker", [False, True])
def test_the_run_of_a_schedule_can_clean_up_its_own_runner(
    load: Load, mouse: FakeInput, caplog: pytest.LogCaptureFixture, on_a_worker: bool
):
    runner: JSONRunner
    cleanup = function("cleanup", lambda: runner.cleanup())
    if on_a_worker:
        cleanup["config"]["timeout"] = SOON
    runner = load(
        steps(cleanup, click("next", 1)),
        steps(click("other", 2), workflow_id="second"),
        schedules=scheduled("wf", "second"),
    )
    began = time.monotonic()
    execute(runner, "wf")
    execute(runner, "second")

    assert eventually(lambda: runner.config is None)
    assert eventually(
        lambda: not any(t.name.startswith("schedule-") for t in threading.enumerate())
    )
    assert time.monotonic() - began < SOON / 2
    assert (1, 1) not in mouse.clicks
    assert "join" not in caplog.text


def test_an_action_can_shut_down_the_schedules_that_run_it(
    load: Load, mouse: FakeInput
):
    runner: JSONRunner
    took: list[float] = []

    def shut_down() -> None:
        assert runner.scheduler_executor is not None
        began = time.monotonic()
        runner.scheduler_executor.shutdown()
        took.append(time.monotonic() - began)

    action = function("shut-down", shut_down)
    action["config"]["timeout"] = SOON  # Runs it on another thread
    runner = load(steps(action, click("next", 1)), schedules=scheduled("wf"))
    execute(runner, "wf")

    assert eventually(
        lambda: [status for status, _ in records(runner)] == ["cancelled"]
    )
    assert took and took[0] < SOON / 4
    assert mouse.clicks == []
    runner.cleanup()


def test_shutting_down_does_not_wait_for_an_action_that_does_not_end(
    load: Load, impatient: None, caplog: pytest.LogCaptureFixture
):
    slow = Slow()
    runner = load(steps(slow.action), schedules=scheduled("wf"))
    execute(runner, "wf")
    assert slow.started.wait(SOON)
    assert runner.scheduler_executor is not None

    InBackground(runner.scheduler_executor.shutdown).result()

    assert (
        "schedule-sch-wf was stopped, but its last action has not ended" in caplog.text
    )
    slow.end.set()
    runner.cleanup()
