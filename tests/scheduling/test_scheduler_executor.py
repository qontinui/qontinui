"""The schedules of a configuration run its workflows as the file says."""

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from qontinui import navigation_api, registry
from qontinui.json_executor import JSONRunner
from qontinui.scheduling import ScheduleConfig, SchedulerExecutor

EVERY_SECOND = "* * * * * *"
LONG = 60
# How long a stopped run takes to end, so a stop that does not wait is seen
WIND_DOWN = 0.2


class FakeRunner:
    """Notes what runs. A run lasts as long as `lasts`, or until it is stopped."""

    def __init__(self) -> None:
        self.ran: list[str] = []
        self.starts: list[float] = []
        self.timeouts: list[float | None] = []
        self.results: list[bool] = []
        self.lasts = 0.0
        self.running = 0
        self.most_at_once = 0
        self.stop: threading.Event | None = None
        self.on_run: Callable[[str], None] = lambda _workflow: None

    def run(
        self, workflow_id: str, timeout: float | None = None, stop: threading.Event | None = None
    ) -> bool:
        assert stop is not None
        self.stop = stop
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        self.starts.append(time.monotonic())
        self.timeouts.append(timeout)
        self.ran.append(workflow_id)
        self.on_run(workflow_id)
        stopped = stop.wait(self.lasts)
        if stopped:
            time.sleep(WIND_DOWN)
        self.running -= 1
        return not stopped and (self.results.pop(0) if self.results else True)


def schedule(trigger: str = "INTERVAL", **fields: Any) -> ScheduleConfig:
    defaults: dict[str, Any] = {
        "id": "s",
        "name": "S",
        "workflowId": "wf",
        "triggerType": trigger,
        "scheduleType": "FIXED_RATE",
        "checkMode": "CHECK_INACTIVE_ONLY",
        # As the web app exports them, whatever the trigger is
        "intervalSeconds": 0.05,
        "cronExpression": EVERY_SECOND if trigger == "TIME" else "",
        "triggerState": "",
    }
    return ScheduleConfig.from_dict(defaults | fields)


def eventually(condition: Callable[[], bool], seconds: float = 5) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("schedule-")]


@pytest.fixture
def runner() -> FakeRunner:
    return FakeRunner()


@pytest.fixture
def active() -> set[str]:
    return set()


Start = Callable[..., SchedulerExecutor]


@pytest.fixture
def start(runner: FakeRunner, active: set[str]) -> Iterator[Start]:
    """Starts a scheduler with these schedules."""
    executors = []

    def start(*schedules: ScheduleConfig) -> SchedulerExecutor:
        executor = SchedulerExecutor(runner, lambda: active, schedules)
        executors.append(executor)
        executor.start()
        return executor

    yield start
    for executor in executors:
        executor.shutdown()
    assert threads() == []


def statuses(executor: SchedulerExecutor) -> list[str]:
    return [record.status for record in executor.get_execution_history()]


# Start and stop


@pytest.mark.parametrize("trigger", ["INTERVAL", "TIME"])
def test_a_schedule_repeats_from_start_to_stop(runner: FakeRunner, trigger: str):
    executor = SchedulerExecutor(runner, schedules=[schedule(trigger)])
    try:
        assert not eventually(lambda: bool(runner.ran), 0.2)

        executor.start()
        assert eventually(lambda: len(runner.ran) >= 2)

        executor.stop()
        assert eventually(lambda: threads() == [], 1)
        count = len(runner.ran)
        time.sleep(0.2)
        assert len(runner.ran) == count
    finally:
        executor.shutdown()


def test_a_stop_ends_the_running_workflow_and_those_that_wait_for_it(
    start: Start, runner: FakeRunner
):
    runner.lasts = LONG
    executor = start(*(schedule(id=i, workflowId=i) for i in "abc"))
    assert eventually(lambda: len(runner.ran) == 1 and len(threads()) == 3)

    executor.stop()

    assert eventually(lambda: threads() == [], 2)
    assert len(runner.ran) == 1
    assert statuses(executor) == ["cancelled"]


@pytest.mark.parametrize(
    "fields",
    [
        {"initialDelaySeconds": 0.2},
        {"startTime": (datetime.now() + timedelta(days=1)).isoformat()},
        {"requiredStates": ["Menu"], "stateCheckDelaySeconds": 0.2},
        {"trigger": "STATE", "triggerState": "Menu", "stateCheckDelaySeconds": 0.2},
    ],
    ids=["delay", "start-time", "states", "trigger"],
)
def test_a_stop_ends_every_kind_of_wait(
    start: Start, runner: FakeRunner, active: set[str], fields: dict[str, Any]
):
    executor = start(schedule(**fields))
    assert len(threads()) == 1

    executor.stop()

    assert eventually(lambda: threads() == [], 1)
    active.add("Menu")
    time.sleep(0.3)
    assert runner.ran == []


def test_a_stop_ends_the_wait_for_a_retry(start: Start, runner: FakeRunner):
    runner.results = [False]
    executor = start(schedule(maxRetries=1, retryDelaySeconds=LONG))
    assert eventually(lambda: statuses(executor) == ["failed"])

    executor.stop()

    assert eventually(lambda: threads() == [], 1)


def test_a_schedule_starts_over_after_a_restart(start: Start, runner: FakeRunner):
    executor = start(schedule(maxIterations=1))
    assert eventually(lambda: runner.ran == ["wf"])
    executor.stop()

    executor.start()

    assert eventually(lambda: runner.ran == ["wf", "wf"])


def test_shutdown_waits_for_the_running_workflow_and_is_final(runner: FakeRunner):
    runner.lasts = LONG
    executor = SchedulerExecutor(runner, schedules=[schedule()])
    executor.start()
    assert eventually(lambda: runner.running == 1)

    executor.shutdown()

    assert runner.running == 0
    assert threads() == []
    assert not executor.execute_schedule("s")
    with pytest.raises(RuntimeError, match="shut down"):
        executor.start()


def test_the_end_of_the_program_stops_the_running_workflow():
    program = """
import time
from qontinui.scheduling import ScheduleConfig, SchedulerExecutor, TriggerType

class Runner:
    def run(self, workflow_id, timeout, stop):
        print("began", flush=True)
        stopped = stop.wait(20)
        time.sleep(0.5)  # winding down, which the end of the program has to wait for
        print("released" if stopped else "timed-out", flush=True)

every_hour = ScheduleConfig(
    "s", "S", "wf", trigger_type=TriggerType.INTERVAL, interval_seconds=3600
)
SchedulerExecutor(Runner(), schedules=[every_hour]).start()
time.sleep(0.5)
"""
    done = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        timeout=60,
        # pynput connects to the X server on import otherwise.
        env={**os.environ, "PYNPUT_BACKEND": "dummy"},
    )
    assert done.stdout.split()[-2:] == ["began", "released"], done.stderr


# Which schedules run


def test_a_schedule_registered_later_starts_at_once(start: Start, runner: FakeRunner):
    executor = start()
    executor.register_schedule(schedule())
    assert eventually(lambda: "wf" in runner.ran)


def test_registering_a_schedule_again_replaces_it(start: Start, runner: FakeRunner):
    executor = start(schedule(workflowId="old"))
    assert eventually(lambda: "old" in runner.ran)

    executor.register_schedule(schedule(workflowId="new"))

    assert eventually(lambda: "new" in runner.ran and len(threads()) == 1)
    assert "old" not in runner.ran[runner.ran.index("new") :]


@pytest.mark.parametrize("trigger", ["INTERVAL", "TIME"])
def test_an_unregistered_schedule_ends(start: Start, runner: FakeRunner, trigger: str):
    executor = start(schedule(trigger))
    assert eventually(lambda: bool(runner.ran))

    executor.unregister_schedule("s")

    assert eventually(lambda: threads() == [], 0.5)
    assert executor.get_all_schedules() == []


def test_a_disabled_schedule_does_not_run_until_it_is_enabled(start: Start, runner: FakeRunner):
    executor = start(schedule(enabled=False))
    assert threads() == []
    assert not executor.execute_schedule("s")
    assert executor.get_statistics()["disabled_schedules"] == 1

    executor.enable_schedule("s")
    executor.enable_schedule("s")

    assert eventually(lambda: bool(runner.ran))
    assert len(threads()) == 1


@pytest.mark.parametrize(
    "fields",
    [{"trigger": "TIME"}, {"initialDelaySeconds": 0.2}],
    ids=["cron", "initial-delay"],
)
def test_a_schedule_that_is_disabled_and_enabled_runs_once_at_a_time(
    start: Start, runner: FakeRunner, fields: dict[str, Any]
):
    executor = start(schedule(**fields))

    executor.disable_schedule("s")
    assert eventually(lambda: threads() == [], 1)
    time.sleep(0.3)
    assert runner.ran == []

    executor.enable_schedule("s")
    assert len(threads()) == 1


# Triggers


def test_a_manual_schedule_runs_once_each_time(start: Start, runner: FakeRunner):
    executor = start(schedule("MANUAL"))
    assert threads() == []

    assert executor.execute_schedule("s")
    assert eventually(lambda: statuses(executor) == ["success"])
    time.sleep(0.2)
    assert runner.ran == ["wf"]

    assert not executor.execute_schedule("unknown")


def test_an_interval_does_not_speed_up_a_cron_schedule(start: Start, runner: FakeRunner):
    start(schedule("TIME", intervalSeconds=0.01))
    assert eventually(lambda: len(runner.ran) >= 2)
    assert runner.starts[1] - runner.starts[0] > 0.5


@pytest.mark.parametrize(
    "schedule_type, least, most", [("FIXED_RATE", 0.25, 0.5), ("FIXED_DELAY", 0.55, 0.85)]
)
def test_the_interval_lies_between_starts_or_runs(
    start: Start, runner: FakeRunner, schedule_type: str, least: float, most: float
):
    runner.lasts = 0.3
    start(schedule(intervalSeconds=0.3, scheduleType=schedule_type))
    assert eventually(lambda: len(runner.starts) >= 3)
    assert least < (runner.starts[2] - runner.starts[0]) / 2 < most


def test_a_fixed_rate_does_not_make_up_for_missed_starts(start: Start, runner: FakeRunner):
    runner.lasts = 1

    def next_ones_are_short(_workflow: str) -> None:
        if len(runner.ran) > 1:
            runner.lasts = 0

    runner.on_run = next_ones_are_short
    start(schedule(intervalSeconds=0.2))
    assert eventually(lambda: len(runner.starts) >= 4)
    assert runner.starts[3] - runner.starts[1] > 0.3


def test_a_cron_time_during_a_run_is_left_out(start: Start, runner: FakeRunner):
    runner.lasts = 1.3

    def next_ones_are_short(_workflow: str) -> None:
        if len(runner.ran) > 1:
            runner.lasts = 0

    runner.on_run = next_ones_are_short
    start(schedule("TIME"))
    assert eventually(lambda: len(runner.starts) >= 2)
    # Not at once after the first run, but at the next full second
    assert runner.starts[1] - runner.starts[0] > 1.6


def test_a_cron_schedule_runs_from_its_start_time_until_its_end_time(
    start: Start, runner: FakeRunner
):
    begins = datetime.now().replace(microsecond=0) + timedelta(seconds=2)
    ends = begins + timedelta(seconds=1)

    executor = start(
        schedule("TIME", startTime=begins.isoformat(), endTime=ends.isoformat())
    )

    assert eventually(lambda: bool(runner.ran))
    # Due at the end time next, for which it does not wait
    assert eventually(lambda: threads() == [], 0.5)
    assert datetime.now() < ends
    assert len(runner.ran) == 1
    [ended] = executor.get_all_schedules()
    assert ended.next_execution is None


def test_a_state_that_becomes_active_starts_a_schedule(
    start: Start, runner: FakeRunner, active: set[str]
):
    executor = start(schedule("STATE", triggerState="Menu", stateCheckDelaySeconds=0.02))
    time.sleep(0.1)
    assert runner.ran == []

    active.add("Menu")
    assert eventually(lambda: len(runner.ran) == 1)
    time.sleep(0.2)
    assert len(runner.ran) == 1, "it stayed active"

    active.clear()
    time.sleep(0.2)
    active.add("Menu")
    assert eventually(lambda: len(runner.ran) == 2)
    assert set(statuses(executor)) == {"success"}


def test_a_state_that_ended_before_the_beginning_starts_nothing(
    start: Start, runner: FakeRunner, active: set[str]
):
    executor = start(
        schedule("STATE", id="t", workflowId="follows", triggerState="Menu",
                 initialDelaySeconds=0.5, stateCheckDelaySeconds=0.02),
        schedule("MANUAL", id="m", workflowId="other"),
    )
    active.add("Menu")
    executor.execute_schedule("m")
    # The active states are looked at after this run
    assert eventually(lambda: statuses(executor) == ["success"] and len(threads()) == 1)
    active.clear()

    time.sleep(0.7)

    assert runner.ran == ["other"]


def test_a_state_that_a_scheduled_run_activates_starts_a_schedule_at_once(
    start: Start, runner: FakeRunner, active: set[str]
):
    runner.on_run = lambda workflow: active.add("Menu") if workflow == "opens" else None
    executor = start(
        schedule("STATE", id="t", workflowId="follows", triggerState="Menu",
                 stateCheckDelaySeconds=LONG),
        schedule("MANUAL", id="m", workflowId="opens"),
    )
    time.sleep(0.1)
    executor.execute_schedule("m")
    assert eventually(lambda: runner.ran == ["opens", "follows"])


# Conditions


def test_workflows_run_one_at_a_time_by_priority(start: Start, runner: FakeRunner):
    runner.lasts = LONG
    waiting = ["9", "3", "7", "1", "8", "2", "6", "4"]
    executor = start(
        *(
            schedule("MANUAL", id=str(p), workflowId=str(p), priority=p)
            for p in range(1, 10)
        )
    )
    executor.execute_schedule("5")
    assert eventually(lambda: runner.ran == ["5"])
    for schedule_id in waiting:
        executor.execute_schedule(schedule_id)
    assert eventually(lambda: len(executor._waiting) == len(waiting))

    runner.lasts = 0
    assert runner.stop is not None
    runner.stop.set()

    assert eventually(lambda: len(runner.ran) == 9)
    assert runner.ran == ["5", *sorted(waiting)]
    assert runner.most_at_once == 1


@pytest.mark.parametrize(
    "fields, before, after",
    [
        ({"requiredStates": ["Menu"]}, set(), {"Menu"}),
        ({"forbiddenStates": ["Error"]}, {"Error"}, set()),
    ],
    ids=["required", "forbidden"],
)
def test_a_run_waits_for_its_states(
    start: Start,
    runner: FakeRunner,
    active: set[str],
    fields: dict[str, Any],
    before: set[str],
    after: set[str],
):
    active |= before
    start(schedule(stateCheckDelaySeconds=0.02, **fields))
    time.sleep(0.2)
    assert runner.ran == []

    active.clear()
    active |= after
    assert eventually(lambda: bool(runner.ran))


def test_a_run_can_be_skipped_for_its_states(start: Start, runner: FakeRunner):
    executor = start(schedule(requiredStates=["Menu"], skipIfStatesMissing=True))

    assert eventually(lambda: statuses(executor)[:2] == ["skipped", "skipped"])
    assert runner.ran == []
    assert "Menu" in (executor.get_execution_history()[0].error_message or "")


# Limits


@pytest.mark.parametrize("trigger", ["INTERVAL", "TIME", "MANUAL"])
def test_no_more_iterations_run_than_allowed(start: Start, runner: FakeRunner, trigger: str):
    executor = start(schedule(trigger, maxIterations=1))
    if trigger == "MANUAL":
        assert executor.execute_schedule("s")
    assert eventually(lambda: runner.ran == ["wf"])
    assert eventually(lambda: threads() == [], 2)
    assert not executor.execute_schedule("s")
    assert runner.ran == ["wf"]


@pytest.mark.parametrize("trigger", ["INTERVAL", "TIME", "MANUAL"])
def test_nothing_runs_outside_the_start_and_end_time(
    start: Start, runner: FakeRunner, trigger: str
):
    past, future = "2020-01-01T00:00:00Z", "2099-01-01T00:00:00"
    executor = start(
        schedule(trigger, id="ended", endTime=past), schedule(trigger, id="early", startTime=future)
    )
    assert not executor.execute_schedule("ended")
    assert not executor.execute_schedule("early")
    time.sleep(1.2 if trigger == "TIME" else 0.2)
    assert runner.ran == []


def test_a_schedule_runs_between_its_start_and_end_time(start: Start, runner: FakeRunner):
    now = datetime.now()
    limits = {
        "startTime": (now + timedelta(seconds=0.4)).isoformat(),
        "endTime": (now + timedelta(seconds=0.8)).isoformat(),
    }
    start(schedule(**limits))
    assert not eventually(lambda: bool(runner.ran), 0.2)
    assert eventually(lambda: bool(runner.ran), 1)
    assert eventually(lambda: threads() == [], 2)


def test_a_cron_schedule_with_an_end_time_without_zone_runs(start: Start, runner: FakeRunner):
    start(schedule("TIME", endTime="2099-01-01T00:00:00"))
    assert eventually(lambda: bool(runner.ran))


def test_a_schedule_that_ends_while_it_waits_does_not_run(
    start: Start, runner: FakeRunner
):
    runner.lasts = 0.8
    ends = datetime.now() + timedelta(seconds=0.4)
    executor = start(
        schedule("MANUAL", id="long", workflowId="long"),
        schedule("MANUAL", id="late", workflowId="late", endTime=ends.isoformat()),
    )
    executor.execute_schedule("long")
    assert eventually(lambda: runner.ran == ["long"])
    assert executor.execute_schedule("late")

    assert eventually(lambda: threads() == [])
    assert runner.ran == ["long"]


def test_a_stop_while_the_states_are_looked_at_counts(runner: FakeRunner):
    executor: SchedulerExecutor

    def states() -> set[str]:
        executor.stop()
        return {"Menu"}

    executor = SchedulerExecutor(
        runner, states, [schedule("MANUAL", requiredStates=["Menu"])]
    )
    executor.execute_schedule("s")

    assert eventually(lambda: threads() == [], 2)
    assert runner.ran == []


def test_a_run_over_its_time_limit_has_failed(start: Start, runner: FakeRunner):
    runner.lasts = 0.1
    executor = start(schedule("MANUAL", timeoutSeconds=0.05))
    executor.execute_schedule("s")
    assert eventually(lambda: statuses(executor) == ["timeout"])
    assert runner.timeouts == [0.05]
    assert executor.get_statistics()["failed_executions"] == 1


# Failures


def test_a_failure_does_not_end_the_schedule(start: Start, runner: FakeRunner):
    runner.results = [False, True, False]
    executor = start(schedule())
    assert eventually(lambda: len(statuses(executor)) >= 5)
    assert statuses(executor)[:4] == ["failed", "success", "failed", "success"]


def test_an_error_of_the_runner_is_a_failure_with_a_reason(start: Start, runner: FakeRunner):
    def broken(_workflow: str) -> None:
        raise OSError("no screen")

    runner.on_run = broken
    executor = start(schedule("MANUAL"))
    executor.execute_schedule("s")
    assert eventually(lambda: statuses(executor) == ["failed"])
    assert executor.get_execution_history()[0].error_message == "no screen"


def test_a_failed_run_is_repeated_as_often_as_allowed(start: Start, runner: FakeRunner):
    runner.results = [False] * 9
    executor = start(schedule(maxIterations=1, maxRetries=2, retryDelaySeconds=0.1))
    assert eventually(lambda: threads() == [])
    assert len(runner.ran) == 3
    assert runner.starts[1] - runner.starts[0] >= 0.1
    assert [r.iteration_count for r in executor.get_execution_history()] == [1, 1, 1]


def test_no_failed_run_is_repeated_by_default(start: Start, runner: FakeRunner):
    runner.results = [False]
    start(schedule(maxIterations=1))
    assert eventually(lambda: threads() == [])
    assert runner.ran == ["wf"]


def test_a_stopped_run_is_no_failure(start: Start, runner: FakeRunner):
    runner.results = [False, True, True]

    def stop_the_second(_workflow: str) -> None:
        if len(runner.ran) == 2:
            assert runner.stop is not None
            runner.stop.set()

    runner.on_run = stop_the_second
    executor = start(
        schedule(failureThreshold=2, stateRebuildDelaySeconds=LONG, maxRetries=0)
    )
    assert eventually(lambda: len(runner.starts) >= 3)
    assert statuses(executor)[:2] == ["failed", "cancelled"]


def test_a_run_that_is_stopped_after_its_time_limit_is_not_repeated(
    start: Start, runner: FakeRunner
):
    runner.lasts = LONG
    executor = start(
        schedule("MANUAL", timeoutSeconds=0.1, maxRetries=1, retryDelaySeconds=0)
    )
    executor.execute_schedule("s")
    assert eventually(lambda: runner.ran == ["wf"])
    time.sleep(0.2)

    assert runner.stop is not None
    runner.stop.set()

    assert eventually(lambda: threads() == [])
    assert statuses(executor) == ["cancelled"]


def test_a_schedule_pauses_after_too_many_failures(start: Start, runner: FakeRunner):
    runner.results = [False, True, False, False]
    start(schedule(failureThreshold=2, stateRebuildDelaySeconds=0.6))
    assert eventually(lambda: len(runner.starts) >= 5)
    gaps = [b - a for a, b in zip(runner.starts, runner.starts[1:], strict=False)]
    assert max(gaps[:3]) < 0.5
    assert gaps[3] >= 0.6


# With a real runner


CONFIG: dict[str, Any] = {
    "version": "2.0.0",
    "metadata": {"name": "Schedules"},
    "settings": {"execution": {"executionMode": "real"}},
    "states": [
        {"id": "s1", "name": "Start", "isInitial": True},
        {"id": "s2", "name": "Menu"},
    ],
    "workflows": [
        {
            "id": "wf",
            "name": "WF",
            "version": "1.0.0",
            "actions": [
                {"id": "a", "type": "WAIT", "config": {"waitFor": "time", "duration": 1}},
                {
                    "id": "b",
                    "type": "WAIT",
                    "config": {"waitFor": "time", "duration": 1},
                    "base": {"pauseBeforeBegin": 60000},
                },
            ],
            "connections": {"a": {"main": [[{"action": "b", "type": "main", "index": 0}]]}},
        }
    ],
}
EXPORTED = {
    "id": "s",
    "name": "S",
    "workflowId": "wf",
    "triggerType": "INTERVAL",
    "scheduleType": "FIXED_DELAY",
    "checkMode": "CHECK_ALL",
    "intervalSeconds": 60,
    "maxIterations": None,
}


@pytest.fixture
def load(tmp_path: Path) -> Iterator[Callable[..., JSONRunner]]:
    runners = []

    def load(**fields: Any) -> JSONRunner:
        path = tmp_path / "config.json"
        path.write_text(json.dumps(CONFIG | {"schedules": [EXPORTED | fields]}))
        runner = JSONRunner(str(path))
        runners.append(runner)
        runner.load_configuration()
        return runner

    yield load
    for runner in runners:
        runner.cleanup()
    navigation_api.reset_for_tests()
    registry.clear_all()


def test_a_stop_ends_a_real_workflow_during_a_pause(load: Callable[..., JSONRunner]):
    runner = load()
    assert not eventually(lambda: bool(threads()), 0.2)
    assert runner.start_scheduler()
    assert runner.scheduler_executor is not None
    executor = runner.scheduler_executor
    assert eventually(lambda: statuses(executor) == ["running"])
    time.sleep(0.3)

    runner.stop_scheduler()

    assert eventually(lambda: threads() == [], 3)
    assert statuses(executor) == ["cancelled"]


@pytest.mark.parametrize("state, runs", [("Start", True), ("s1", True), ("Menu", False)])
def test_the_required_states_are_the_active_ones_by_name_or_id(
    load: Callable[..., JSONRunner], state: str, runs: bool
):
    runner = load(requiredStates=[state], skipIfStatesMissing=True)
    runner.start_scheduler()
    assert runner.scheduler_executor is not None
    executor = runner.scheduler_executor
    assert eventually(lambda: bool(statuses(executor)))
    assert statuses(executor) == ["running" if runs else "skipped"]


@pytest.mark.parametrize(
    "fields",
    [
        {"requiredStates": ["Nowhere"]},
        {"forbiddenStates": ["Nowhere"]},
        {"triggerType": "STATE", "triggerState": "Nowhere"},
    ],
)
def test_a_schedule_with_an_unknown_state_is_refused(
    load: Callable[..., JSONRunner], capsys: pytest.CaptureFixture[str], fields: dict[str, Any]
):
    assert load(**fields).config is None
    assert "Schedule s references unknown state: Nowhere" in capsys.readouterr().out


def test_the_scheduler_is_gone_with_the_configuration(
    load: Callable[..., JSONRunner], capsys: pytest.CaptureFixture[str]
):
    runner = load()
    runner.start_scheduler()
    runner.cleanup()

    assert not runner.start_scheduler()
    assert not runner.stop_scheduler()
    assert runner.get_scheduler_statistics() == {}
    assert threads() == []
