"""The schedules of a configuration run its workflows, between start and stop only."""

import json
import threading
from pathlib import Path

import pytest

from qontinui import navigation_api, registry
from qontinui.json_executor import JSONRunner
from qontinui.scheduling import ScheduleConfig, SchedulerExecutor, TriggerType


class RecordingRunner:
    def __init__(self) -> None:
        self.ran: list[str] = []
        self.has_run = threading.Event()

    def run(self, workflow_id: str) -> bool:
        self.ran.append(workflow_id)
        self.has_run.set()
        return True


def interval(seconds: float) -> ScheduleConfig:
    return ScheduleConfig(
        id="s",
        name="S",
        workflow_id="wf",
        trigger_type=TriggerType.INTERVAL,
        interval_seconds=seconds,  # type: ignore[arg-type]
    )


def test_a_schedule_waits_for_start_and_ends_with_stop() -> None:
    runner = RecordingRunner()
    executor = SchedulerExecutor(runner, schedules=[interval(0.05)])
    try:
        assert not runner.has_run.wait(0.3)

        executor.start()
        assert runner.has_run.wait(5)

        executor.stop()
        executor.scheduler.executor.shutdown(wait=True)
        count = len(runner.ran)
        assert not threading.Event().wait(0.3)
        assert len(runner.ran) == count
    finally:
        executor.shutdown()


def test_a_schedule_runs_again_after_a_restart() -> None:
    runner = RecordingRunner()
    executor = SchedulerExecutor(runner, schedules=[interval(60)])
    try:
        for _ in range(2):
            runner.has_run.clear()
            executor.start()
            assert runner.has_run.wait(5)
            executor.stop()
        assert runner.ran == ["wf", "wf"]
    finally:
        executor.shutdown()


def test_the_schedules_of_a_file_are_read_as_the_web_app_writes_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "version": "2.0.0",
                "metadata": {"name": "Schedules"},
                "states": [{"id": "s1", "name": "Start", "isInitial": True}],
                "workflows": [
                    {"id": "wf", "name": "WF", "version": "1.0.0", "actions": [], "connections": {}}
                ],
                "schedules": [
                    {
                        "id": "every-minute",
                        "name": "Every minute",
                        "workflowId": "wf",
                        "triggerType": "INTERVAL",
                        "scheduleType": "FIXED_DELAY",
                        "checkMode": "CHECK_ALL",
                        "intervalSeconds": 60,
                        "maxIterations": None,
                    }
                ],
            }
        )
    )
    ran = threading.Event()
    runner = JSONRunner(str(path))
    monkeypatch.setattr(runner, "run", lambda workflow_id: ran.set() or workflow_id == "wf")
    try:
        assert runner.load_configuration()
        assert not ran.wait(0.3)
        assert runner.config is not None
        assert runner.config.schedules[0].trigger_type is TriggerType.INTERVAL
        assert runner.config.schedules[0].max_iterations == -1

        runner.start_scheduler()
        assert ran.wait(5)
    finally:
        runner.cleanup()
        navigation_api.reset_for_tests()
        registry.clear_all()
