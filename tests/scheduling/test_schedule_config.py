"""Tests for ScheduleConfig and related dataclasses."""

import time
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest

from qontinui.scheduling import (
    CheckMode,
    ExecutionRecord,
    ScheduleConfig,
    ScheduleType,
    TriggerType,
)
from qontinui.scheduling.schedule_config import next_cron_time


class TestScheduleConfig:
    """Tests for ScheduleConfig dataclass."""

    def test_schedule_config_creation(self):
        """Test creating a basic ScheduleConfig."""
        config = ScheduleConfig(
            id="test-schedule",
            name="Test Schedule",
            description="Test description",
            workflow_id="test-workflow",
        )

        assert config.id == "test-schedule"
        assert config.name == "Test Schedule"
        assert config.description == "Test description"
        assert config.workflow_id == "test-workflow"
        assert config.trigger_type == TriggerType.MANUAL
        assert config.enabled is True
        assert config.priority == 10

    def test_schedule_config_with_time_based_trigger(self):
        """Test creating a time-based schedule."""
        config = ScheduleConfig(
            id="daily-schedule",
            name="Daily Schedule",
            workflow_id="daily-workflow",
            trigger_type=TriggerType.TIME_BASED,
            cron_expression="0 9 * * *",
            start_time=datetime(2025, 1, 13, 9, 0, 0),
            end_time=datetime(2025, 12, 31, 23, 59, 59),
        )

        assert config.trigger_type == TriggerType.TIME_BASED
        assert config.cron_expression == "0 9 * * *"
        assert config.start_time is not None
        assert config.end_time is not None

    def test_schedule_config_with_interval_trigger(self):
        """Test creating an interval-based schedule."""
        config = ScheduleConfig(
            id="interval-schedule",
            name="Interval Schedule",
            workflow_id="interval-workflow",
            trigger_type=TriggerType.INTERVAL,
            interval_seconds=300,
            initial_delay_seconds=60,
        )

        assert config.trigger_type == TriggerType.INTERVAL
        assert config.interval_seconds == 300
        assert config.initial_delay_seconds == 60

    def test_schedule_config_with_state_requirements(self):
        """Test schedule with state requirements."""
        config = ScheduleConfig(
            id="state-schedule",
            name="State Schedule",
            workflow_id="state-workflow",
            required_states=["main-menu", "logged-in"],
            forbidden_states=["error-dialog"],
            check_mode=CheckMode.CHECK_INACTIVE_ONLY,
            skip_if_states_missing=False,
        )

        assert config.required_states == ["main-menu", "logged-in"]
        assert config.forbidden_states == ["error-dialog"]
        assert config.check_mode == CheckMode.CHECK_INACTIVE_ONLY
        assert config.skip_if_states_missing is False

    def test_schedule_config_with_iteration_limit(self):
        """Test schedule with iteration limit."""
        config = ScheduleConfig(
            id="limited-schedule",
            name="Limited Schedule",
            workflow_id="limited-workflow",
            max_iterations=10,
        )

        assert config.max_iterations == 10

    def test_schedule_config_to_dict(self):
        """Test converting ScheduleConfig to dictionary."""
        config = ScheduleConfig(
            id="test-schedule",
            name="Test Schedule",
            description="Test description",
            workflow_id="test-workflow",
            trigger_type=TriggerType.INTERVAL,
            interval_seconds=300,
            required_states=["main-menu"],
            forbidden_states=["error"],
            max_iterations=5,
            enabled=True,
            priority=10,
        )

        data = config.to_dict()

        assert data["id"] == "test-schedule"
        assert data["name"] == "Test Schedule"
        assert data["workflowId"] == "test-workflow"
        assert data["triggerType"] == "INTERVAL"
        assert data["intervalSeconds"] == 300
        assert data["requiredStates"] == ["main-menu"]
        assert data["forbiddenStates"] == ["error"]
        assert data["maxIterations"] == 5
        assert data["enabled"] is True
        assert data["priority"] == 10

    def test_schedule_config_from_dict(self):
        """Test creating ScheduleConfig from dictionary."""
        data = {
            "id": "test-schedule",
            "name": "Test Schedule",
            "description": "Test description",
            "workflowId": "test-workflow",
            "triggerType": "INTERVAL",
            "scheduleType": "FIXED_RATE",
            "intervalSeconds": 300,
            "initialDelaySeconds": 60,
            "requiredStates": ["main-menu"],
            "forbiddenStates": ["error"],
            "checkMode": "CHECK_INACTIVE_ONLY",
            "skipIfStatesMissing": False,
            "maxIterations": 5,
            "enabled": True,
            "priority": 10,
        }

        config = ScheduleConfig.from_dict(data)

        assert config.id == "test-schedule"
        assert config.name == "Test Schedule"
        assert config.workflow_id == "test-workflow"
        assert config.trigger_type == TriggerType.INTERVAL
        assert config.schedule_type == ScheduleType.FIXED_RATE
        assert config.interval_seconds == 300
        assert config.initial_delay_seconds == 60
        assert config.required_states == ["main-menu"]
        assert config.forbidden_states == ["error"]
        assert config.check_mode == CheckMode.CHECK_INACTIVE_ONLY
        assert config.skip_if_states_missing is False
        assert config.max_iterations == 5
        assert config.enabled is True
        assert config.priority == 10

    def test_schedule_config_roundtrip(self):
        """Test to_dict -> from_dict roundtrip."""
        original = ScheduleConfig(
            id="roundtrip-test",
            name="Roundtrip Test",
            workflow_id="test-workflow",
            trigger_type=TriggerType.TIME_BASED,
            cron_expression="0 9 * * *",
            required_states=["state1", "state2"],
            forbidden_states=["state3"],
            check_mode=CheckMode.CHECK_ALL,
            max_iterations=10,
        )

        data = original.to_dict()
        restored = ScheduleConfig.from_dict(data)

        assert restored.id == original.id
        assert restored.name == original.name
        assert restored.workflow_id == original.workflow_id
        assert restored.trigger_type == original.trigger_type
        assert restored.cron_expression == original.cron_expression
        assert restored.required_states == original.required_states
        assert restored.forbidden_states == original.forbidden_states
        assert restored.check_mode == original.check_mode
        assert restored.max_iterations == original.max_iterations


WEB: dict[str, Any] = {
    "id": "s",
    "name": "S",
    "workflowId": "wf",
    "triggerType": "INTERVAL",
    "scheduleType": "FIXED_RATE",
    "checkMode": "CHECK_INACTIVE_ONLY",
    "intervalSeconds": 60,
    "stateCheckDelaySeconds": 5,
    "stateRebuildDelaySeconds": 10,
    "failureThreshold": 3,
    "enabled": True,
    "createdAt": "2026-01-01T00:00:00.000Z",
}


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"intervalSeconds": None}, "an INTERVAL trigger needs intervalSeconds"),
        ({"intervalSeconds": "60"}, "intervalSeconds must be a number above 0, not '60'"),
        ({"intervalSeconds": 0}, "intervalSeconds must be"),
        ({"intervalSeconds": True}, "intervalSeconds must be"),
        ({"intervalSeconds": float("nan")}, "intervalSeconds must be"),
        ({"triggerType": "TIME"}, "a TIME trigger needs cronExpression"),
        ({"triggerType": "TIME", "cronExpression": "nope"}, "invalid cron expression 'nope'"),
        ({"triggerType": "TIME", "cronExpression": 5}, "invalid cron expression 5"),
        ({"triggerType": "TIME", "cronExpression": "0 0 30 2 *"}, "invalid cron expression"),
        ({"triggerType": "STATE", "triggerState": ""}, "a STATE trigger needs triggerState"),
        ({"triggerType": "interval"}, "invalid triggerType 'interval'"),
        ({"startTime": "tomorrow"}, "invalid startTime 'tomorrow'"),
        ({"endTime": 5}, "invalid endTime 5"),
        ({"maxIterations": 0}, "maxIterations must be"),
        ({"maxRetries": -1}, "maxRetries must be"),
        ({"failureThreshold": 0}, "failureThreshold must be"),
        ({"timeoutSeconds": 0}, "timeoutSeconds must be"),
        ({"stateCheckDelaySeconds": 0}, "stateCheckDelaySeconds must be"),
        ({"initialDelaySeconds": "1"}, "initialDelaySeconds must be"),
        ({"priority": "high"}, "priority must be"),
        ({"enabled": "false"}, "enabled must be true or false"),
        ({"requiredStates": "Menu"}, "requiredStates must be a list"),
    ],
)
def test_an_invalid_value_is_refused_with_its_name(fields: dict[str, Any], message: str):
    with pytest.raises(ValueError, match="schedule 's': ") as error:
        ScheduleConfig.from_dict(WEB | fields)
    assert message in str(error.value)


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"requiredStates": ["A"], "checkMode": "CHECK_ALL"}, "checkMode"),
        ({"forbiddenStates": ["A"], "rebuildOnMismatch": True}, "rebuildOnMismatch"),
        ({"triggerType": "MANUAL", "initialDelaySeconds": 3}, "initialDelaySeconds"),
        ({"maxIteration": 3}, "unknown maxIteration has no effect"),
        ({}, None),
        ({"checkMode": "CHECK_ALL", "projectName": "P"}, None),
        ({"requiredStates": ["A"], "triggerState": ""}, None),
    ],
)
def test_a_setting_without_effect_says_so(
    caplog: pytest.LogCaptureFixture, fields: dict[str, Any], message: str | None
):
    ScheduleConfig.from_dict(WEB | fields)
    if message:
        assert message in caplog.text
    else:
        assert caplog.text == ""


@pytest.fixture
def new_york(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="needs a settable time zone")
@pytest.mark.usefixtures("new_york")
class TestLocalTime:
    def test_a_time_without_a_zone_is_local(self):
        config = ScheduleConfig.from_dict(
            WEB | {"startTime": "2026-07-01T09:00:00", "endTime": "2026-07-01T09:00:00Z"}
        )
        assert config.start_time == datetime(2026, 7, 1, 13, tzinfo=UTC)
        assert config.end_time == datetime(2026, 7, 1, 9, tzinfo=UTC)

    @pytest.mark.parametrize(
        "expression, after, expected",
        [
            ("0 9 * * *", (2026, 7, 1, 12), (2026, 7, 1, 13)),
            # The clock changes in the night before
            ("0 9 * * *", (2026, 3, 7, 15), (2026, 3, 8, 13)),
            ("0 9 * * *", (2026, 10, 31, 15), (2026, 11, 1, 14)),
            # 1:30 is shown twice, first at 5:30 and then at 6:30 UTC
            ("*/10 * * * *", (2026, 11, 1, 5, 30), (2026, 11, 1, 5, 40)),
            ("*/10 * * * *", (2026, 11, 1, 6, 30), (2026, 11, 1, 6, 40)),
            # From the first pass to the second, and out of it
            ("*/10 * * * *", (2026, 11, 1, 5, 50), (2026, 11, 1, 6, 0)),
            ("*/10 * * * *", (2026, 11, 1, 6, 50), (2026, 11, 1, 7, 0)),
            ("0 * * * *", (2026, 11, 1, 5, 0), (2026, 11, 1, 6, 0)),
            ("0 * * * *", (2026, 11, 1, 6, 0), (2026, 11, 1, 7, 0)),
            ("@hourly", (2026, 11, 1, 5, 0), (2026, 11, 1, 6, 0)),
            ("* * * * * *", (2026, 11, 1, 5, 59, 59), (2026, 11, 1, 6, 0)),
            ("*/20 1 * * *", (2026, 11, 1, 5, 40), (2026, 11, 1, 6, 0)),
            ("*/20 9 * * *", (2026, 10, 31, 13, 40), (2026, 11, 1, 14, 0)),
            # A time of the day comes once
            ("30 1 * * *", (2026, 11, 1, 5, 0), (2026, 11, 1, 5, 30)),
            ("30 1 * * *", (2026, 11, 1, 5, 30), (2026, 11, 2, 6, 30)),
            ("0,30 1 * * 0", (2026, 11, 1, 5, 30), (2026, 11, 8, 6, 0)),
            ("30 2 * * *", (2026, 3, 8, 5, 0), (2026, 3, 8, 7, 30)),
            # 2:30 is not shown
            ("*/30 * * * *", (2026, 3, 8, 6, 45), (2026, 3, 8, 7, 0)),
        ],
    )
    def test_a_cron_expression_is_in_local_time(
        self, expression: str, after: tuple[int, ...], expected: tuple[int, ...]
    ):
        due = next_cron_time(expression, datetime(*after, tzinfo=UTC))  # type: ignore[arg-type, misc]
        assert due == datetime(*expected, tzinfo=UTC)  # type: ignore[arg-type, misc]


class TestExecutionRecord:
    """Tests for ExecutionRecord dataclass."""

    def test_execution_record_creation(self):
        """Test creating an ExecutionRecord."""
        start = datetime.now()
        record = ExecutionRecord(
            id="exec-1",
            schedule_id="schedule-1",
            workflow_id="workflow-1",
            start_time=start,
        )

        assert record.id == "exec-1"
        assert record.schedule_id == "schedule-1"
        assert record.workflow_id == "workflow-1"
        assert record.start_time == start
        assert record.status == "running"
        assert record.iteration_count == 0

    def test_execution_record_duration(self):
        """Test calculating execution duration."""
        start = datetime(2025, 1, 13, 10, 0, 0)
        end = datetime(2025, 1, 13, 10, 5, 30)

        record = ExecutionRecord(
            id="exec-1",
            schedule_id="schedule-1",
            workflow_id="workflow-1",
            start_time=start,
            end_time=end,
        )

        duration = record.duration_seconds()
        assert duration == 330.0  # 5 minutes 30 seconds

    def test_execution_record_duration_no_end(self):
        """Test duration when execution hasn't ended."""
        record = ExecutionRecord(
            id="exec-1",
            schedule_id="schedule-1",
            workflow_id="workflow-1",
            start_time=datetime.now(),
        )

        assert record.duration_seconds() is None

    def test_execution_record_to_dict(self):
        """Test converting ExecutionRecord to dictionary."""
        start = datetime(2025, 1, 13, 10, 0, 0)
        end = datetime(2025, 1, 13, 10, 5, 0)

        record = ExecutionRecord(
            id="exec-1",
            schedule_id="schedule-1",
            workflow_id="workflow-1",
            start_time=start,
            end_time=end,
            status="success",
            iteration_count=5,
        )

        data = record.to_dict()

        assert data["id"] == "exec-1"
        assert data["scheduleId"] == "schedule-1"
        assert data["workflowId"] == "workflow-1"
        assert data["status"] == "success"
        assert data["iterationCount"] == 5
        assert data["durationSeconds"] == 300.0


class TestTriggerType:
    """Tests for TriggerType enum."""

    def test_trigger_type_values(self):
        """Test TriggerType enum values."""
        assert TriggerType.TIME_BASED.value == "TIME"
        assert TriggerType.INTERVAL.value == "INTERVAL"
        assert TriggerType.STATE_BASED.value == "STATE"
        assert TriggerType.MANUAL.value == "MANUAL"

    def test_trigger_type_from_string(self):
        """Test creating TriggerType from string."""
        assert TriggerType("TIME") == TriggerType.TIME_BASED
        assert TriggerType("INTERVAL") == TriggerType.INTERVAL
        assert TriggerType("STATE") == TriggerType.STATE_BASED
        assert TriggerType("MANUAL") == TriggerType.MANUAL


class TestCheckMode:
    """Tests for CheckMode enum."""

    def test_check_mode_values(self):
        """Test CheckMode enum values."""
        assert CheckMode.CHECK_ALL.value == "CHECK_ALL"
        assert CheckMode.CHECK_INACTIVE_ONLY.value == "CHECK_INACTIVE_ONLY"

    def test_check_mode_from_string(self):
        """Test creating CheckMode from string."""
        assert CheckMode("CHECK_ALL") == CheckMode.CHECK_ALL
        assert CheckMode("CHECK_INACTIVE_ONLY") == CheckMode.CHECK_INACTIVE_ONLY


class TestScheduleType:
    """Tests for ScheduleType enum."""

    def test_schedule_type_values(self):
        """Test ScheduleType enum values."""
        assert ScheduleType.FIXED_RATE.value == "FIXED_RATE"
        assert ScheduleType.FIXED_DELAY.value == "FIXED_DELAY"

    def test_schedule_type_from_string(self):
        """Test creating ScheduleType from string."""
        assert ScheduleType("FIXED_RATE") == ScheduleType.FIXED_RATE
        assert ScheduleType("FIXED_DELAY") == ScheduleType.FIXED_DELAY
