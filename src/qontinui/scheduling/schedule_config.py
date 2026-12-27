"""The schedules of a configuration, and the record of their runs."""

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

from croniter import CroniterError, croniter  # type: ignore[import-untyped]
from qontinui_schemas.common import utc_now

logger = logging.getLogger(__name__)


class TriggerType(Enum):
    """Types of schedule triggers."""

    TIME_BASED = "TIME"  # Scheduled at specific times (cron)
    INTERVAL = "INTERVAL"  # Repeating every interval_seconds
    STATE_BASED = "STATE"  # Whenever trigger_state becomes active
    MANUAL = "MANUAL"  # Only through execute_schedule()


class CheckMode(Enum):
    """Which states the exporting app wants to be checked.

    Both act alike here: a schedule reads which states are active, for which no
    screen search is needed.
    """

    CHECK_ALL = "CHECK_ALL"
    CHECK_INACTIVE_ONLY = "CHECK_INACTIVE_ONLY"


class ScheduleType(Enum):
    """What the interval of an INTERVAL schedule lies between."""

    FIXED_RATE = "FIXED_RATE"
    """The starts of two runs. After a longer run the next starts at once, and starts
    that were missed are not made up for."""

    FIXED_DELAY = "FIXED_DELAY"
    """The end of a run and the start of the next."""


def next_cron_time(expression: str, after: datetime) -> datetime:
    """The first time of a cron expression, in local time, after another time.

    When the clock goes back, it shows an hour twice. As in cron, an expression with a *
    in its minutes or hours keeps its rhythm and is due in both, and any other, such as
    "30 2 * * *", is due once. A time that the clock skips is due an hour later.

    Raises:
        ValueError: If the expression is invalid or never due
    """
    try:
        # On local clock time without zone, so 9:00 stays 9:00 when the offset changes
        clock = after.astimezone().replace(tzinfo=None)
        times = croniter(expression, clock)
        is_rhythm = any("*" in field for field in times.expressions[:2])
        while True:
            due, again = _moments(times.get_next(datetime))
            if due > after:
                break
            if is_rhythm and again > after:
                return again
        went_back = _offset(after) - _offset(due)
        if is_rhythm and went_back > timedelta():
            # The times that were due since then can be due again before this one
            times = croniter(expression, clock - went_back)
            first, again = _moments(times.get_next(datetime))
            while first < due:
                if again > max(first, after):
                    return min(again, due)
                first, again = _moments(times.get_next(datetime))
        return due
    except (CroniterError, AttributeError, TypeError) as e:
        raise ValueError(f"invalid cron expression {expression!r}: {e}") from e


def _moments(clock_time: datetime) -> tuple[datetime, datetime]:
    """When the clock shows a time first and last; it can also be skipped."""
    return clock_time.replace(fold=0).astimezone(), clock_time.replace(fold=1).astimezone()


def _offset(moment: datetime) -> timedelta:
    return moment.astimezone().utcoffset() or timedelta()


# Fields that a number, a flag or a list of states must fill
_MINIMUM = {
    "initial_delay_seconds": 0,
    "state_rebuild_delay_seconds": 0,
    "retry_delay_seconds": 0,
}
_MINIMUM_COUNT = {"max_retries": 0, "failure_threshold": 1}
_FLAGS = ("skip_if_states_missing", "enabled")
_STATE_LISTS = ("required_states", "forbidden_states")

_FIELD_OF_KEY = {
    "id": "id",
    "name": "name",
    "workflowId": "workflow_id",
    "description": "description",
    "triggerType": "trigger_type",
    "scheduleType": "schedule_type",
    "cronExpression": "cron_expression",
    "startTime": "start_time",
    "endTime": "end_time",
    "intervalSeconds": "interval_seconds",
    "initialDelaySeconds": "initial_delay_seconds",
    "triggerState": "trigger_state",
    "requiredStates": "required_states",
    "forbiddenStates": "forbidden_states",
    "checkMode": "check_mode",
    "stateCheckDelaySeconds": "state_check_delay_seconds",
    "skipIfStatesMissing": "skip_if_states_missing",
    "maxIterations": "max_iterations",
    "timeoutSeconds": "timeout_seconds",
    "enabled": "enabled",
    "priority": "priority",
    "maxRetries": "max_retries",
    "retryDelaySeconds": "retry_delay_seconds",
    "failureThreshold": "failure_threshold",
    "stateRebuildDelaySeconds": "state_rebuild_delay_seconds",
    "projectName": "project_name",
    "createdAt": "created_at",
    "lastModified": "last_modified",
    "lastExecutedAt": "last_executed",
    "nextExecution": "next_execution",
    "tags": "tags",
    "metadata": "metadata",
}
_TIMES = {
    "start_time",
    "end_time",
    "created_at",
    "last_modified",
    "last_executed",
    "next_execution",
}
_KEY_OF_FIELD = {name: key for key, name in _FIELD_OF_KEY.items()}
_ENUMS: dict[str, type[Enum]] = {
    "trigger_type": TriggerType,
    "schedule_type": ScheduleType,
    "check_mode": CheckMode,
}


def _number(name: str, value: Any, minimum: float, above: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < minimum
        or (above and value == minimum)
    ):
        limit = f"above {minimum}" if above else f"of at least {minimum}"
        raise ValueError(f"{_KEY_OF_FIELD[name]} must be a number {limit}, not {value!r}")


def _count(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{_KEY_OF_FIELD[name]} must be a whole number of at least {minimum}, not {value!r}")


@dataclass
class ScheduleConfig:
    """When to run a workflow. Invalid values raise a ValueError.

    Only the setting of its own trigger counts: a cron expression is read for TIME, an
    interval for INTERVAL and a trigger state for STATE. A time without a zone is local.
    """

    id: str
    name: str
    workflow_id: str
    """ID of the workflow to run on this schedule."""

    description: str = ""

    trigger_type: TriggerType = TriggerType.MANUAL
    schedule_type: ScheduleType = ScheduleType.FIXED_RATE

    cron_expression: str | None = None
    """When a TIME schedule runs, in local time (e.g. '0 9 * * *'). A time that comes
    while its last run goes on is left out. See next_cron_time() for the nights in which
    the clock changes."""

    start_time: datetime | None = None
    """No run starts before."""

    end_time: datetime | None = None
    """No run starts from then on. One that is going on finishes."""

    interval_seconds: float | None = None
    """Between two runs of an INTERVAL schedule; schedule_type tells from where."""

    initial_delay_seconds: float = 0
    """Before the first run, from the start of the scheduler or the start time."""

    trigger_state: str | None = None
    """Name or ID of the state that starts a STATE schedule whenever it becomes active,
    also if it is active at the beginning. The active states are looked at between runs,
    after each one and every state_check_delay_seconds."""

    required_states: list[str] = field(default_factory=list)
    """Names or IDs of states that must be active for a run to start. The run itself
    starts in the initial states of its workflow."""

    forbidden_states: list[str] = field(default_factory=list)
    """Names or IDs of states that must not be active for a run to start."""

    check_mode: CheckMode = CheckMode.CHECK_INACTIVE_ONLY

    state_check_delay_seconds: float = 5
    """Until the active states are looked at again: for the trigger state, and while the
    required and forbidden states keep a run waiting."""

    skip_if_states_missing: bool = False
    """Whether a run whose states are not right is left out instead of waiting."""

    max_iterations: int = -1
    """Runs until the schedule is over, without retries. -1 = unlimited. Counts anew when
    the scheduler starts."""

    timeout_seconds: float | None = None
    """Time limit of each run. No action starts after it, and the run has failed."""

    enabled: bool = True

    priority: int = 10
    """Of several schedules that wait to run, the one with the lowest number is next."""

    max_retries: int = 0
    """How often a failed run is repeated."""

    retry_delay_seconds: float = 5
    """Between a failed run and its repetition."""

    failure_threshold: int = 3
    """After so many failures in a row the schedule pauses."""

    state_rebuild_delay_seconds: float = 30
    """Length of that pause."""

    project_name: str = ""

    created_at: datetime = field(default_factory=utc_now)
    last_modified: datetime = field(default_factory=utc_now)
    last_executed: datetime | None = None
    next_execution: datetime | None = None

    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            self._check()
        except ValueError as e:
            raise ValueError(f"schedule {self.id!r}: {e}") from None

    def _check(self) -> None:
        for name in ("id", "name", "workflow_id"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{_KEY_OF_FIELD[name]} must be a text, not {getattr(self, name)!r}")
        for name in _TIMES:
            value = getattr(self, name)
            if value is not None and value.tzinfo is None:
                setattr(self, name, value.astimezone())
        for name, minimum in _MINIMUM.items():
            _number(name, getattr(self, name), minimum)
        _number("state_check_delay_seconds", self.state_check_delay_seconds, 0, above=True)
        for name, minimum in _MINIMUM_COUNT.items():
            _count(name, getattr(self, name), minimum)
        if self.max_iterations != -1:
            _count("max_iterations", self.max_iterations, 1)
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError(f"priority must be a whole number, not {self.priority!r}")
        if self.timeout_seconds is not None:
            _number("timeout_seconds", self.timeout_seconds, 0, above=True)
        for name in _FLAGS:
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{_KEY_OF_FIELD[name]} must be true or false, not {getattr(self, name)!r}")
        for name in _STATE_LISTS:
            states = getattr(self, name)
            if not isinstance(states, list) or not all(isinstance(s, str) for s in states):
                raise ValueError(f"{_KEY_OF_FIELD[name]} must be a list of states, not {states!r}")

        if self.trigger_type is TriggerType.INTERVAL:
            if self.interval_seconds is None:
                raise ValueError("an INTERVAL trigger needs intervalSeconds")
            _number("interval_seconds", self.interval_seconds, 0, above=True)
        elif self.trigger_type is TriggerType.TIME_BASED:
            if not self.cron_expression:
                raise ValueError("a TIME trigger needs cronExpression")
            next_cron_time(self.cron_expression, utc_now())
        elif self.trigger_type is TriggerType.STATE_BASED:
            if not self.trigger_state or not isinstance(self.trigger_state, str):
                raise ValueError("a STATE trigger needs triggerState")

    def states_named(self) -> list[str]:
        """The states, by name or ID, on which it depends when the schedule runs."""
        trigger = [self.trigger_state or ""] if self.trigger_type is TriggerType.STATE_BASED else []
        return [*trigger, *self.required_states, *self.forbidden_states]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        data = {}
        for key, name in _FIELD_OF_KEY.items():
            value = getattr(self, name)
            if isinstance(value, Enum):
                value = value.value
            elif isinstance(value, datetime):
                value = value.isoformat()
            data[key] = value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScheduleConfig":
        """Create from a configuration file's schedule; null means not set.

        Raises:
            ValueError: If a required field is missing or a value is invalid
        """
        data = {key: value for key, value in data.items() if value is not None}
        schedule_id = data.get("id", "")
        for key in ("id", "name", "workflowId"):
            if key not in data:
                raise ValueError(f"schedule {schedule_id!r} has no {key!r}")

        fields = {}
        for key, name in _FIELD_OF_KEY.items():
            if key not in data:
                continue
            value = data[key]
            try:
                if name in _TIMES:
                    if value == "":
                        continue
                    value = datetime.fromisoformat(value)
                elif name in _ENUMS:
                    value = _ENUMS[name](value)
            except (TypeError, ValueError) as e:
                raise ValueError(f"schedule {schedule_id!r}: invalid {key} {value!r}: {e}") from e
            fields[name] = value
        schedule = cls(**fields)

        if schedule.states_named() and (
            schedule.check_mode is CheckMode.CHECK_ALL or data.get("rebuildOnMismatch")
        ):
            logger.warning(
                f"Schedule {schedule_id!r}: checkMode and rebuildOnMismatch have no effect. The "
                "states that the last run left active are read; the screen is not searched"
            )
        if schedule.initial_delay_seconds and schedule.trigger_type is TriggerType.MANUAL:
            logger.warning(
                f"Schedule {schedule_id!r}: initialDelaySeconds has no effect on a MANUAL trigger"
            )
        if unknown := sorted(data.keys() - _FIELD_OF_KEY.keys() - {"rebuildOnMismatch"}):
            logger.warning(f"Schedule {schedule_id!r}: unknown {', '.join(unknown)} has no effect")
        return schedule


@dataclass
class ExecutionRecord:
    """Record of a schedule execution.

    Tracks execution history for monitoring and debugging.
    """

    id: str
    schedule_id: str
    workflow_id: str
    start_time: datetime
    end_time: datetime | None = None
    status: str = "running"
    """running, success, failed, timeout, cancelled or skipped."""

    iteration_count: int = 0
    """Which run of the schedule this is; a retry has the number of its failed run."""

    error_message: str | None = None
    error_details: dict[str, Any] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)

    def duration_seconds(self) -> float | None:
        """Calculate execution duration in seconds."""
        if self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "scheduleId": self.schedule_id,
            "workflowId": self.workflow_id,
            "startTime": self.start_time.isoformat(),
            "endTime": self.end_time.isoformat() if self.end_time else None,
            "status": self.status,
            "iterationCount": self.iteration_count,
            "errorMessage": self.error_message,
            "errorDetails": self.error_details,
            "results": self.results,
            "durationSeconds": self.duration_seconds(),
        }
