"""Runs the workflows of a configuration by its schedules."""

import atexit
import itertools
import logging
import threading
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from ..execution.run_gate import RunGate, StuckRunError, is_part_of
from .schedule_config import (
    ExecutionRecord,
    ScheduleConfig,
    ScheduleType,
    TriggerType,
    next_cron_time,
)

logger = logging.getLogger(__name__)

_LONGEST_NAP = 60.0
"""Seconds after which a waiting schedule looks at the clock again, which may be set."""

_HISTORY_LENGTH = 1000


@dataclass(eq=False)
class _Entry:
    """A registered schedule and what happened to it since it was last started."""

    schedule: ScheduleConfig
    iterations: int = 0
    failures: int = 0
    """Failed runs since the last success or pause."""

    not_before: float = 0.0
    """Monotonic time before which it does not run, after too many failures."""

    trigger_was_active: bool = False
    triggered: bool = False


@dataclass(eq=False)
class _Activity:
    """A thread that runs a schedule: its repetition, or one manual execution."""

    entry: _Entry
    stopped: bool = False
    stop: threading.Event = field(default_factory=threading.Event)
    """Ends what it does now: a run with its retries, or a look at the states."""

    thread: threading.Thread = field(init=False)

    @property
    def is_halted(self) -> bool:
        return self.stopped or self.stop.is_set()


class SchedulerExecutor:
    """Runs workflows when their schedules say so, one at a time.

    Schedules run by themselves between start() and stop(). Each has a thread of its
    own, but all share one runner, mouse and keyboard: when several are due, the one
    with the lowest priority number runs first. They also wait for a workflow that
    somebody else runs on the runner.
    """

    def __init__(
        self,
        runner: Any,
        active_states: Callable[[], Collection[str]] = tuple,
        schedules: Collection[ScheduleConfig] = (),
        gate: RunGate | None = None,
    ) -> None:
        """Initialize the scheduler executor.

        Args:
            runner: JSONRunner that runs the workflows
            active_states: Tells the names and IDs of the active states, with which
                the states that the schedules name are compared
            schedules: Initial schedules to register
            gate: Lets one workflow at a time run on the runner. Without one, only the
                schedules take turns
        """
        self.runner = runner
        self._active_states = active_states
        self._entries: dict[str, _Entry] = {}
        self._activities: list[_Activity] = []
        self._history: deque[ExecutionRecord] = deque(maxlen=_HISTORY_LENGTH)
        self._counts: Counter[str] = Counter()
        self._running = False
        self._is_shut_down = False

        self._gate = gate or RunGate()
        self._changed = self._gate.changed
        """Guards the attributes, and wakes every waiting thread."""

        self._waiting: list[tuple[int, int]] = []
        """Priority and arrival of each activity that waits for its turn to run."""

        self._arrivals = itertools.count()

        for schedule in schedules:
            self.register_schedule(schedule)

    def register_schedule(self, schedule: ScheduleConfig) -> None:
        """Add a schedule, in place of one with the same ID.

        It starts with start(), or now if that was called.
        """
        with self._changed:
            self._stop_activities(schedule.id)
            self._entries[schedule.id] = _Entry(schedule)
            if self._running:
                self._start_schedule(schedule.id)

    def unregister_schedule(self, schedule_id: str) -> None:
        """Remove a schedule and stop it, also the workflow that it is running."""
        with self._changed:
            self._stop_activities(schedule_id)
            self._entries.pop(schedule_id, None)

    def enable_schedule(self, schedule_id: str) -> None:
        """Let a disabled schedule run again; it starts over."""
        with self._changed:
            entry = self._entries.get(schedule_id)
            if entry is None:
                logger.error(f"Schedule not found: {schedule_id}")
            elif not entry.schedule.enabled:
                entry.schedule.enabled = True
                self.register_schedule(entry.schedule)

    def disable_schedule(self, schedule_id: str) -> None:
        """Stop a schedule, also the workflow that it is running, but keep it."""
        with self._changed:
            entry = self._entries.get(schedule_id)
            if entry is None:
                logger.error(f"Schedule not found: {schedule_id}")
                return
            entry.schedule.enabled = False
            self._stop_activities(schedule_id)

    def execute_schedule(self, schedule_id: str) -> bool:
        """Run a schedule once now, in the background.

        Its state conditions, limits and retries hold for this run too.

        Returns:
            False if it may not run: it is unknown, disabled, outside its start and
            end time, or has had all its iterations
        """
        with self._changed:
            entry = self._entries.get(schedule_id)
            refused: str | None
            if entry is None:
                refused = "it is unknown"
            elif self._is_shut_down:
                refused = "the scheduler was shut down"
            elif not entry.schedule.enabled:
                refused = "it is disabled"
            elif entry.schedule.start_time and _seconds_until(entry.schedule.start_time) > 0:
                refused = f"it starts at {entry.schedule.start_time}"
            else:
                refused = self._why_over(entry)
            if entry is None or refused:
                logger.warning(f"Schedule {schedule_id} does not run: {refused}")
                return False
            self._begin(entry, self._run_occurrence)
            return True

    def start(self) -> None:
        """Let the enabled schedules run by themselves, each from its beginning."""
        with self._changed:
            if self._is_shut_down:
                raise RuntimeError("The scheduler was shut down")
            if self._running:
                logger.warning("The scheduler is already running")
                return
            self._running = True
            atexit.register(self.shutdown)
            for schedule_id, entry in self._entries.items():
                self._entries[schedule_id] = _Entry(entry.schedule)
                self._start_schedule(schedule_id)

    def stop(self) -> None:
        """End every schedule, and the running workflow before its next action.

        A workflow that waits for its turn, its time or a retry does not run any more.
        """
        with self._changed:
            self._running = False
            self._stop_activities()
        atexit.unregister(self.shutdown)

    def shutdown(self) -> None:
        """Stop for good, and wait until the running action has finished.

        Does not wait for the run that this is called from, or for an action that does
        not end.
        """
        with self._changed:
            self._is_shut_down = True
            others = [
                activity.thread
                for activity in self._activities
                if activity.thread is not threading.current_thread()
                and not is_part_of(activity.stop)
            ]
        self.stop()
        end = time.monotonic() + self._gate.patience
        for thread in others:
            thread.join(max(0.0, end - time.monotonic()))
            if thread.is_alive():
                logger.warning(
                    f"{thread.name} was stopped, but its last action has not ended within "
                    f"{self._gate.patience:g} seconds"
                )

    def get_schedule(self, schedule_id: str) -> ScheduleConfig | None:
        """Get a schedule by ID, or None if it is unknown."""
        with self._changed:
            entry = self._entries.get(schedule_id)
            return entry.schedule if entry else None

    def get_all_schedules(self) -> list[ScheduleConfig]:
        """Get all registered schedules, also the disabled ones."""
        with self._changed:
            return [entry.schedule for entry in self._entries.values()]

    def get_execution_history(self, schedule_id: str | None = None) -> list[ExecutionRecord]:
        """Get the latest runs, oldest first, of one schedule or of all."""
        with self._changed:
            return [r for r in self._history if schedule_id in (None, r.schedule_id)]

    def get_statistics(self) -> dict[str, Any]:
        """Count the schedules, and the runs that have ended."""
        with self._changed:
            enabled = sum(e.schedule.enabled for e in self._entries.values())
            return {
                "executor_running": self._running,
                "total_schedules": len(self._entries),
                "enabled_schedules": enabled,
                "disabled_schedules": len(self._entries) - enabled,
                "total_executions": sum(self._counts.values()),
                "successful_executions": self._counts["success"],
                "failed_executions": self._counts["failed"] + self._counts["timeout"],
                "cancelled_executions": self._counts["cancelled"],
                "skipped_executions": self._counts["skipped"],
            }

    # Threads

    def _start_schedule(self, schedule_id: str) -> None:
        entry = self._entries[schedule_id]
        repetition = {
            TriggerType.INTERVAL: self._repeat_by_interval,
            TriggerType.TIME_BASED: self._repeat_by_cron,
            TriggerType.STATE_BASED: self._repeat_by_state,
        }.get(entry.schedule.trigger_type)
        if entry.schedule.enabled and repetition:
            self._begin(entry, repetition)

    def _begin(self, entry: _Entry, work: Callable[[_Activity], None]) -> None:
        activity = _Activity(entry)

        def run() -> None:
            try:
                work(activity)
            except Exception:
                logger.exception(f"Schedule {entry.schedule.id} ended with an error")
            finally:
                with self._changed:
                    self._activities.remove(activity)

        activity.thread = threading.Thread(
            target=run, name=f"schedule-{entry.schedule.id}", daemon=True
        )
        self._activities.append(activity)
        activity.thread.start()

    def _stop_activities(self, schedule_id: str | None = None) -> None:
        """Stop those of one schedule, or all."""
        for activity in self._activities:
            if schedule_id in (None, activity.entry.schedule.id):
                activity.stopped = True
                activity.stop.set()
        self._changed.notify_all()

    def _wait(
        self,
        activity: _Activity,
        seconds_left: Callable[[], float],
        until: Callable[[], bool],
    ) -> bool:
        """Wait for a time or a condition; False if the activity was stopped."""
        with self._changed:
            while not activity.is_halted:
                left = seconds_left()
                if left <= 0 or until():
                    return True
                self._changed.wait(min(left, _LONGEST_NAP))
            return False

    def _sleep(
        self,
        activity: _Activity,
        seconds: float,
        until: Callable[[], bool] = lambda: False,
    ) -> bool:
        end = time.monotonic() + seconds
        return self._wait(activity, lambda: end - time.monotonic(), until)

    def _sleep_until(self, activity: _Activity, moment: datetime) -> bool:
        return self._wait(activity, lambda: _seconds_until(moment), lambda: False)

    @contextmanager
    def _turn(self, activity: _Activity) -> Iterator[bool]:
        """Have the runner for the body, which gets False if the activity was stopped.

        Raises:
            StuckRunError: If the run before was stopped and does not end
        """
        ticket = (activity.entry.schedule.priority, next(self._arrivals))
        with self._changed:
            self._waiting.append(ticket)
        try:
            with self._gate.turn(activity.stop, lambda: min(self._waiting) == ticket) as has_turn:
                with self._changed:
                    self._waiting.remove(ticket)
                yield has_turn
        finally:
            with self._changed:
                if ticket in self._waiting:
                    self._waiting.remove(ticket)
                self._changed.notify_all()

    # Triggers

    def _repeat_by_interval(self, activity: _Activity) -> None:
        entry = activity.entry
        schedule = entry.schedule
        assert schedule.interval_seconds is not None
        if not self._wait_for_beginning(activity):
            return
        due = time.monotonic()
        while not self._why_over(entry):
            self._run_occurrence(activity)
            now = time.monotonic()
            if schedule.schedule_type is ScheduleType.FIXED_DELAY:
                due = now
            due = max(due + schedule.interval_seconds, now)
            if not self._sleep(activity, due - now):
                return

    def _repeat_by_cron(self, activity: _Activity) -> None:
        entry = activity.entry
        schedule = entry.schedule
        assert schedule.cron_expression is not None
        after = datetime.now().astimezone() + timedelta(seconds=schedule.initial_delay_seconds)
        if schedule.start_time:
            # The start time itself may be a time of the expression
            after = max(after, schedule.start_time - timedelta(milliseconds=1))
        while not self._why_over(entry):
            due = next_cron_time(schedule.cron_expression, after)
            if schedule.end_time and due >= schedule.end_time:
                schedule.next_execution = None
                return
            schedule.next_execution = due
            if not self._sleep_until(activity, due):
                return
            self._run_occurrence(activity)
            after = datetime.now().astimezone()

    def _repeat_by_state(self, activity: _Activity) -> None:
        entry = activity.entry
        if not self._wait_for_beginning(activity):
            return
        # What happened before the beginning does not count
        entry.triggered = entry.trigger_was_active = False
        while not self._why_over(entry):
            try:
                with self._turn(activity) as has_turn:
                    if not has_turn:
                        return
                    self._look_at_triggers()
            except StuckRunError as e:
                logger.warning(f"Schedule {entry.schedule.id} cannot see its state: {e}")
            if entry.triggered:
                entry.triggered = False
                self._run_occurrence(activity)
                continue
            if not self._sleep(
                activity,
                entry.schedule.state_check_delay_seconds,
                until=lambda: entry.triggered,
            ):
                return

    def _wait_for_beginning(self, activity: _Activity) -> bool:
        schedule = activity.entry.schedule
        if schedule.start_time and not self._sleep_until(activity, schedule.start_time):
            return False
        return self._sleep(activity, schedule.initial_delay_seconds)

    def _look_at_triggers(self) -> None:
        """Note which trigger states became active. Only the owner of the turn calls it."""
        active = self._active_states()
        with self._changed:
            for entry in self._entries.values():
                is_active = entry.schedule.trigger_state in active
                if is_active and not entry.trigger_was_active:
                    entry.triggered = True
                entry.trigger_was_active = is_active
            self._changed.notify_all()

    # Runs

    def _why_over(self, entry: _Entry, is_retry: bool = False) -> str | None:
        """Why the schedule does not run any more, or None if it does.

        A retry belongs to an iteration that has begun, so their number may be reached.
        """
        schedule = entry.schedule
        if schedule.end_time and _seconds_until(schedule.end_time) <= 0:
            return f"it ended at {schedule.end_time}"
        if not is_retry and 0 <= schedule.max_iterations <= entry.iterations:
            return f"it had its {schedule.max_iterations} iterations"
        return None

    def _run_occurrence(self, activity: _Activity) -> None:
        """Run the workflow, and again after a failure as often as the schedule says."""
        schedule = activity.entry.schedule
        try:
            for attempt in range(1 + schedule.max_retries):
                if attempt and not self._sleep(activity, schedule.retry_delay_seconds):
                    return
                if self._run_when_allowed(activity, attempt) not in ("failed", "timeout"):
                    return
        finally:
            with self._changed:
                self._gate.forget_retry(activity.stop)
                # A stop of the runner ended only this run
                if not activity.stopped:
                    activity.stop = threading.Event()

    def _run_when_allowed(self, activity: _Activity, attempt: int) -> str | None:
        """Wait for the turn and the states, then run.

        Returns:
            Status of the run, or None if the schedule was over before
        """
        try:
            return self._run_in_turn(activity, attempt)
        except StuckRunError as e:
            entry = activity.entry
            with self._changed:
                entry.iterations += attempt == 0
                self._note_retry(activity, attempt)
            record = self._record(entry.schedule, "running", entry.iterations)
            self._finish(entry, record, "failed", str(e))
            return "failed"

    def _note_retry(self, activity: _Activity, attempt: int) -> None:
        """Let a stop of the runner reach the retry too, if a failure has one."""
        if attempt < activity.entry.schedule.max_retries:
            self._gate.expect_retry(activity.stop)
        else:
            self._gate.forget_retry(activity.stop)

    def _run_in_turn(self, activity: _Activity, attempt: int) -> str | None:
        entry = activity.entry
        schedule = entry.schedule
        said = None
        if not self._sleep(activity, entry.not_before - time.monotonic()):
            return None
        while True:
            with self._turn(activity) as has_turn:
                if not has_turn:
                    return None
                if self._why_over(entry, is_retry=attempt > 0):
                    return None
                unmet = self._unmet_condition(schedule)
                if unmet is None:
                    return self._run(activity, attempt)
                if schedule.skip_if_states_missing:
                    record = self._record(schedule, "skipped", entry.iterations)
                    record.end_time = record.start_time
                    record.error_message = unmet
                    self._counts["skipped"] += 1
                    logger.info(f"Schedule {schedule.id} skips a run: {unmet}")
                    return "skipped"
            if unmet != said:
                logger.warning(f"Schedule {schedule.id} waits: {unmet}")
                said = unmet
            if not self._sleep(activity, schedule.state_check_delay_seconds):
                return None

    def _unmet_condition(self, schedule: ScheduleConfig) -> str | None:
        active = self._active_states()
        if missing := [s for s in schedule.required_states if s not in active]:
            return f"required states are not active: {', '.join(missing)}"
        if present := [s for s in schedule.forbidden_states if s in active]:
            return f"forbidden states are active: {', '.join(present)}"
        return None

    def _record(self, schedule: ScheduleConfig, status: str, iteration: int) -> ExecutionRecord:
        record = ExecutionRecord(
            id=str(uuid.uuid4()),
            schedule_id=schedule.id,
            workflow_id=schedule.workflow_id,
            start_time=datetime.now().astimezone(),
            status=status,
            iteration_count=iteration,
        )
        with self._changed:
            self._history.append(record)
        return record

    def _run(self, activity: _Activity, attempt: int) -> str | None:
        """Run the workflow once. Only the owner of the turn calls it."""
        entry = activity.entry
        schedule = entry.schedule
        with self._changed:
            if activity.is_halted:
                return None
            if attempt == 0:
                entry.iterations += 1
            self._note_retry(activity, attempt)
        logger.info(f"Schedule {schedule.id} runs workflow {schedule.workflow_id}")
        record = self._record(schedule, "running", entry.iterations)
        began = time.monotonic()
        succeeded = False
        error = f"workflow {schedule.workflow_id} failed"
        try:
            succeeded = bool(
                self.runner.run(
                    schedule.workflow_id, timeout=schedule.timeout_seconds, stop=activity.stop
                )
            )
        except Exception as e:
            logger.exception(f"Schedule {schedule.id}: {error}")
            error = str(e) or type(e).__name__

        limit = schedule.timeout_seconds
        in_time = limit is None or time.monotonic() - began < limit
        if succeeded and in_time:
            status = "success"
        elif activity.stop.is_set():
            status, error = "cancelled", "a stop was requested"
        elif not in_time:
            status, error = "timeout", f"it took longer than {limit} seconds"
        else:
            status = "failed"

        self._finish(entry, record, status, error)
        self._look_at_triggers()
        return status

    def _finish(self, entry: _Entry, record: ExecutionRecord, status: str, error: str) -> None:
        """Note how a run ended, and pause the schedule after too many failures."""
        schedule = entry.schedule
        with self._changed:
            schedule.last_executed = record.end_time = datetime.now().astimezone()
            record.status = status
            record.error_message = None if status == "success" else error
            self._counts[status] += 1
            if status == "success":
                entry.failures = 0
            elif status != "cancelled":
                entry.failures += 1
                if entry.failures >= schedule.failure_threshold:
                    entry.failures = 0
                    entry.not_before = time.monotonic() + schedule.state_rebuild_delay_seconds
                    logger.warning(
                        f"Schedule {schedule.id} failed {schedule.failure_threshold} times in a "
                        f"row and pauses for {schedule.state_rebuild_delay_seconds} seconds"
                    )


def _seconds_until(moment: datetime) -> float:
    return moment.timestamp() - time.time()
