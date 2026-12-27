"""Lets one workflow at a time run on a runner."""

import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

logger = logging.getLogger(__name__)

STOP_PATIENCE = 30.0
"""Seconds that a stopped run gets for its last action before others give up."""

_LOOK_AGAIN = 0.2
"""Seconds after which a waiting thread looks for a stop that came from outside."""

_enclosing_turns: ContextVar[tuple[threading.Event, ...]] = ContextVar(
    "_enclosing_turns", default=()
)
"""The stop events of the turns that this code is part of, on any thread."""


def is_part_of(stop: threading.Event) -> bool:
    """Whether the caller is part of the turn that this event ends."""
    return stop in _enclosing_turns.get()


class StuckRunError(RuntimeError):
    """A run was stopped, but its last action does not end."""


@dataclass(eq=False)
class _Turn:
    """Somebody has the runner."""

    stop: threading.Event
    is_running: bool = False
    """Whether a workflow runs, or the owner only looks whether one can."""

    stopped_at: float | None = None
    """Monotonic time at which somebody first noticed the stop."""


class RunGate:
    """Gives the runner to one workflow at a time, and tells it when to stop.

    A run is refused while another one goes on, since its caller can decide what to do
    about that. A schedule has nobody to ask, so it waits for its turn instead.
    """

    def __init__(self, patience: float = STOP_PATIENCE) -> None:
        """Initialize the gate.

        Args:
            patience: Seconds that a stopped run gets for its last action
        """
        self.changed = threading.Condition()
        """Guards the attributes, and wakes every waiting thread."""

        self.patience = patience
        self._turn: _Turn | None = None
        self._waiting_runs: list[threading.Event] = []
        self._retries: set[threading.Event] = set()
        self._closers = 0
        self._is_closed = False
        self._at_end: Callable[[], None] | None = None

    @contextmanager
    def run(self, stop: threading.Event | None = None) -> Iterator[threading.Event]:
        """Run a workflow in the body of the with statement.

        Waits for a run that was asked to stop.

        Args:
            stop: The event that asks this run to stop, by default a new one. With the
                event of a turn() the workflow runs in that turn

        Yields:
            The event that asks this run to stop

        Raises:
            StuckRunError: If the stopped run does not end
            RuntimeError: If another run goes on, this one was stopped before it began,
                or the configuration is changing
        """
        stop = stop or threading.Event()
        if self._is_turn_of_caller(stop):
            with self._running():
                yield stop
            return
        with self.changed:
            if self.is_inside():
                raise RuntimeError(
                    "this runner is running the workflow that asks for another; "
                    "RUN_WORKFLOW runs one inside it"
                )
            self._waiting_runs.append(stop)
            try:
                while self._turn or self._closers:
                    self._require_not_stopped(stop)
                    if self._closers:
                        raise RuntimeError("the configuration is being unloaded")
                    self._require_not_stuck()
                    if (
                        self._turn
                        and self._turn.is_running
                        and not self._turn.stop.is_set()
                    ):
                        raise RuntimeError("another workflow is running on this runner")
                    self.changed.wait(_LOOK_AGAIN)
                self._require_not_stopped(stop)
                turn = self._turn = _Turn(stop)
            finally:
                self._waiting_runs.remove(stop)
        with self._owning(turn), self._running():
            yield stop

    @contextmanager
    def turn(
        self, stop: threading.Event, is_next: Callable[[], bool] = lambda: True
    ) -> Iterator[bool]:
        """Have the runner for the body, which can run workflows with the same event.

        Waits as long as other runs go on.

        Args:
            stop: Ends the wait, and a run in the body
            is_next: Whether nobody else who waits goes first

        Yields:
            False if this was stopped before, and the body does not have the runner

        Raises:
            StuckRunError: If the run before was stopped and does not end
        """
        turn = None
        with self.changed:
            while (
                self._turn or self._closers or self._waiting_runs or not is_next()
            ) and not stop.is_set():
                self._require_not_stuck()
                self.changed.wait(_LOOK_AGAIN)
            if not stop.is_set():
                turn = self._turn = _Turn(stop)
        if turn is None:
            yield False
            return
        with self._owning(turn):
            yield True

    def _is_turn_of_caller(self, stop: threading.Event) -> bool:
        with self.changed:
            turn = self._turn
            if turn is None or turn.stop is not stop or turn.is_running:
                return False
            return self.is_inside()

    @contextmanager
    def _running(self) -> Iterator[None]:
        turn = self._turn
        assert turn is not None
        turn.is_running = True
        try:
            yield
        finally:
            turn.is_running = False

    @contextmanager
    def _owning(self, turn: _Turn) -> Iterator[None]:
        token = _enclosing_turns.set((*_enclosing_turns.get(), turn.stop))
        try:
            yield
        finally:
            _enclosing_turns.reset(token)
            self._end_turn()

    def _end_turn(self) -> None:
        with self.changed:
            at_end, self._at_end = self._at_end, None
            # Nobody may wait for this turn while at_end may wait for them
            self._closers += at_end is not None
            self.changed.notify_all()
        try:
            if at_end:
                at_end()
        finally:
            with self.changed:
                self._turn = None
                self._closers -= at_end is not None
                self.changed.notify_all()

    def _require_not_stopped(self, stop: threading.Event) -> None:
        if stop.is_set():
            raise RuntimeError("it was stopped before it began")

    def _require_not_stuck(self) -> None:
        """Give up on a turn that was stopped long ago."""
        turn = self._turn
        if turn is None or not turn.stop.is_set():
            return
        now = time.monotonic()
        if turn.stopped_at is None:
            turn.stopped_at = now
        if now - turn.stopped_at >= self.patience:
            raise StuckRunError(
                "the workflow before was stopped, but its last action has not ended "
                f"within {self.patience:g} seconds"
            )

    def stop(self) -> bool:
        """Ask the run in progress to stop, and those that wait not to begin.

        Returns:
            Whether there is any
        """
        with self.changed:
            stops = [*self._waiting_runs, *self._retries]
            if self._turn and self._turn.is_running:
                stops.append(self._turn.stop)
            for stop in stops:
                stop.set()
            self.changed.notify_all()
            return bool(stops)

    def expect_retry(self, stop: threading.Event) -> None:
        """Let stop() set this event too, until forget_retry()."""
        with self.changed:
            self._retries.add(stop)

    def forget_retry(self, stop: threading.Event) -> None:
        with self.changed:
            self._retries.discard(stop)

    def is_inside(self) -> bool:
        """Whether the caller is part of the current turn."""
        with self.changed:
            return self._turn is not None and is_part_of(self._turn.stop)

    def when_stopped(self, function: Callable[[], None]) -> None:
        """Stop the run in progress and call a function once no workflow runs.

        That is before this returns, except from inside the run, which cannot wait for
        its own end, and when the run does not end. The function is then called at the
        end of the run.
        """
        with self.changed:
            if self._turn and (self.is_inside() or self._at_end):
                self._turn.stop.set()
                self._at_end = self._at_end or function
                return
        try:
            with self.closed():
                function()
        except StuckRunError as e:
            with self.changed:
                if self._turn:
                    logger.warning(f"Cleaning up only when the run ends: {e}")
                    self._at_end = function
                    return
            self.when_stopped(function)

    @contextmanager
    def closed(self) -> Iterator[None]:
        """Stop the run in progress, wait for its end and keep others out.

        Raises:
            StuckRunError: If the run does not end
            RuntimeError: From inside the run, which would wait for itself
        """
        with self.changed:
            if self.is_inside():
                raise RuntimeError("a run cannot wait for its own end")
            self._closers += 1
            self.changed.notify_all()
        try:
            with self.changed:
                while self._turn or self._is_closed:
                    if self._turn:
                        self._turn.stop.set()
                        self._require_not_stuck()
                    self.changed.wait(_LOOK_AGAIN)
                self._is_closed = True
            try:
                yield
            finally:
                with self.changed:
                    self._is_closed = False
        finally:
            with self.changed:
                self._closers -= 1
                self.changed.notify_all()
