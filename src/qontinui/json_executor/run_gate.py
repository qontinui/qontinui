"""Lets one workflow at a time run on a runner."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_enclosing_runs: ContextVar[tuple[threading.Event, ...]] = ContextVar(
    "enclosing_runs", default=()
)
"""The stop events of the runs that the current code is part of."""


class RunGate:
    """Keeps the runs of one runner, and changes of its configuration, apart."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._stop: threading.Event | None = None
        """Of the run in progress. Each run has its own, so none undoes a stop."""
        self._closed = False
        self._at_end: Callable[[], None] | None = None

    @contextmanager
    def run(self, stop: threading.Event | None = None) -> Iterator[threading.Event]:
        """Run a workflow in the body of the with statement.

        Waits for a run that was asked to stop.

        Args:
            stop: The event that asks this run to stop, by default a new one

        Yields:
            The event that asks this run to stop

        Raises:
            RuntimeError: If another run goes on, or the configuration is changing
        """
        with self._changed:
            if self._is_inside():
                raise RuntimeError(
                    "this runner is running the workflow that asks for another; "
                    "RUN_WORKFLOW runs one inside it"
                )
            while self._stop is not None or self._closed:
                if self._closed:
                    raise RuntimeError("the configuration is being unloaded")
                if self._stop is not None and not self._stop.is_set():
                    raise RuntimeError("another workflow is running on this runner")
                self._changed.wait()
            stop = self._stop = stop or threading.Event()
        token = _enclosing_runs.set((*_enclosing_runs.get(), stop))
        try:
            yield stop
        finally:
            _enclosing_runs.reset(token)
            self._end_run()

    def _end_run(self) -> None:
        with self._changed:
            at_end, self._at_end = self._at_end, None
            # Nobody may wait for this run while at_end may wait for them
            self._closed = at_end is not None
            self._changed.notify_all()
        try:
            if at_end:
                at_end()
        finally:
            with self._changed:
                self._stop = None
                self._closed = False
                self._changed.notify_all()

    def stop(self) -> bool:
        """Ask the run in progress to stop, and tell whether there is one."""
        with self._changed:
            if self._stop is None:
                return False
            self._stop.set()
            return True

    def _is_inside(self) -> bool:
        """Whether the caller is part of the run in progress."""
        return self._stop is not None and self._stop in _enclosing_runs.get()

    def when_stopped(self, function: Callable[[], None]) -> None:
        """Stop the run in progress and call a function once no workflow runs.

        That is before this returns, except from inside the run, which cannot wait
        for its own end.
        """
        with self._changed:
            if self._is_inside():
                assert self._stop is not None
                self._stop.set()
                self._at_end = function
                return
        with self.closed():
            function()

    @contextmanager
    def closed(self) -> Iterator[None]:
        """Stop the run in progress, wait for its end and keep others out.

        Raises:
            RuntimeError: From inside the run, which would wait for itself
        """
        with self._changed:
            if self._is_inside():
                raise RuntimeError("a run cannot wait for its own end")
            while self._stop is not None or self._closed:
                if self._stop is not None:
                    self._stop.set()
                self._changed.wait()
            self._closed = True
        try:
            yield
        finally:
            with self._changed:
                self._closed = False
                self._changed.notify_all()
