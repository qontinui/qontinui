"""Turns simulation, or windows of our own, on or off for a whole run.

Waits and commands, input, and image finding each read a switch of their own, and a
run with only some of them on is neither simulated nor real. The switches belong to
the whole process, so its users are counted: simulation lasts until the last of them
is done, whatever order they end in.
"""

import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, redirect_stdout
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Any


@dataclass(frozen=True)
class _Settings:
    """What the switches are set to."""

    mode: Any  # ExecutionModeConfig
    mock: bool
    headless: bool
    finds_mocked: bool

    @classmethod
    def current(cls) -> "_Settings":
        from ..mock import MockModeManager
        from .execution_mode import get_execution_mode
        from .framework_settings import get_settings

        core = get_settings().core
        return cls(
            get_execution_mode(),
            core.mock,
            core.headless,
            MockModeManager.is_mock_mode(),
        )

    def simulates(self) -> bool:
        """Whether any of the switches keeps actions off the real machine."""
        from .execution_mode import MockMode

        return self.mode.mode is MockMode.MOCK or self.mock or self.finds_mocked

    def apply(self) -> None:
        from ..mock import MockModeManager
        from .execution_mode import set_execution_mode
        from .framework_settings import get_settings

        core = get_settings().core
        set_execution_mode(self.mode)
        core.mock, core.headless = self.mock, self.headless
        MockModeManager.set_mock_mode(self.finds_mocked)


class _Use(Enum):
    """What somebody uses the switches for."""

    SIMULATE_PROCESS = auto()
    SIMULATE_CONFIGURATION = auto()
    HEADLESS = auto()


def _nothing() -> None:
    """Ends a use that needs no end."""


class _Users:
    """Counts who needs simulation or headless mode, and sets the switches."""

    def __init__(self) -> None:
        # Reentrant, since a runner that is garbage-collected in here leaves too
        self._lock = threading.RLock()
        self._uses: Counter[_Use] = Counter()
        self._real_runs = 0
        self._setting = False
        self._before: _Settings | None = None
        """The settings without any user, while there is one."""

    def enter(self, use: _Use) -> Callable[[], None]:
        with self._lock:
            if self._real_runs and use is not _Use.HEADLESS:
                raise RuntimeError(
                    "a workflow is running on the real machine, and simulation would "
                    "take over its remaining actions"
                )
            self._uses[use] += 1
            self._set_switches()
        entered = True

        def leave() -> None:
            nonlocal entered
            with self._lock:
                if entered:
                    entered = False
                    self._uses[use] -= 1
                    self._set_switches()

        return leave

    @contextmanager
    def real_run(self) -> Iterator[None]:
        with self._lock:
            with redirect_stdout(sys.stderr):
                set_outside = (self._before or _Settings.current()).simulates()
            if self._uses[_Use.SIMULATE_PROCESS]:
                # Its later actions are simulated too, even if the others leave
                leave = self.enter(_Use.SIMULATE_PROCESS)
            elif set_outside:
                leave = _nothing
            elif self._uses[_Use.SIMULATE_CONFIGURATION]:
                raise RuntimeError(
                    'another loaded configuration has the execution mode "mock", which '
                    "would simulate this run too; clean up its runner first"
                )
            else:
                leave = self._leave_real_run
                self._real_runs += 1
        try:
            yield
        finally:
            leave()

    def _leave_real_run(self) -> None:
        with self._lock:
            self._real_runs -= 1

    def _set_switches(self) -> None:
        if self._setting:
            return  # Somebody leaves while they are set below, which goes on
        self._setting = True
        try:
            # Importing the drivers can print, as calling them does
            with redirect_stdout(sys.stderr):
                before = self._before = self._before or _Settings.current()
                applied = None
                while applied != (uses := dict(self._uses)):
                    self._wanted(before).apply()
                    applied = uses
        finally:
            self._setting = False
            if not self._uses.total():
                self._before = None

    def _wanted(self, before: _Settings) -> _Settings:
        from .execution_mode import ExecutionModeConfig, MockMode

        if self._uses[_Use.SIMULATE_PROCESS] or self._uses[_Use.SIMULATE_CONFIGURATION]:
            mock = ExecutionModeConfig(mode=MockMode.MOCK)
            return _Settings(mock, mock=True, headless=True, finds_mocked=True)
        return replace(
            before, headless=before.headless or self._uses[_Use.HEADLESS] > 0
        )


_users = _Users()


def use_mock_mode(for_configuration: bool = False) -> Callable[[], None]:
    """Keep every action off the real screen, mouse, keyboard and shell.

    Args:
        for_configuration: Whether only one configuration asks for this. Runs of
            others are then refused, instead of being simulated without notice.

    Returns:
        Ends this use. The switches go back when nobody uses them any more.

    Raises:
        RuntimeError: If a run is under way on the real machine
    """
    return _users.enter(
        _Use.SIMULATE_CONFIGURATION if for_configuration else _Use.SIMULATE_PROCESS
    )


def use_headless_mode() -> Callable[[], None]:
    """Open no windows of our own.

    Returns:
        Ends this use. The switch goes back when nobody uses it any more.
    """
    return _users.enter(_Use.HEADLESS)


def real_run() -> AbstractContextManager[None]:
    """Run a workflow whose configuration does not ask for simulation.

    It may still be simulated, if the whole process is.

    Raises:
        RuntimeError: If only another configuration keeps simulation on
    """
    return _users.real_run()


def is_mock_mode_requested() -> bool:
    """Whether any of the switches that use_mock_mode sets is on already.

    They read the environment in different ways.
    """
    with redirect_stdout(sys.stderr):
        return _Settings.current().simulates()
