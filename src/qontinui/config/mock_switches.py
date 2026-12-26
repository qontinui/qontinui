"""Turns simulation, or windows of our own, on or off for a whole run.

Waits and commands, input, and image finding each read a switch of their own, and a
run with only some of them on is neither simulated nor real.
"""

import sys
from collections.abc import Callable
from contextlib import redirect_stdout


def use_mock_mode() -> Callable[[], None]:
    """Keep every action off the real screen, mouse, keyboard and shell.

    Returns:
        Puts the switches back as they were
    """
    # Importing the drivers can print, as calling them does
    with redirect_stdout(sys.stderr):
        from ..mock import MockModeManager
        from .execution_mode import (
            ExecutionModeConfig,
            MockMode,
            get_execution_mode,
            set_execution_mode,
        )
        from .framework_settings import get_settings

        core = get_settings().core
        mode, mock, headless = get_execution_mode(), core.mock, core.headless
        finds_were_mocked = MockModeManager.is_mock_mode()

        set_execution_mode(ExecutionModeConfig(mode=MockMode.MOCK))
        core.mock = core.headless = True
        MockModeManager.set_mock_mode(True)

    def restore() -> None:
        with redirect_stdout(sys.stderr):
            set_execution_mode(mode)
            core.mock, core.headless = mock, headless
            MockModeManager.set_mock_mode(finds_were_mocked)

    return restore


def use_headless_mode() -> Callable[[], None]:
    """Open no windows of our own.

    Returns:
        Puts the switch back as it was
    """
    from .framework_settings import get_settings

    core = get_settings().core
    before = core.headless
    core.headless = True

    def restore() -> None:
        core.headless = before

    return restore


def is_mock_mode_requested() -> bool:
    """Whether any of the switches that use_mock_mode sets is on already.

    They read the environment in different ways.
    """
    with redirect_stdout(sys.stderr):
        from ..mock import MockModeManager
        from .execution_mode import MockMode, get_execution_mode
        from .framework_settings import get_settings

        return (
            get_execution_mode().mode is MockMode.MOCK
            or get_settings().core.mock
            or MockModeManager.is_mock_mode()
        )
