"""Tests for the time limit of the SHELL and SHELL_SCRIPT actions.

The commands are real processes that sleep far longer than any test waits, so a
process that is gone was ended by the action.
"""

import contextlib
import locale
import subprocess
import sys
import time
from unittest.mock import MagicMock

import psutil
import pytest

from qontinui.action_executors.shell import ShellActionExecutor
from qontinui.config.models.shell_actions import (
    ShellActionConfig,
    ShellScriptActionConfig,
)
from qontinui.util.process_tree import run_command

SLEEP = 300
# Only so that a defect fails a test and does not hang it
PATIENCE = 60

# Starts a child that inherits the output, writes its pid, and sleeps with it
WITH_A_CHILD = f"""
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep({SLEEP})"])
with open("pid", "w") as file:
    print(child.pid, file=file)
time.sleep({SLEEP})
"""

# cmd.exe on Windows, /bin/sh elsewhere
SHELL = "cmd" if sys.platform == "win32" else "sh"


@pytest.fixture
def program(tmp_path):
    """Return the shell command that runs a Python program."""

    def _program(source):
        script = tmp_path / "program.py"
        script.write_text(source)
        python = getattr(sys, "_base_executable", sys.executable)
        return f'"{python}" "{script}"'.replace("\\", "/")

    return _program


@pytest.fixture
def started(monkeypatch, tmp_path):
    """The command of a test and its child, which runs before the limit starts."""
    processes = []
    start = subprocess.Popen

    def started_with_its_child(*args, **options):
        command = start(*args, **options)
        processes.append(psutil.Process(command.pid))
        written = tmp_path / "pid"
        give_up = time.monotonic() + PATIENCE
        while not (written.exists() and written.read_text().endswith("\n")):
            assert time.monotonic() < give_up, "the command did not start"
            time.sleep(0.05)
        processes.append(psutil.Process(int(written.read_text())))
        return command

    monkeypatch.setattr(subprocess, "Popen", started_with_its_child)
    yield processes
    for process in processes:
        with contextlib.suppress(psutil.Error):
            process.kill()


def is_gone(process):
    try:
        return not process.is_running() or process.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def all_gone(processes):
    """Wait until the processes are gone; an ended child can take a moment."""
    give_up = time.monotonic() + PATIENCE
    while not all(is_gone(process) for process in processes):
        assert time.monotonic() < give_up, "a process is still running"
        time.sleep(0.05)


def test_shell_ends_the_command_and_its_child_at_the_limit(program, started, tmp_path):
    executor = ShellActionExecutor(MagicMock())
    config = ShellActionConfig(
        command=program(WITH_A_CHILD),
        shell=SHELL,
        workingDirectory=str(tmp_path),
        timeout=1000,
    )

    assert not executor._execute_shell(MagicMock(), config)

    assert len(started) == 2
    all_gone(started)


def test_shell_script_ends_the_script_and_its_child_at_the_limit(program, started, tmp_path):
    executor = ShellActionExecutor(MagicMock())
    config = ShellScriptActionConfig(
        script=program(WITH_A_CHILD),
        shell=SHELL,
        workingDirectory=str(tmp_path),
        timeout=1000,
    )

    assert not executor._execute_shell_script(MagicMock(), config)

    assert len(started) == 2
    all_gone(started)


def test_shell_gives_the_command_its_input(program):
    context = MagicMock()
    executor = ShellActionExecutor(context)
    config = ShellActionConfig(
        command=program("import sys; print(sys.stdin.read()[::-1], end='')"),
        shell=SHELL,
        stdin="olleh",
        outputVariable="output",
    )

    assert executor._execute_shell(MagicMock(), config)

    context.variable_context.set.assert_called_once_with("output", "hello")


def test_input_that_cannot_be_encoded_starts_no_program(monkeypatch):
    start = MagicMock()
    monkeypatch.setattr(subprocess, "Popen", start)

    # A lone surrogate, which no encoding can write
    with pytest.raises(UnicodeEncodeError):
        run_command([sys.executable], timeout=PATIENCE, input="a\udcffb")

    start.assert_not_called()


@pytest.mark.skipif(
    locale.getpreferredencoding(False).lower() != "utf-8",
    reason="other encodings may read this byte without a replacement",
)
def test_shell_keeps_output_that_is_not_utf_8(program):
    context = MagicMock()
    executor = ShellActionExecutor(context)
    config = ShellActionConfig(
        command=program("import sys; sys.stdout.buffer.write(bytes([97, 255, 98]))"),
        shell=SHELL,
        environment={"PYTHONUTF8": "1"},
        outputVariable="output",
    )

    assert executor._execute_shell(MagicMock(), config)

    context.variable_context.set.assert_called_once_with("output", "a\ufffdb")


def test_input_is_given_in_a_file():
    """A pipe would let a program that reads nothing block the call on Windows."""
    result = run_command(
        [sys.executable, "-c", "import os, stat; print(stat.S_ISREG(os.fstat(0).st_mode))"],
        timeout=60,
        input="hello",
    )

    assert result.stdout.strip() == "True"
