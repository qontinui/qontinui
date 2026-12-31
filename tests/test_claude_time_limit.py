"""Tests that the Claude Code calls end its programs at the time limit.

A stand-in for the claude program starts a child that sleeps far longer than any
test waits, so a child that is gone was ended by the call.
"""

import contextlib
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from qontinui.integrations import claude

needs_a_script = pytest.mark.skipif(
    sys.platform == "win32", reason="the stand-in is a script with a #! line"
)

SLEEP = 300
# Only so that a defect fails a test and does not hang it
PATIENCE = 60

STAND_IN = f"""#!{sys.executable}
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep({SLEEP})"])
with open("pid", "w") as file:
    print(child.pid, file=file)
time.sleep({SLEEP})
"""


@pytest.fixture
def stand_in(tmp_path):
    path = tmp_path / "claude"
    path.write_text(STAND_IN)
    path.chmod(0o755)
    return str(path)


@pytest.fixture
def started(monkeypatch, tmp_path):
    """The stand-in and its child, which runs before the limit starts."""
    processes = []
    start = subprocess.Popen

    def started_with_its_child(*args, **options):
        command = start(*args, **options)
        processes.append(psutil.Process(command.pid))
        written = tmp_path / "pid"
        give_up = time.monotonic() + PATIENCE
        while not (written.exists() and written.read_text().endswith("\n")):
            assert time.monotonic() < give_up, "the stand-in did not start"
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
    give_up = time.monotonic() + PATIENCE
    while not all(is_gone(process) for process in processes):
        assert time.monotonic() < give_up, "a process is still running"
        time.sleep(0.05)


@needs_a_script
def test_a_run_ends_claude_and_its_child_at_the_limit(stand_in, started, tmp_path):
    with pytest.raises(subprocess.TimeoutExpired):
        claude._run_native_claude(stand_in, "hello", tmp_path, 1, "text", "plan", None)

    assert len(started) == 2
    all_gone(started)


@needs_a_script
def test_a_streamed_run_ends_claude_and_its_child_at_the_limit(stand_in, started, tmp_path):
    with pytest.raises(subprocess.TimeoutExpired):
        claude._run_native_claude_streaming(
            stand_in, "hello", tmp_path, 1, "stream-json", "plan", None, None
        )

    assert len(started) == 2
    all_gone(started)


@pytest.mark.parametrize("streamed", [False, True])
def test_a_wsl_script_limits_claude_inside_wsl(monkeypatch, tmp_path, streamed):
    scripts = []

    def read_the_script(command, **options):
        scripts.append(Path(command[2]).read_text())
        raise OSError("no WSL here")

    monkeypatch.setattr(claude, "to_wsl_path", str)
    monkeypatch.setattr(claude, "run_command", read_the_script)
    monkeypatch.setattr(subprocess, "Popen", read_the_script)

    with pytest.raises(OSError, match="no WSL here"):
        if streamed:
            claude._run_wsl_claude_streaming("hello", tmp_path, 7, "stream-json", "plan", None, None)
        else:
            claude._run_wsl_claude("hello", tmp_path, 7, "text", "plan", None)

    assert "\ntimeout -k 5 7 claude -p " in scripts[0]
