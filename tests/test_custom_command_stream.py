"""Tests for the time limit and the end of a custom AI command.

The commands are real processes that sleep far longer than any test waits, so a
process that is gone was ended by the provider.
"""

import asyncio
import contextlib
import os
import subprocess
import sys
import time

import psutil
import pytest

from qontinui.ai_providers import AnalysisRequest, CustomCommandProvider
from qontinui.util.process_tree import kill_process_tree

pytestmark = pytest.mark.filterwarnings("ignore:Using shell=True")

SLEEP = 300
# Only so that a defect fails a test and does not hang it
PATIENCE = 60
# So much output that the reader, which pauses above 128 KiB, does not see the
# end, and so little that the pipe holds the rest and the command ends. A pipe
# can be as small as 8 KiB, or 4 KiB on an older Linux, for a user with many pipes.
JUST_PAUSES_THE_READER = 128 * 1024 + 1428

SLEEPER = f'[sys.executable, "-c", "import time; time.sleep({SLEEP})"]'
TALKER = """[sys.executable, "-c",
    "import time; [time.sleep(0.1) or print('more', flush=True) for _ in range(3000)]"]"""
# Prints the pid of a child that inherits the output, and sleeps with it
WITH_A_CHILD = f"""
import subprocess, sys, time
print(subprocess.Popen({SLEEPER}).pid, flush=True)
time.sleep({SLEEP})
"""

with_and_without_a_shell = pytest.mark.parametrize("shell", [True, False])


@pytest.fixture
def commands():
    """The commands that a test streamed."""
    return []


@pytest.fixture
def started(monkeypatch, commands):
    """The processes of a test, which end with it."""
    processes = []

    def recorded(start):
        async def _start(*args, **options):
            command = await start(*args, **options)
            commands.append(command)
            # A short command can have ended already
            with contextlib.suppress(psutil.NoSuchProcess):
                processes.append(psutil.Process(command.pid))
            return command

        return _start

    for name in ("create_subprocess_exec", "create_subprocess_shell"):
        monkeypatch.setattr(asyncio, name, recorded(getattr(asyncio, name)))
    yield processes
    for process in processes:
        with contextlib.suppress(psutil.Error):
            for descendant in [*process.children(recursive=True), process]:
                with contextlib.suppress(psutil.Error):
                    descendant.kill()


@pytest.fixture
def provide(tmp_path, started):
    """Return a provider that runs a Python program, and its request."""

    def _provide(program, limit=SLEEP, shell=False):
        script = tmp_path / "program.py"
        script.write_text(program)
        # Not the launcher of a virtual environment, which holds the output too
        python = getattr(sys, "_base_executable", sys.executable)
        command = f'"{python}" "{script}"'.replace("\\", "/")
        request = AnalysisRequest(prompt="", working_directory=str(tmp_path), timeout_seconds=limit)
        return CustomCommandProvider(command, shell=shell), request

    return _provide


@pytest.fixture
def stream(provide):
    """Return the stream of a Python program."""

    def _stream(*args, **options):
        provider, request = provide(*args, **options)
        return provider.stream_analyze(request)

    return _stream


def is_gone(process):
    try:
        return not process.is_running() or process.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


async def until(condition):
    give_up = time.monotonic() + PATIENCE
    while not condition():
        assert time.monotonic() < give_up, "waited too long"
        await asyncio.sleep(0.05)


async def all_gone(processes):
    """Wait until the processes are gone; an ended child can take a moment."""
    await until(lambda: all(is_gone(process) for process in processes))


def pass_the_limit(monkeypatch):
    """Move the clock of the event loop on by the limit of 1000 seconds."""
    loop = asyncio.get_running_loop()
    now = loop.time
    monkeypatch.setattr(loop, "time", lambda: now() + 1000)


@with_and_without_a_shell
async def test_a_silent_command_ends_at_the_limit(stream, started, shell):
    lines = []
    async with asyncio.timeout(PATIENCE):
        async for line in stream(f"import time; time.sleep({SLEEP})", limit=1, shell=shell):
            # Already now: a caller may stop at the error
            assert is_gone(started[0])
            lines.append(line)
    assert lines == ["\n[ERROR: Command timed out after 1s]\n"]


async def test_a_command_ends_at_the_limit_while_nobody_reads(stream, started, monkeypatch):
    program = f"""
import subprocess, sys, time
print(subprocess.Popen({SLEEPER}).pid)
print("a line that is already here at the limit", flush=True)
time.sleep({SLEEP})
"""
    lines = stream(program, limit=1000)
    started.append(psutil.Process(int(await anext(lines))))
    pass_the_limit(monkeypatch)
    await all_gone(started)
    assert [line async for line in lines] == ["\n[ERROR: Command timed out after 1000s]\n"]


# With the second size, the reader pauses, and the end is still in the pipe
@pytest.mark.parametrize("count", [3, JUST_PAUSES_THE_READER // 100])
async def test_a_command_that_ended_in_time_did_not_time_out(stream, commands, monkeypatch, count):
    lines = stream(
        f"import sys; sys.stdout.buffer.write((b'x' * 99 + b'\\n') * {count})", limit=1000
    )
    received = [await anext(lines)]
    await until(lambda: commands[0].returncode is not None)
    pass_the_limit(monkeypatch)
    await asyncio.sleep(0.1)
    async for line in lines:
        received.append(line)
        if len(received) == 100:
            # The caller works on this line for a long time
            pass_the_limit(monkeypatch)
    assert received == ["x" * 99 + "\n"] * count


async def test_a_command_that_ended_while_the_caller_blocked_did_not_time_out(
    stream, started, monkeypatch
):
    # The timer runs before the event loop knows that the command ended
    program = "import time; print(1, flush=True); time.sleep(0.5); print(2); print(3)"
    lines = stream(program, limit=1000)
    received = [await anext(lines)]
    give_up = time.monotonic() + PATIENCE
    while not is_gone(started[0]) and time.monotonic() < give_up:
        time.sleep(0.05)
    pass_the_limit(monkeypatch)
    received += [line async for line in lines]
    assert [line.strip() for line in received] == ["1", "2", "3"]


async def test_a_command_ends_at_the_limit_after_the_caller_blocked(stream, monkeypatch):
    lines = stream(f"import time; print(1, flush=True); time.sleep({SLEEP})", limit=1000)
    await anext(lines)
    pass_the_limit(monkeypatch)
    async with asyncio.timeout(PATIENCE):
        rest = [line async for line in lines]
    assert rest == ["\n[ERROR: Command timed out after 1000s]\n"]


async def test_a_kill_that_fails_does_not_hide_the_time_limit(stream, commands, monkeypatch):
    lines = stream(f"import time; print(1, flush=True); time.sleep({SLEEP})", limit=1000)
    await anext(lines)

    def broken(*args, **options):
        raise OSError

    with monkeypatch.context() as patch:
        patch.setattr(psutil.Process, "children", broken)
        pass_the_limit(monkeypatch)
        await until(lambda: commands[0].returncode is not None)
    assert [line async for line in lines] == ["\n[ERROR: Command timed out after 1000s]\n"]


async def test_a_command_that_closed_its_output_ends_at_the_limit(stream, started):
    program = f"import os, time; os.close(1); os.close(2); time.sleep({SLEEP})"
    async with asyncio.timeout(PATIENCE):
        lines = [line async for line in stream(program, limit=5)]
    assert lines == ["\n[ERROR: Command timed out after 5s]\n"]
    assert is_gone(started[0])


async def test_a_command_that_closed_its_output_has_its_whole_time(stream, monkeypatch):
    monkeypatch.setattr("qontinui.ai_providers.custom.END_LIMIT_SECONDS", 0.1)
    program = "import os, time; print(1, flush=True); os.close(1); os.close(2); time.sleep(2)"
    async with asyncio.timeout(PATIENCE):
        lines = [line.strip() async for line in stream(program)]
    assert lines == ["1"]


@with_and_without_a_shell
async def test_nothing_runs_on_after_aclose(stream, started, shell):
    lines = stream(WITH_A_CHILD, shell=shell)
    async with asyncio.timeout(PATIENCE):
        started.append(psutil.Process(int(await anext(lines))))
        await lines.aclose()
    await all_gone(started)


async def test_a_kill_that_fails_does_not_disturb_aclose(stream, started, monkeypatch):
    lines = stream(f"import time; print(1, flush=True); time.sleep({SLEEP})")

    def broken(*args, **options):
        raise OSError

    async with asyncio.timeout(PATIENCE):
        await anext(lines)
        with monkeypatch.context() as patch:
            patch.setattr(psutil.Process, "children", broken)
            await lines.aclose()
    await all_gone(started)


async def test_nothing_runs_on_after_the_caller_leaves_the_loop(stream, started):
    async with asyncio.timeout(PATIENCE):
        async for line in stream(WITH_A_CHILD):
            started.append(psutil.Process(int(line)))
            break
    await all_gone(started)


async def test_nothing_runs_on_after_the_caller_is_cancelled(stream, started):
    reading = asyncio.Event()

    async def read():
        async for line in stream(WITH_A_CHILD):
            started.append(psutil.Process(int(line)))
            reading.set()

    task = asyncio.create_task(read())
    async with asyncio.timeout(PATIENCE):
        await reading.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    await all_gone(started)


async def test_a_line_that_is_too_long_ends_the_command(stream, started):
    program = f"import time; print('x' * 200_000, flush=True); time.sleep({SLEEP})"
    async with asyncio.timeout(PATIENCE):
        lines = [line async for line in stream(program)]
    assert len(lines) == 1
    assert "[ERROR: " in lines[0]
    assert is_gone(started[0])


async def test_unread_output_does_not_keep_the_pipe_open(stream, commands):
    lines = stream(f"import sys; sys.stdout.buffer.write(b'x\\n' * {JUST_PAUSES_THE_READER // 2})")
    async with asyncio.timeout(PATIENCE):
        await anext(lines)
        await until(lambda: commands[0].returncode is not None)
        await lines.aclose()
    assert commands[0]._transport.is_closing()


async def test_a_command_that_ends_in_time_leaves_its_background_program_alone(stream, started):
    program = f"""
import subprocess, sys
quiet = dict.fromkeys(("stdin", "stdout", "stderr"), subprocess.DEVNULL)
print(subprocess.Popen({SLEEPER}, **quiet).pid)
print("last")
"""
    async with asyncio.timeout(PATIENCE):
        lines = [line.strip() async for line in stream(program)]
    started.append(psutil.Process(int(lines[0])))
    assert lines[1:] == ["last"]
    assert not is_gone(started[-1])


@pytest.mark.parametrize("child", [SLEEPER, TALKER], ids=["silent", "talking"])
async def test_a_background_program_with_the_output_does_not_extend_the_limit(
    stream, started, commands, monkeypatch, child
):
    program = f"""
import subprocess, sys
child = subprocess.Popen({child}, stdin=subprocess.DEVNULL)
print(child.pid, flush=True)
"""
    lines = stream(program, limit=1000)
    async with asyncio.timeout(1000 + PATIENCE):
        started.append(psutil.Process(int(await anext(lines))))
        await until(lambda: commands[0].returncode is not None)
        pass_the_limit(monkeypatch)
        rest = [line async for line in lines if line.strip() != "more"]
    assert rest == ["\n[ERROR: Command timed out after 1000s]\n"]
    # The talking one can end now, because nobody reads its output any more
    assert child is TALKER or not is_gone(started[-1])
    assert commands[0]._transport.is_closing()


# Writes the pid of a child that inherits the output
WITH_A_CHILD_IN_A_FILE = f"""
import subprocess, sys, time
child = subprocess.Popen({SLEEPER})
with open("pid", "w") as file:
    print(child.pid, file=file)
"""


@pytest.fixture
def started_by_analyze(started, monkeypatch, tmp_path):
    """The command of a test and its child, which runs before the limit starts."""
    start = subprocess.Popen

    def started_with_its_child(*args, **options):
        command = start(*args, **options)
        started.append(psutil.Process(command.pid))
        written = tmp_path / "pid"
        give_up = time.monotonic() + PATIENCE
        while not (written.exists() and written.read_text().endswith("\n")):
            assert time.monotonic() < give_up, "the command did not start"
            time.sleep(0.05)
        started.append(psutil.Process(int(written.read_text())))
        return command

    monkeypatch.setattr(subprocess, "Popen", started_with_its_child)
    return started


@with_and_without_a_shell
def test_analyze_ends_the_command_and_its_child_at_the_limit(provide, started_by_analyze, shell):
    program = f"{WITH_A_CHILD_IN_A_FILE}time.sleep({SLEEP})"
    provider, request = provide(program, limit=1, shell=shell)
    began = time.monotonic()
    result = provider.analyze(request)
    assert result.error == "Command timed out after 1 seconds"
    assert time.monotonic() - began < 2 * PATIENCE
    asyncio.run(all_gone(started_by_analyze))


def test_analyze_does_not_wait_for_a_background_program(provide, started_by_analyze):
    provider, request = provide(WITH_A_CHILD_IN_A_FILE, limit=1)
    result = provider.analyze(request)
    assert result.error == "Command timed out after 1 seconds"
    assert not is_gone(started_by_analyze[-1])


def test_a_failed_listing_leaves_nothing_suspended(started, monkeypatch):
    process = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({SLEEP})"])
    started.append(psutil.Process(process.pid))

    def denied(*args, **options):
        raise psutil.AccessDenied

    with monkeypatch.context() as patch:
        patch.setattr(psutil.Process, "children", denied)
        assert kill_process_tree(process.pid)
    process.wait(PATIENCE)


@pytest.mark.skipif(not hasattr(os, "waitid"), reason="an ended process stays only on POSIX")
def test_a_process_that_ended_did_not_still_run():
    process = subprocess.Popen([sys.executable, "-c", ""])
    # Waits for the end and leaves the exit status unread
    os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
    assert not kill_process_tree(process.pid)
    assert process.wait(PATIENCE) == 0
