"""How to end a program together with the programs that it started."""

import contextlib
import locale
import logging
import subprocess
import tempfile
from typing import Any

import psutil

logger = logging.getLogger(__name__)

# How long an ended program may take to close its output
END_LIMIT_SECONDS = 5.0


def kill_process_tree(pid: int) -> bool:
    """End a process and its descendants, and return whether it still ran.

    A shell runs the real program as its child, and that child outlives it. A
    program whose own parent has already ended is not found.

    This does not wait for the processes: the exit status belongs to whoever
    started them.
    """
    found: list[psutil.Process] = []
    try:
        root = psutil.Process(pid)
        if root.status() == psutil.STATUS_ZOMBIE:
            # It ended, and only its exit status has not been read yet
            return False
        new = [root]
        # A suspended process cannot start another one behind the listing
        while new:
            found += new
            for process in new:
                with contextlib.suppress(psutil.Error):
                    process.suspend()
            new = [child for child in root.children(recursive=True) if child not in found]
    except psutil.NoSuchProcess:
        pass
    except psutil.Error as e:
        logger.warning(f"Could not find every program that process {pid} started: {e}")
    finally:
        # In every case, or what was suspended would stay so
        for process in found:
            with contextlib.suppress(psutil.Error):
                process.kill()
    return bool(found)


def run_command(
    command: str | list[str],
    timeout: float,
    input: str | None = None,
    **options: Any,
) -> subprocess.CompletedProcess[str]:
    """Run a program and return its output as text.

    Like subprocess.run, which at a timeout ends only the program itself and,
    on Windows, then waits for every program that still holds the output.
    """
    stdin = None
    if input is not None:
        # A file, not a pipe: on Windows communicate() writes a pipe before it
        # starts to count the time, so a program that does not read its input
        # would block it past the limit. Writing the file is strict, unlike the
        # output, so no program gets input other than what was given
        stdin = tempfile.TemporaryFile("w+", encoding=locale.getpreferredencoding(False))
    with stdin or contextlib.nullcontext():
        if stdin is not None and input is not None:
            stdin.write(input)
            stdin.seek(0)
            options["stdin"] = stdin
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            **options,
        )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except BaseException:
        kill_process_tree(process.pid)
        try:
            process.communicate(timeout=END_LIMIT_SECONDS)
        except subprocess.TimeoutExpired:
            # Closing the pipes here would wait for that program on Windows
            logger.warning("A program that was not found still holds the output")
        raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
