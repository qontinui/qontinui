"""Stopping a dev server ends the server, not only the npm that started it."""

import asyncio
import contextlib
import shlex
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from qontinui.extraction.hybrid.nextjs import NextJSExtractor
from qontinui.extraction.hybrid.tauri_typescript import TauriTypeScriptExtractor
from qontinui.extraction.runtime.tauri.extractor import TauriExtractor
from qontinui.util import process_tree

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="uses sh")


def _start_server_behind_a_parent(pid_file: Path) -> tuple[subprocess.Popen, int]:
    """Start a shell that runs a "server" as its child, as npm does."""
    parent = subprocess.Popen(
        ["sh", "-c", f"sleep 60 & echo $! > {shlex.quote(str(pid_file))}; wait"]
    )
    limit = time.monotonic() + 10
    while not (pid_file.exists() and pid_file.read_text().endswith("\n")):
        assert time.monotonic() < limit, "the server did not start"
        time.sleep(0.01)
    return parent, int(pid_file.read_text())


def _has_ended(pid: int) -> bool:
    limit = time.monotonic() + 10
    while time.monotonic() < limit:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.01)
    return False


@pytest.mark.parametrize(
    "extractor_class, cleanup",
    [
        (NextJSExtractor, "_cleanup"),
        (TauriTypeScriptExtractor, "_cleanup"),
        (TauriExtractor, "_cleanup_tauri"),
    ],
)
def test_cleanup_ends_the_server(tmp_path, extractor_class, cleanup):
    extractor = extractor_class()
    parent, server = _start_server_behind_a_parent(tmp_path / "pid")
    extractor.dev_process = parent
    try:
        asyncio.run(getattr(extractor, cleanup)())

        assert extractor.dev_process is None
        assert parent.returncode is not None
        assert _has_ended(server)
    finally:
        for pid in (parent.pid, server):
            if not _has_ended(pid):
                psutil.Process(pid).kill()


@pytest.mark.parametrize("on_signal", ["echo asked > {mark}; exit", ""])
def test_a_server_is_asked_to_stop_before_it_is_killed(tmp_path, monkeypatch, on_signal):
    """It can clean up, and one that does not end at the request is killed."""
    monkeypatch.setattr(process_tree, "END_LIMIT_SECONDS", 1.0)
    mark, ready = tmp_path / "mark", tmp_path / "ready"
    handler = on_signal.format(mark=shlex.quote(str(mark)))
    server = subprocess.Popen(
        [
            "sh",
            "-c",
            f"trap {shlex.quote(handler)} TERM; echo > {shlex.quote(str(ready))}; "
            "while :; do sleep 0.1; done",
        ]
    )
    try:
        limit = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < limit, "the server did not start"
            time.sleep(0.01)

        process_tree.stop_process_tree(server)

        assert server.returncode is not None
        assert mark.exists() == bool(on_signal)
    finally:
        server.kill()


def test_a_descendant_that_does_not_stop_is_killed(tmp_path, monkeypatch):
    """Also after its parent ended at the request."""
    monkeypatch.setattr(process_tree, "END_LIMIT_SECONDS", 1.0)
    pid_file = tmp_path / "pid"
    script = f"(trap '' TERM; exec sleep 60) & echo $! > {shlex.quote(str(pid_file))}; wait"
    parent = subprocess.Popen(["sh", "-c", script])
    limit = time.monotonic() + 10
    while not (pid_file.exists() and pid_file.read_text().endswith("\n")):
        assert time.monotonic() < limit, "the server did not start"
        time.sleep(0.01)
    server = int(pid_file.read_text())
    try:
        # The trap is set once the shell has become sleep
        while psutil.Process(server).name() != "sleep":
            assert time.monotonic() < limit, "the server did not start"
            time.sleep(0.01)

        process_tree.stop_process_tree(parent)

        assert _has_ended(server)
    finally:
        parent.kill()
        if not _has_ended(server):
            psutil.Process(server).kill()


class _FailingPage:
    async def close(self):
        raise RuntimeError("the browser is gone")


@pytest.mark.parametrize(
    "extractor_class, cleanup",
    [
        (NextJSExtractor, "_cleanup"),
        (TauriTypeScriptExtractor, "_cleanup"),
        (TauriExtractor, "disconnect"),
    ],
)
def test_the_server_ends_although_the_browser_fails_to_close(tmp_path, extractor_class, cleanup):
    extractor = extractor_class()
    extractor.page = _FailingPage()
    parent, server = _start_server_behind_a_parent(tmp_path / "pid")
    extractor.dev_process = parent
    try:
        with contextlib.suppress(RuntimeError):
            asyncio.run(getattr(extractor, cleanup)())

        assert _has_ended(server)
    finally:
        for pid in (parent.pid, server):
            if not _has_ended(pid):
                psutil.Process(pid).kill()


def test_a_server_that_fails_to_start_reports_its_errors():
    command = f"{sys.executable} -c raise(SystemExit('port-in-use'))"

    with pytest.raises(RuntimeError) as raised:
        asyncio.run(TauriExtractor()._start_dev_server(command))

    assert "port-in-use" in str(raised.value.__cause__)
