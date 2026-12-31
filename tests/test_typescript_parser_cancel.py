"""A cancelled parse ends the parser process it started."""

import asyncio
import sys

import psutil
import pytest

from qontinui.extraction.static.typescript.parser import TypeScriptParser


@pytest.mark.skipif(sys.platform == "win32", reason="uses a shebang stand-in for node")
def test_cancelled_parse_ends_the_parser_process(tmp_path):
    pid_file = tmp_path / "pid"
    node = tmp_path / "node"
    node.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    node.chmod(0o755)

    async def parse_then_cancel() -> int:
        parser = TypeScriptParser(node_path=str(node))
        task = asyncio.create_task(parser.parse_files([tmp_path / "a.ts"]))
        for _ in range(500):
            if pid_file.exists() and pid_file.read_text():
                break
            await asyncio.sleep(0.01)
        pid = int(pid_file.read_text())
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return pid

    assert not psutil.pid_exists(asyncio.run(parse_then_cancel()))
