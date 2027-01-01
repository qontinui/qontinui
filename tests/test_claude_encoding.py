"""Claude Code reads and writes UTF-8, whatever the default encoding of the system."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from qontinui.integrations import claude

# "ß" becomes two other letters under cp1252; the last byte of "”" has no meaning there
TEXT = "Schließen ”OK” 保存"


@pytest.fixture(params=[False, True], ids=["at once", "streamed"])
def streamed(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


@pytest.fixture
def read_scripts(monkeypatch: pytest.MonkeyPatch, streamed: bool) -> list[bytes]:
    """Runs a program that writes TEXT in place of Claude; gives the WSL scripts."""
    written = TEXT + "\n"
    if streamed:
        delta = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": TEXT}}
        event = {"type": "stream_event", "event": delta}
        written = json.dumps(event, ensure_ascii=False) + "\n"
    stand_in = f"import sys; sys.stdout.buffer.write({written.encode()!r})"
    scripts: list[bytes] = []
    start = subprocess.Popen

    def start_the_stand_in(command: list[str], **options: object) -> object:
        if command[0] == "wsl.exe":
            scripts.append(Path(command[2]).read_bytes())
        return start([sys.executable, "-c", stand_in], **options)  # type: ignore[call-overload]

    monkeypatch.setattr(claude, "to_wsl_path", str)
    monkeypatch.setattr(subprocess, "Popen", start_the_stand_in)
    return scripts


def test_the_answer_is_read_as_utf_8(
    read_scripts: list[bytes], streamed: bool, tmp_path: Path
) -> None:
    if streamed:
        result = claude._run_native_claude_streaming(
            "claude", "hello", tmp_path, 60, "stream-json", "plan", None, None
        )
    else:
        result = claude._run_native_claude("claude", "hello", tmp_path, 60, "text", "plan", None)

    assert (result["success"], result["output"].strip()) == (True, TEXT)


def test_wsl_gets_the_prompt_as_utf_8(
    read_scripts: list[bytes], streamed: bool, tmp_path: Path
) -> None:
    if streamed:
        result = claude._run_wsl_claude_streaming(
            TEXT, tmp_path, 60, "stream-json", "plan", None, None
        )
    else:
        result = claude._run_wsl_claude(TEXT, tmp_path, 60, "text", "plan", None)

    assert (result["success"], result["output"].strip()) == (True, TEXT)
    [script] = read_scripts
    assert f"\n{TEXT}\n".encode() in script
