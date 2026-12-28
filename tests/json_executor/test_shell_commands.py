"""A shell gets a command as it was written, quotes included."""

import platform
import sys
from pathlib import Path

import pytest

from qontinui.ai_providers import AnalysisRequest, CustomCommandProvider
from qontinui.util.shell_command import shell_command_line

from ..cli.test_cli_execution import mouse
from .test_configuration_settings import Run, action, run

__all__ = ["mouse", "run"]


def test_quotes_keep_words_together(run: Run, tmp_path: Path):
    script = tmp_path / "a script.py"
    script.write_text("import sys\nopen(sys.argv[1], 'w').write(sys.argv[2])\n")
    written = tmp_path / "written"

    run(
        action(
            "SHELL", command=f'"{sys.executable}" "{script}" "{written}" "two words"'
        )
    )

    assert written.read_text() == "two words"


@pytest.mark.filterwarnings("ignore:Using shell=True")
async def test_a_custom_ai_command_keeps_its_quotes(tmp_path: Path):
    script = tmp_path / "an ai.py"
    script.write_text("import sys\nprint(sys.argv[1])\n")
    provider = CustomCommandProvider(f'"{sys.executable}" "{script}" "two words"', shell=True)
    request = AnalysisRequest(prompt="")

    result = provider.analyze(request)
    streamed = [line.strip() async for line in provider.stream_analyze(request)]

    assert (result.output, result.error) == ("two words\n", "")
    assert streamed == ["two words"]


@pytest.mark.skipif(sys.platform != "win32", reason="needs cmd.exe")
def test_cmd_runs_a_script(run: Run, tmp_path: Path):
    written = tmp_path / "written"

    run(
        action(
            "SHELL_SCRIPT",
            shell="cmd",
            script=f'@echo one> "{written}"\n',
            timeout=20_000,
        )
    )

    assert written.read_text() == "one\n"


@pytest.mark.parametrize(
    "system, executable, flag, expected",
    [
        ("Windows", "cmd.exe", "/c", 'cmd.exe /s /c "say "a b""'),
        ("Windows", "bash.exe", "-c", ["bash.exe", "-c", 'say "a b"']),
        ("Linux", "/bin/sh", "-c", ["/bin/sh", "-c", 'say "a b"']),
    ],
)
def test_only_cmd_gets_one_line(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    executable: str,
    flag: str,
    expected: str | list[str],
):
    monkeypatch.setattr(platform, "system", lambda: system)
    assert shell_command_line(executable, flag, 'say "a b"') == expected
