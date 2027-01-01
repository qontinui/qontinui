"""A shell gets a command as it was written, quotes included."""

import platform
import subprocess
import sys
from pathlib import Path

import pytest

from qontinui.action_executors import shell as shell_actions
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


@pytest.mark.parametrize(
    "shell, encoding",
    [
        ("bash", "utf-8"),
        ("powershell", "utf-8-sig"),
        ("cmd", "oem" if sys.platform == "win32" else "utf-8"),
    ],
)
def test_a_script_is_written_as_its_shell_reads_it(
    run: Run, monkeypatch: pytest.MonkeyPatch, shell: str, encoding: str
):
    """Windows PowerShell knows UTF-8 only by the mark at the start of a file."""
    scripts = []

    def read_the_script(command: str | list[str], **options: object) -> object:
        words = command.split('"') if isinstance(command, str) else command
        [path] = [word for word in words if word.endswith((".sh", ".ps1", ".bat"))]
        scripts.append(Path(path).read_bytes())
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(shell_actions, "run_command", read_the_script)
    text = "echo Schließen"

    run(action("SHELL_SCRIPT", shell=shell, script=text))

    assert scripts == [text.encode(encoding)]


@pytest.mark.skipif(sys.platform != "win32", reason="needs cmd.exe")
def test_cmd_keeps_the_letters_of_a_script(run: Run, tmp_path: Path):
    script = f'@echo one> "{tmp_path}\\Schließen"\n'

    run(action("SHELL_SCRIPT", shell="cmd", script=script, timeout=20_000))

    assert (tmp_path / "Schließen").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="needs Windows PowerShell")
def test_powershell_keeps_the_letters_of_a_script(run: Run, tmp_path: Path):
    written = tmp_path / "written"
    text = "Schließen 保存"
    script = f"[IO.File]::WriteAllText('{written}', '{text}')"

    run(action("SHELL_SCRIPT", shell="powershell", script=script, timeout=60_000))

    assert written.read_text(encoding="utf-8") == text
