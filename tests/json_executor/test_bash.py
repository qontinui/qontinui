"""The shell bash is one that knows the paths of the system, so on Windows not that of WSL."""

import os
import platform
import shutil
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from qontinui.action_executors.shell import ShellActionExecutor
from qontinui.ai_providers import AnalysisRequest
from qontinui.ai_providers.custom import CustomScriptProvider
from qontinui.config.models.shell_actions import ShellActionConfig, ShellScriptActionConfig
from qontinui.config.schema import Action
from qontinui.util.shell_command import find_bash

from ..cli.test_cli_execution import mouse
from .test_configuration_settings import Run, action, run

__all__ = ["mouse", "run"]


def test_bash_runs_a_command(run: Run, tmp_path: Path):
    """On Windows too, where a bare bash.exe is that of WSL, which knows no C:\\."""
    written = tmp_path / "written"

    run(action("SHELL", shell="bash", command=f"[[ -d '{tmp_path}' ]] && echo one > '{written}'"))

    assert written.read_text() == "one\n"


def test_bash_runs_a_script(run: Run, tmp_path: Path):
    written = tmp_path / "written"
    script = f"if [[ -d '{tmp_path}' ]]; then\n  echo one > '{written}'\nfi\n"

    run(action("SHELL_SCRIPT", shell="bash", script=script, timeout=20_000))

    assert written.read_text() == "one\n"


def test_bash_runs_a_custom_ai_script(tmp_path: Path):
    script = tmp_path / "an ai.sh"
    script.write_text("echo one\n")

    result = CustomScriptProvider(str(script), interpreter="bash").analyze(
        AnalysisRequest(prompt="")
    )

    assert (result.output, result.error) == ("one\n", "")


@pytest.fixture
def folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[str], Path]:
    """Make a folder with a bash.exe; no other is known, and no git."""
    for variable in ("PATH", "ProgramFiles", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, "")

    def make(name: str) -> Path:
        made = tmp_path / name
        made.mkdir(parents=True)
        (made / "bash.exe").touch()
        return made

    return make


WSL_LAUNCHERS = ["Windows/System32", "Local/Microsoft/WindowsApps"]


def test_the_bash_of_wsl_is_passed_over(
    monkeypatch: pytest.MonkeyPatch, folder: Callable[[str], Path]
):
    folders = [folder(name) for name in [*WSL_LAUNCHERS, "msys64/usr/bin", "other"]]
    monkeypatch.setenv("PATH", os.pathsep.join(["", *map(str, folders)]))

    assert find_bash() == str(folders[2] / "bash.exe")


@pytest.mark.parametrize("git", ["cmd", "bin", "mingw64/bin"])
def test_the_bash_of_git_is_found_without_being_on_the_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, folder: Callable[[str], Path], git: str
):
    bash = folder("Git/bin") / "bash.exe"
    monkeypatch.setattr(shutil, "which", lambda _: str(tmp_path / "Git" / git / "git.exe"))

    # It may be the long name of the same folder
    assert bash.samefile(find_bash())


@pytest.mark.parametrize(
    "variable, name", [("ProgramFiles", "Git/bin"), ("LOCALAPPDATA", "Programs/Git/bin")]
)
def test_the_bash_of_git_is_found_where_it_is_installed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    folder: Callable[[str], Path],
    variable: str,
    name: str,
):
    bash = folder(name) / "bash.exe"
    monkeypatch.setenv(variable, str(tmp_path))

    assert find_bash() == str(bash)


@pytest.mark.parametrize("kind, key", [("SHELL", "command"), ("SHELL_SCRIPT", "script")])
def test_an_action_fails_if_there_is_only_the_bash_of_wsl(
    monkeypatch: pytest.MonkeyPatch, folder: Callable[[str], Path], kind: str, key: str
):
    monkeypatch.setenv("PATH", os.pathsep.join(str(folder(name)) for name in WSL_LAUNCHERS))
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    started = MagicMock()
    monkeypatch.setattr("qontinui.action_executors.shell.run_command", started)
    context = MagicMock()
    config = {"SHELL": ShellActionConfig, "SHELL_SCRIPT": ShellScriptActionConfig}[kind](
        shell="bash", **{key: "echo one"}
    )
    act = Action(id="a", type=kind, config={})
    executor = ShellActionExecutor(context)

    assert getattr(executor, f"_execute_{kind.lower()}")(act, config) is False
    assert "Git for Windows" in str(context.mock_calls)
    started.assert_not_called()
