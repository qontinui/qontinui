"""Every example configuration loads, and its workflows succeed in mock mode."""

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from qontinui import navigation_api, registry
from qontinui.cli.main import main
from qontinui.config.mock_switches import use_mock_mode

ROOT = Path(__file__).parents[2]
EXAMPLES = sorted([*ROOT.glob("examples/**/*.json"), *ROOT.glob("ci-templates/**/*.json")])
DOCUMENTS = sorted(
    [ROOT / "README.md", *ROOT.glob("ci-templates/**/*.md"), *ROOT.glob("examples/**/*.md")]
)
TEMPLATES = sorted(ROOT.glob("ci-templates/github-actions/*.yml"))

# The configurations a document holds in full, whatever their indentation
EMBEDDED = [
    pytest.param(block, id=f"{document.relative_to(ROOT)}-{number}")
    for document in DOCUMENTS
    for number, block in enumerate(
        re.findall(r"```json\n(.*?)```", document.read_text(encoding="utf-8"), re.DOTALL)
    )
    if re.search(r'"(workflows|processes)"', block)
]


@pytest.fixture(autouse=True)
def mock_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Nothing is real, and files that an example writes go to a temporary directory."""
    monkeypatch.chdir(tmp_path)
    leave_mock_mode = use_mock_mode()
    yield
    leave_mock_mode()
    navigation_api.reset_for_tests()
    registry.clear_all()


def check(path: Path) -> list[str]:
    """Validate and mock-run a configuration. Returns what validate wrote to stderr."""
    validated = CliRunner().invoke(main, ["validate", str(path)])
    assert validated.exit_code == 0, validated.output

    tested = CliRunner().invoke(main, ["test", str(path)])
    assert tested.exit_code == 0, tested.output
    assert "MOCK mode" in tested.stderr
    names = [w["name"] for w in json.loads(path.read_text(encoding="utf-8"))["workflows"]]
    assert [t["workflow_name"] for t in json.loads(tested.stdout)["tests"]] == names
    return validated.stderr.splitlines()


def test_the_examples_are_found() -> None:
    assert len(browser_scripts()) >= 3
    assert len(EXAMPLES) >= 5
    assert len(EMBEDDED) >= 3


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: str(p.relative_to(ROOT)))
def test_an_example_loads_and_runs(path: Path) -> None:
    messages = check(path)

    assert [m for m in messages if m.startswith(("Warning", "Note"))] == []
    data = json.loads(path.read_text(encoding="utf-8"))
    assert all(w["actions"] for w in data["workflows"])


@pytest.mark.parametrize("block", EMBEDDED)
def test_a_configuration_in_a_document_loads_and_runs(block: str, tmp_path: Path) -> None:
    path = tmp_path / "embedded.json"
    path.write_text(block, encoding="utf-8")

    assert [m for m in check(path) if m.startswith("Warning")] == []


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_example_opens_a_highlight(path: Path) -> None:
    # The CI templates run them with --headless
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    inline = [w for t in data["transitions"] for w in t.get("inlineWorkflows", [])]
    types = {a["type"] for w in data["workflows"] + inline for a in w["actions"]}
    assert "HIGHLIGHT" not in types


FAKE_BROWSER = f"""#!{sys.executable}
import time
time.sleep(60)
"""


def browser_scripts() -> list[Any]:
    """Each different script that opens a browser."""
    scripts = {}
    for path in EXAMPLES:
        data = json.loads(path.read_text(encoding="utf-8"))
        inline = [w for t in data["transitions"] for w in t.get("inlineWorkflows", [])]
        for action in (a for w in data["workflows"] + inline for a in w["actions"]):
            script = action["config"].get("script", "")
            if "--user-data-dir" in script:
                scripts.setdefault(script, path.name)
    return [pytest.param(script, id=name) for script, name in scripts.items()]


def bash_sees_our_processes() -> bool:
    """Whether the ps that the scripts call finds a process that a test started.

    On Windows, bash may be that of WSL, whose ps sees the processes of Linux only.
    """
    marker = f"started-by-test-{os.getpid()}"
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)", marker]
    with subprocess.Popen(sleeper) as child:
        call = ["bash", "-c", f"ps -ww -o args= -p {child.pid}"]
        try:
            found = subprocess.run(call, capture_output=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return False
        finally:
            child.kill()
    return found.returncode == 0 and marker.encode() in found.stdout


@pytest.fixture(scope="module")
def our_processes_in_bash() -> None:
    """Skips where bash cannot see our processes, which on Linux it always must."""
    if not bash_sees_our_processes():
        reason = "needs a bash whose ps sees our processes"
        if sys.platform == "linux":
            pytest.fail(reason)
        pytest.skip(reason)


@pytest.mark.usefixtures("our_processes_in_bash")
@pytest.mark.parametrize("script", browser_scripts())
def test_an_example_closes_only_the_browser_that_it_opened(
    script: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = tmp_path / "bin/google-chrome"
    program.parent.mkdir()
    program.write_text(FAKE_BROWSER)
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{program.parent}:/usr/bin:/bin")
    pid_file = tmp_path / ".qontinui/browser/pid"

    def browsers() -> list[int]:
        found = subprocess.run(["ps", "-ww", "-eo", "pid=,args="], capture_output=True, text=True)
        profile = f"--user-data-dir={tmp_path}/.qontinui/browser/profile"
        return [int(line.split()[0]) for line in found.stdout.splitlines() if profile in line]

    def open_browser() -> int:
        subprocess.run(["bash", "-c", script], cwd=tmp_path, check=True, timeout=20)
        pid = int(pid_file.read_text(encoding="utf-8"))
        end = time.monotonic() + 5
        while browsers() != [pid] and time.monotonic() < end:
            time.sleep(0.05)
        assert browsers() == [pid], "exactly the new browser runs"
        return pid

    bystander = subprocess.Popen(["sleep", "60"])
    try:
        assert open_browser() != open_browser()

        subprocess.run(["bash", "-c", f"kill {pid_file.read_text(encoding='utf-8')}"], check=True)
        pid_file.write_text(str(bystander.pid))
        time.sleep(0.1)
        open_browser()
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()
        for pid in browsers():
            subprocess.run(["bash", "-c", f"kill {pid}"], check=False)


def test_the_templates_use_the_fields_of_a_report(tmp_path: Path) -> None:
    example = ROOT / "ci-templates/examples/ci-test-config.json"
    result = CliRunner().invoke(main, ["test", str(example), "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))

    used = {
        name
        for template in TEMPLATES
        for name in re.findall(
            r"'\.summary\.(\w+)[^']*' \S*results\.json", template.read_text(encoding="utf-8")
        )
    }
    assert used == {"total_tests", "passed", "failed", "total_duration"}
    assert used <= report["summary"].keys()
