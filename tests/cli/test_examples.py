"""Every example configuration loads, and its workflows succeed in mock mode."""

import json
import re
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
        re.findall(r"```json\n(.*?)```", document.read_text(), re.DOTALL)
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
    names = [w["name"] for w in json.loads(path.read_text())["workflows"]]
    assert [t["workflow_name"] for t in json.loads(tested.stdout)["tests"]] == names
    return validated.stderr.splitlines()


def test_the_examples_are_found() -> None:
    assert len(EXAMPLES) >= 5
    assert len(EMBEDDED) >= 3


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: str(p.relative_to(ROOT)))
def test_an_example_loads_and_runs(path: Path) -> None:
    messages = check(path)

    assert [m for m in messages if m.startswith(("Warning", "Note"))] == []
    data = json.loads(path.read_text())
    assert all(w["actions"] for w in data["workflows"])


@pytest.mark.parametrize("block", EMBEDDED)
def test_a_configuration_in_a_document_loads_and_runs(block: str, tmp_path: Path) -> None:
    path = tmp_path / "embedded.json"
    path.write_text(block)

    assert [m for m in check(path) if m.startswith("Warning")] == []


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_example_opens_a_highlight(path: Path) -> None:
    # The CI templates run them with --headless
    data: dict[str, Any] = json.loads(path.read_text())
    inline = [w for t in data["transitions"] for w in t.get("inlineWorkflows", [])]
    types = {a["type"] for w in data["workflows"] + inline for a in w["actions"]}
    assert "HIGHLIGHT" not in types


def test_the_templates_use_the_fields_of_a_report(tmp_path: Path) -> None:
    example = ROOT / "ci-templates/examples/ci-test-config.json"
    result = CliRunner().invoke(main, ["test", str(example), "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "results.json").read_text())

    used = {
        name
        for template in TEMPLATES
        for name in re.findall(r"'\.summary\.(\w+)[^']*' \S*results\.json", template.read_text())
    }
    assert used == {"total_tests", "passed", "failed", "total_duration"}
    assert used <= report["summary"].keys()
