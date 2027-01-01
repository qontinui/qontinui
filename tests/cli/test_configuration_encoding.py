"""A configuration is UTF-8, whatever the default encoding of the system.

Where that default is UTF-8 these tests pass anyway. On Windows it is a code page such as
cp1252, which refuses some UTF-8 bytes and turns the others into different letters.
"""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from click.testing import CliRunner

from qontinui import navigation_api, registry
from qontinui.cli.main import main
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.config.mock_switches import use_mock_mode

EXAMPLE = Path(__file__).parents[2] / "ci-templates" / "examples" / "ci-test-config.json"


@pytest.fixture(autouse=True)
def mock_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    leave_mock_mode = use_mock_mode()
    yield
    leave_mock_mode()
    navigation_api.reset_for_tests()
    registry.clear_all()


# "ß" becomes two other letters under cp1252; the last byte of "”" has no meaning there
@pytest.mark.parametrize("name", ["Schließen", "Press ”OK”", "保存"])
def test_a_workflow_name_survives_a_run(name: str, tmp_path: Path) -> None:
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    data["workflows"][0]["name"] = name
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    tested = CliRunner().invoke(main, ["test", str(path)])

    assert tested.exit_code == 0, tested.output
    assert json.loads(tested.stdout)["tests"][0]["workflow_name"] == name


def test_settings_are_read_as_utf_8(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "properties.yaml"
    path.write_text("core:\n  image_path: Bilder/Größe ”A”\n", encoding="utf-8")

    with monkeypatch.context() as patch:
        patch.setattr(FrameworkSettings, "_instance", None)  # not those of other tests
        settings = FrameworkSettings()
        settings.load_from_yaml(path)

    assert settings.core.image_path == "Bilder/Größe ”A”"
