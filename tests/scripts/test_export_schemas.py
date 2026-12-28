"""Tests for scripts/export_schemas.py, which writes schemas/qontinui-schemas.json."""

import importlib.util
import json
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Any

import pytest

from qontinui.config import models
from qontinui.config.models import ACTION_CONFIG_MAP

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "export_schemas.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("export_schemas", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


def test_the_settings_of_every_action_are_exported():
    exported = script.export_schemas()
    assert {config.__name__ for config in ACTION_CONFIG_MAP.values()} <= set(exported)
    assert "outputVariable" in exported["ExistsActionConfig"]["properties"]


def test_enums_and_unions_are_exported():
    exported = script.export_schemas()
    assert exported["SearchStrategy"]["enum"] == ["FIRST", "ALL", "BEST", "EACH"]
    enums = {name for name in models.__all__ if isinstance(getattr(models, name), type(Enum))}
    assert {name for name, schema in exported.items() if "enum" in schema} == enums
    assert {"$ref": "#/$defs/AccessibilityTarget"} in exported["TargetConfig"]["anyOf"]


def test_a_name_without_a_schema_stops_the_export(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(models, "__all__", [*models.__all__, "NoSuchModel"])
    with pytest.raises(AttributeError, match="NoSuchModel"):
        script.export_schemas()


def test_what_comes_from_the_other_package_is_marked():
    exported = script.export_schemas()
    target = exported["AccessibilityTarget"]
    assert "cdpHost" in target["x-from-qontinui-schemas"]
    assert "searchOptions" not in target["x-from-qontinui-schemas"]
    workflow = exported["Workflow"]["$defs"]
    assert workflow["TextPresentAssertion"]["x-from-qontinui-schemas"] is True
    assert "x-from-qontinui-schemas" not in workflow["Action"]


def _delete(*path: str) -> Callable[[dict[str, Any]], None]:
    def change(definitions: dict[str, Any]) -> None:
        for key in path[:-1]:
            definitions = definitions[key]
        del definitions[path[-1]]

    return change


def _add_to_other_package(definitions: dict[str, Any]) -> None:
    definitions["Workflow"]["$defs"]["Gone"] = {"x-from-qontinui-schemas": True}


def _add_exported_name(definitions: dict[str, Any]) -> None:
    definitions["Gone"] = {"x-from-qontinui-schemas": True}


@pytest.mark.parametrize(
    "change, code, message",
    [
        # Of the other package: a class, a property of it, one that a class here inherits
        (_delete("Workflow", "$defs", "TextPresentAssertion"), 0, "Notice: "),
        (_delete("Workflow", "$defs", "ScreenRegion", "properties", "x"), 0, "Notice: "),
        (_delete("AccessibilityTarget", "properties", "cdpHost"), 0, "Notice: "),
        (_add_to_other_package, 0, "Notice: "),
        # Of this repository, also in a class that inherits from the other package
        (_delete("Workflow", "$defs", "Action"), 1, "is not current"),
        (_delete("Workflow", "$defs", "Action", "properties", "type"), 1, "is not current"),
        (_delete("AccessibilityTarget", "properties", "searchOptions"), 1, "is not current"),
        (_delete("AccessibilityTarget", "description"), 1, "is not current"),
        # A name that this repository exports no more, though its class is of the other
        (_add_exported_name, 1, "is not current"),
    ],
)
def test_only_a_difference_of_this_repository_fails_the_check(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: Callable[[dict[str, Any]], None],
    code: int,
    message: str,
):
    file = tmp_path / "schemas.json"
    script.main([], file)
    document = json.loads(file.read_text(encoding="utf-8"))
    change(document["definitions"])
    file.write_text(json.dumps(document), encoding="utf-8")
    capsys.readouterr()
    assert script.main(["--check"], file) == code
    printed = capsys.readouterr()
    assert message in (printed.err if code else printed.out)


def test_the_check_fails_until_the_file_is_written_again(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    file = tmp_path / "schemas.json"
    assert script.main(["--check"], file) == 1
    assert not file.exists()

    assert script.main([], file) == 0
    assert script.main(["--check"], file) == 0

    document = json.loads(file.read_text(encoding="utf-8"))
    del document["definitions"]["ExistsActionConfig"]
    stale = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    file.write_text(stale, encoding="utf-8")
    capsys.readouterr()
    assert script.main(["--check"], file) == 1
    assert "is not current: run" in capsys.readouterr().err
    assert file.read_text(encoding="utf-8") == stale
