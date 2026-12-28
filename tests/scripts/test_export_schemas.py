"""Tests for scripts/export_schemas.py, which writes schemas/qontinui-schemas.json."""

import importlib.util
import json
from enum import Enum
from pathlib import Path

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
