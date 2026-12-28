"""The examples of SCHEMA_README.md are valid."""

import ast
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, TypeAdapter

import qontinui.config
from qontinui.config import Action, SearchOptions, get_typed_config
from qontinui.config.models.targets import TargetConfig
from qontinui.config.models.verification import VerificationConfig

README = Path(qontinui.config.__file__).with_name("SCHEMA_README.md")
EXAMPLES = [
    (heading, code)
    for heading, body in re.findall(
        r"^##+ (.+?)$(.*?)(?=^##+ |\Z)", README.read_text("utf-8"), re.M | re.S
    )
    for code in re.findall(r"```python\n(.*?)```", body, re.S)
]
DATA = {
    heading: ast.literal_eval(code)
    for heading, code in EXAMPLES
    if code.startswith("{")
}
MODELS: dict[str, Any] = {
    "Search Options": SearchOptions,
    "Verification": VerificationConfig,
}


def unknown_fields(given: Any, loaded: Any) -> list[str]:
    """The fields that a model was given and does not know. Models ignore them."""
    if isinstance(given, list):
        pairs = zip(given, loaded, strict=True)
        return [name for pair in pairs for name in unknown_fields(*pair)]
    if not isinstance(given, dict) or not isinstance(loaded, BaseModel):
        return []
    known = {
        name: getattr(loaded, key)
        for key, field in type(loaded).model_fields.items()
        for name in (key, field.alias)
    }
    return [name for name in given if name not in known] + [
        nested
        for name in given
        if name in known
        for nested in unknown_fields(given[name], known[name])
    ]


def test_the_examples_were_found():
    assert len(DATA) == 11
    assert set(MODELS) < set(DATA)


@pytest.mark.parametrize("heading", DATA)
def test_an_example_of_data_can_be_loaded(heading: str):
    example = DATA[heading]
    if "id" in example:
        action = Action.model_validate(example)
        assert unknown_fields(example, action) == []
        loaded: Any = get_typed_config(action)
        example = example["config"]
    else:
        model = MODELS.get(heading, TargetConfig)
        loaded = TypeAdapter(model).validate_python(example)
    assert unknown_fields(example, loaded) == []


def test_the_example_of_creating_an_action_runs(capsys: pytest.CaptureFixture[str]):
    code = dict(EXAMPLES)["Creating Actions Programmatically"]
    exec(compile(code, str(README), "exec"), {})
    assert capsys.readouterr().out == "Target: ['submit-button']\n"
