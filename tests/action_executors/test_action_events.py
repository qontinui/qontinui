"""The events of an action whose configuration holds model objects."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from pydantic import BaseModel
from qontinui_schemas.accessibility import AccessibilityBounds

from qontinui.action_executors import DelegatingActionExecutor
from qontinui.config import Action
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.config.models.targets import (
    AccessibilityTarget,
    CoordinatesTarget,
    CurrentPositionTarget,
)
from qontinui.hal.services.accessibility_session import (
    AccessibilitySession,
    ElementRef,
    FoundElement,
    FoundElements,
)
from qontinui.mock.mock_mode_manager import MockModeManager

TARGET = {
    "type": "accessibility",
    "name": "Pay",
    "cdpPort": 9222,
    "cdpPageUrl": "/shop",
    "searchOptions": {"timeout": 0},
}


@pytest.fixture
def executor(monkeypatch: pytest.MonkeyPatch) -> Iterator[DelegatingActionExecutor]:
    """Finds "Pay" and nothing else."""

    async def find(_session: Any, target: AccessibilityTarget, **_options: Any) -> FoundElements:
        found = FoundElement(
            ElementRef("@e1", "s:1"), AccessibilityBounds(x=1, y=2, width=3, height=4)
        )
        return FoundElements((found,) if target.name == "Pay" else (), in_page=True)

    monkeypatch.setattr(MockModeManager, "_mock_mode", False)
    monkeypatch.setattr(MockModeManager, "_initialized", True)
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", False)
    monkeypatch.setattr(AccessibilitySession, "find", find)
    executor = DelegatingActionExecutor(SimpleNamespace(workflows=[], state_map={}, states=[]))
    yield executor
    executor.close()


def events(capsys: pytest.CaptureFixture[str], name: str) -> list[dict[str, Any]]:
    lines = capsys.readouterr().out.splitlines()
    written = [json.loads(line) for line in lines if line.startswith('{"type": "event"')]
    return [event["data"] for event in written if event["event"] == name]


@pytest.mark.parametrize("as_object", [False, True])
def test_a_found_target_is_reported_as_found(
    executor: DelegatingActionExecutor, capsys: pytest.CaptureFixture[str], as_object: bool
):
    target = AccessibilityTarget.model_validate(TARGET) if as_object else TARGET
    action = Action(id="a", type="FIND", config={"target": target})
    outcome = asyncio.run(executor.run_action(action))
    assert outcome.success, outcome.error
    [event] = events(capsys, "action_execution")
    assert event["success"] is True
    assert event["config"]["target"] == TARGET


def test_a_missing_target_is_reported_as_missing(
    executor: DelegatingActionExecutor, capsys: pytest.CaptureFixture[str]
):
    target = AccessibilityTarget(name="Gone")
    action = Action(id="a", type="FIND", config={"target": target})
    assert not asyncio.run(executor.run_action(action)).success
    reported = events(capsys, "action_execution")
    assert reported and not any(event["success"] for event in reported)
    assert "serializable" not in str(reported)


def test_models_can_be_anywhere_in_an_event(
    executor: DelegatingActionExecutor, capsys: pytest.CaptureFixture[str]
):
    place = CoordinatesTarget.model_validate(
        {"type": "coordinates", "coordinates": {"x": 1, "y": 2}}
    )
    executor._emit_image_recognition_event({"targets": [{"place": place}]})
    [event] = events(capsys, "image_recognition")
    assert event["targets"][0]["place"]["coordinates"] == {"x": 1, "y": 2}


class Step(BaseModel):
    type: Literal["step"] = "step"
    target: AccessibilityTarget
    others: dict[str, list[CurrentPositionTarget]]
    note: str | None = None


def test_a_model_built_in_python_tells_its_type_at_every_level(
    executor: DelegatingActionExecutor, capsys: pytest.CaptureFixture[str]
):
    target = AccessibilityTarget(name="Pay")
    step = Step(target=target, others={"a": [CurrentPositionTarget()]})
    executor._emit_event("action_execution", {"step": step})
    [event] = events(capsys, "action_execution")
    assert event["step"] == {
        "type": "step",
        "target": {"type": "accessibility", "name": "Pay"},
        "others": {"a": [{"type": "currentPosition"}]},
    }
    AccessibilityTarget.model_validate(event["step"]["target"])
    # The caller's own object is as before
    assert step.target.model_fields_set == {"name"}


def test_a_value_of_the_wrong_type_is_not_told_in_a_warning(
    executor: DelegatingActionExecutor, recwarn: pytest.WarningsRecorder
):
    target = AccessibilityTarget(name="Pay")
    target.cdp_port = "s3cret"  # type: ignore[assignment]
    executor._emit_event("action_execution", {"target": target})
    assert "s3cret" not in "".join(str(warning.message) for warning in recwarn)


def test_nothing_but_a_model_is_written_as_text(executor: DelegatingActionExecutor):
    with pytest.raises(TypeError, match="Object of type SimpleNamespace is not JSON"):
        executor._emit_event("action_execution", {"config": SimpleNamespace(token="a")})
