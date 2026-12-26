"""ConditionEvaluator image conditions: what they answer and what they refuse.

tests/action_executors/test_image_conditions.py covers how they search.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image as PILImage

from qontinui import registry
from qontinui.actions.control_flow.condition_evaluator import (
    ConditionEvaluator,
    compare_values,
)
from qontinui.actions.find import FindAction
from qontinui.actions.find.find_result import FindResult
from qontinui.actions.find.matches import Matches
from qontinui.config import ConditionConfig
from qontinui.model.element import Location, Region
from qontinui.model.match import Match
from qontinui.orchestration.execution_context import ExecutionContext


@pytest.fixture(autouse=True)
def button(tmp_path: Path) -> Any:
    registry.clear_all()
    path = tmp_path / "button.png"
    PILImage.new("RGB", (10, 10), "red").save(path)
    registry.register_image(
        "button",
        SimpleNamespace(name="button"),  # type: ignore[arg-type]
        file_path=str(path),
        name="button",
    )
    yield
    registry.clear_all()


@pytest.fixture
def evaluator() -> ConditionEvaluator:
    return ConditionEvaluator(ExecutionContext({}), action_context=SimpleNamespace())


@pytest.mark.parametrize("on_screen", [True, False])
async def test_image_exists_and_image_vanished_are_opposites(
    monkeypatch: pytest.MonkeyPatch, evaluator: ConditionEvaluator, on_screen: bool
):
    match = Match(target=Location(5, 5, region=Region(0, 0, 10, 10)), score=0.9)

    async def find(_self: Any, pattern: Any, _options: Any) -> FindResult:
        return FindResult(
            matches=Matches([match] if on_screen else []),
            found=on_screen,
            pattern_name=pattern.name,
        )

    monkeypatch.setattr(FindAction, "find", find)
    exists = ConditionConfig(type="image_exists", image_id="button")
    vanished = ConditionConfig(type="image_vanished", image_id="button")

    assert await evaluator.evaluate_condition(exists) is on_screen
    assert await evaluator.evaluate_condition(vanished) is not on_screen


@pytest.mark.parametrize("condition_type", ["image_exists", "image_vanished"])
class TestRefusals:
    @pytest.mark.parametrize("image_id", [None, ""])
    async def test_no_image_id(
        self, evaluator: ConditionEvaluator, condition_type: Any, image_id: str | None
    ):
        condition = ConditionConfig(type=condition_type, image_id=image_id)
        with pytest.raises(ValueError, match="Image condition requires 'image_id'"):
            await evaluator.evaluate_condition(condition)

    async def test_an_image_with_no_file_is_named(
        self, evaluator: ConditionEvaluator, condition_type: Any
    ):
        condition = ConditionConfig(type=condition_type, image_id="unregistered")
        with pytest.raises(ValueError, match="No image file.*'unregistered'"):
            await evaluator.evaluate_condition(condition)

    async def test_no_action_context(self, condition_type: Any):
        condition = ConditionConfig(type=condition_type, image_id="button")
        with pytest.raises(ValueError, match="'button' requires an action context"):
            await ConditionEvaluator(ExecutionContext({})).evaluate_condition(condition)


def test_values_that_cannot_be_compared_are_not_logged(
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level("DEBUG")
    with pytest.raises(ValueError, match="Cannot compare str and int") as error:
        compare_values("s3cret", ">", 5)
    assert "s3cret" not in caplog.text + str(error.value)
