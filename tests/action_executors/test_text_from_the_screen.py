"""SET_VARIABLE with the source "ocr" reads text from the screen.

The capture and the OCR packages are fakes; no screen is read and no engine runs.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from qontinui.action_executors.base import ActionOutcome
from qontinui.action_executors.data_operations import DataOperationsExecutorAdapter
from qontinui.actions.data_operations import VariableContext
from qontinui.config import Action, get_typed_config
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.exceptions import ActionExecutionError
from qontinui.model.element import Location, Region
from qontinui.model.match import Match

from .test_mouse_targets import (
    LAST,
    Rig,
    desktop,
    location,
    plain_image,
    region,
    rig,
    state_model,
)
from .test_text_targets import SAVE, Screen, screen, state_string, strings, text
from .test_waiting_for_targets import Clock, clock

__all__ = ["clock", "desktop", "rig", "screen", "state_model", "strings"]


@pytest.fixture(autouse=True)
def variables(rig: Rig) -> VariableContext:
    rig.context.variable_context = VariableContext()
    return rig.context.variable_context


def set_from_screen(
    rig: Rig, target: dict[str, Any] | None = None, **config: Any
) -> bool | ActionOutcome:
    source = {"type": "ocr"} | ({"target": target} if target else {})
    action = Action(
        id="a1",
        type="SET_VARIABLE",
        config={"variableName": "read", "valueSource": source} | config,
    )
    executor = DataOperationsExecutorAdapter(rig.context)
    return asyncio.run(executor.execute(action, get_typed_config(action)))


def read(rig: Rig, target: dict[str, Any] | None = None, **config: Any) -> Any:
    assert set_from_screen(rig, target, **config) is True
    return rig.context.variable_context.get("read")


def image_at(x: int, y: int, width: int, height: int) -> Match:
    place = Region(x, y, width, height)
    return Match(target=Location(x=x, y=y, region=place), score=0.9)


def test_the_whole_screen_is_read_from_top_to_bottom(rig: Rig, screen: Screen):
    screen.write("Total", 300, 400)
    screen.write("12.50", 500, 403)
    screen.write("Order 7", 300, 100)
    assert read(rig) == "Order 7\nTotal 12.50"
    assert screen.captured == [None]


def test_the_monitor_of_the_run_is_read(rig: Rig, screen: Screen):
    rig.context.monitor_index = 1
    screen.write("elsewhere", 300, 400)
    screen.write("here", 300, 400, monitor=1)
    assert read(rig) == "here"


def test_only_the_text_in_the_target_is_read(rig: Rig, screen: Screen):
    # Monitor 0, whose origin is not that of the desktop
    rig.on_screen = {"on-left": image_at(300, 390, 200, 60)}
    screen.write("inside", 310, 400, monitor=0)
    screen.write("below", 310, 500, monitor=0)
    assert read(rig, plain_image("on-left")) == "inside"
    assert screen.captured == [0]


def test_a_target_on_the_whole_desktop_is_read_where_it_is(rig: Rig, screen: Screen):
    rig.on_screen = {"desktop": image_at(300, 390, 200, 60)}
    screen.write("inside", 310, 400)
    screen.write("below", 310, 500)
    assert read(rig, plain_image("desktop")) == "inside"


@pytest.mark.parametrize("monitor", [None, 1])
def test_a_region_is_absolute_whatever_monitor_is_selected(
    rig: Rig, screen: Screen, monitor: int | None
):
    rig.context.monitor_index = monitor
    screen.write("inside", 310, 400)
    screen.write("below", 310, 500)
    place = {"x": 300 - 1920, "y": 390, "width": 200, "height": 60}
    assert read(rig, {"type": "region", "region": place}) == "inside"


def test_the_last_find_result_can_be_read(rig: Rig, screen: Screen):
    rig.on_screen = {"desktop": image_at(300, 390, 200, 60)}
    screen.write("inside", 310, 400)
    assert rig.run("FIND", target=plain_image("desktop")) is True
    found = rig.context.last_action_result
    assert read(rig, LAST) == "inside"
    read(rig, plain_image("desktop"))
    assert rig.context.last_action_result is found


def test_a_text_is_read_as_its_options_say(rig: Rig, screen: Screen):
    screen.write("Total 12", 300, 400)
    target = text(r"\d+", matchType="REGEX", ocrEngine="PADDLEOCR", language="fr")
    assert read(rig, target) == "12"
    assert set(screen.loaded) == {("paddleocr", "fr")}


@pytest.mark.parametrize(
    "wanted, options, value",
    [
        (r"\d+", {"matchType": "REGEX"}, "12"),
        ("total", {"matchType": "CONTAINS"}, "Total"),
        ("tal 1", {}, "tal 1"),
    ],
)
def test_the_text_that_a_search_found_is_not_read_again(
    rig: Rig, screen: Screen, wanted: str, options: dict[str, Any], value: str
):
    screen.write("Total 12", 300, 400)
    assert read(rig, text(wanted, **options)) == value
    assert screen.captured == [None]


def test_the_string_of_a_state_that_was_found_is_read(
    rig: Rig, screen: Screen, strings: Any
):
    strings(SAVE)
    screen.write("Please Save it", 300, 400)
    assert read(rig, state_string("save")) == "Save"
    assert screen.captured == [None]


def test_the_last_text_that_was_found_is_read(rig: Rig, screen: Screen):
    screen.write("Total 12", 300, 400)
    assert rig.run("FIND", target=text(r"\d+", matchType="REGEX")) is True
    assert read(rig, LAST) == "12"


def test_lines_that_are_left_out_are_logged(
    rig: Rig, screen: Screen, caplog: pytest.LogCaptureFixture
):
    screen.write("sure", 300, 100, confidence=0.5)
    assert read(rig) == "sure"
    assert "threshold" not in caplog.text
    screen.write("doubtful", 300, 200, confidence=0.49)
    screen.write("a guess", 300, 300, confidence=0.1)
    assert read(rig) == "sure"
    assert "lacks 2 of 3 lines" in caplog.text
    assert "below the threshold of 0.5" in caplog.text


def test_the_target_is_waited_for(rig: Rig, screen: Screen, clock: Clock):
    on_screen = rig.on_screen = {}
    screen.write("inside", 310, 400)
    clock.at(1.0, lambda: on_screen.update(desktop=image_at(300, 390, 200, 60)))
    assert read(rig, plain_image("desktop", timeout=5000)) == "inside"
    assert clock.elapsed == 1.0


def test_the_type_applies_to_the_text(rig: Rig, screen: Screen):
    screen.write("42", 300, 400)
    assert read(rig, type="number") == 42


def test_a_screen_without_text_gives_an_empty_one(rig: Rig):
    assert read(rig) == ""


def test_a_value_wins_over_the_screen(rig: Rig, screen: Screen):
    assert read(rig, value="given") == "given"
    assert screen.captured == []


@pytest.mark.parametrize("problem", ["capture_error", "ocr_error"])
def test_a_screen_that_cannot_be_read_is_not_an_empty_text(
    rig: Rig, screen: Screen, problem: str
):
    setattr(screen, problem, "it broke")
    with pytest.raises(ActionExecutionError, match="Could not read .*it broke"):
        set_from_screen(rig)
    assert not rig.context.variable_context.exists("read")


@pytest.mark.parametrize("target", [None, text("Total")], ids=["screen", "text"])
def test_a_mock_run_has_no_text_to_read(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, target: dict[str, Any] | None
):
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", True)
    with pytest.raises(ActionExecutionError, match="a mock run has no screen"):
        set_from_screen(rig, target)
    assert not rig.context.variable_context.exists("read")


def test_a_target_that_is_not_there_fails(rig: Rig, screen: Screen):
    outcome = set_from_screen(rig, plain_image("off-screen"))
    assert isinstance(outcome, ActionOutcome) and not outcome
    assert "off-screen" in str(outcome.error)
    assert outcome.did_nothing
    assert screen.captured == []
    assert not rig.context.variable_context.exists("read")


@pytest.mark.parametrize(
    "target",
    [
        location("absolute"),
        {"type": "coordinates", "coordinates": {"x": 30, "y": 40}},
        region("empty"),
    ],
    ids=["location", "coordinates", "empty-region"],
)
def test_a_target_without_area_cannot_be_read(
    rig: Rig, screen: Screen, target: dict[str, Any]
):
    with pytest.raises(ActionExecutionError, match="has no area"):
        set_from_screen(rig, target)
    assert screen.captured == []


def test_the_source_target_is_refused():
    source = {"type": "target", "target": LAST}
    action = Action(
        id="a1", type="SET_VARIABLE", config={"variableName": "x", "valueSource": source}
    )
    with pytest.raises(ValueError, match="'expression', 'ocr' or 'clipboard'"):
        get_typed_config(action)
