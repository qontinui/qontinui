"""expect() asks the same detector for visual states as the other assertions."""

import asyncio
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from qontinui_schemas.testing.assertions import AssertionStatus, BoundingBox
from qontinui_schemas.testing.environment import (
    ColorProfile,
    ElementState,
    ElementStateType,
    ElementTypeStates,
    GUIEnvironment,
    VisualSignature,
    VisualStates,
)

from qontinui.vision.environment.analyzers.states import VisualStateLearner
from qontinui.vision.verification.assertions.state import ElementState as LocalState
from qontinui.vision.verification.assertions.state import StateDetector
from qontinui.vision.verification.config import get_default_config
from qontinui.vision.verification.expect import VisionExpect

PALE, STRONG = "#C0D0F0", "#0040FF"


def _bgr(colour: str) -> tuple[int, int, int]:
    return int(colour[5:7], 16), int(colour[3:5], 16), int(colour[1:3], 16)


def _environment(element: str, **colours: str) -> GUIEnvironment:
    states = {
        name: ElementState(
            state_type=ElementStateType(name),
            visual_signature=VisualSignature(color_profile=ColorProfile(background=colour)),
        )
        for name, colour in colours.items()
    }
    return GUIEnvironment(
        visual_states=VisualStates(
            element_states={element: ElementTypeStates(element_type=element, states=states)}
        )
    )


BUTTONS = _environment("button", enabled=STRONG, disabled=PALE)


def _box(colour: str) -> np.ndarray:
    screen = np.full((60, 60, 3), 255, dtype=np.uint8)
    screen[10:50, 10:50] = _bgr(colour)
    return screen


def _is(state: str, screen: np.ndarray, environment=None, use_learned=True, at=10) -> bool:
    async def find(_screen):
        return SimpleNamespace(bounds=BoundingBox(x=at, y=at, width=40, height=40))

    async def screenshot(force: bool = False) -> np.ndarray:
        return screen

    config = get_default_config().model_copy(deep=True)
    config.wait.default_timeout = 0
    config.screenshot.capture_on_failure = False
    config.environment.use_learned_states = use_learned
    expectation = VisionExpect(SimpleNamespace(find=find), config, environment).soft()
    expectation._get_screenshot = screenshot
    result = asyncio.run(getattr(expectation, f"to_be_{state}")())
    return result.status == AssertionStatus.PASSED


def test_the_learned_colours_decide_what_is_disabled():
    assert _is("disabled", _box(PALE), BUTTONS)
    assert not _is("enabled", _box(PALE), BUTTONS)
    assert _is("enabled", _box(STRONG), BUTTONS)
    assert not _is("disabled", _box(STRONG), BUTTONS)


def test_learned_states_can_be_switched_off():
    assert _is("enabled", _box(PALE), BUTTONS, use_learned=False)
    assert _is("enabled", _box(PALE))


def _learn(**observations) -> GUIEnvironment:
    learned = asyncio.run(VisualStateLearner().analyze([], **observations))
    return GUIEnvironment(visual_states=learned)


def _checkbox(ticked: bool, size: int = 40, fill: int = 255) -> np.ndarray:
    box = np.full((size, size, 3), fill, dtype=np.uint8)
    cv2.rectangle(box, (0, 0), (size - 1, size - 1), (118, 118, 118), 2)
    if ticked:
        tick = np.array([(0.25, 0.5), (0.45, 0.7), (0.75, 0.3)]) * size
        cv2.polylines(box, [tick.astype(int)], False, (40, 40, 40), 4)
    return box


def _input(focused: bool) -> np.ndarray:
    field = np.full((40, 40, 3), 255, dtype=np.uint8)
    ring, width = ((235, 99, 37), 3) if focused else ((200, 200, 200), 1)
    cv2.rectangle(field, (0, 0), (39, 39), ring, width)
    return field


def _shown(element: np.ndarray) -> np.ndarray:
    screen = np.full((60, 60, 3), 255, dtype=np.uint8)
    screen[10:50, 10:50] = element
    return screen


@pytest.mark.parametrize("fill", [255, 205])
def test_a_tick_is_told_by_what_the_learner_saw(fill):
    sizes = (38, 40, 44)
    boxes = _learn(
        toggle_observations=[
            {
                "checked_image": _checkbox(True, size, fill),
                "unchecked_image": _checkbox(False, size, fill),
            }
            for size in sizes
        ]
    )
    assert len(boxes.visual_states.element_states["checkbox"].states) == 2
    assert _is("checked", _shown(_checkbox(True, fill=fill)), boxes)
    assert not _is("checked", _shown(_checkbox(False, fill=fill)), boxes)


def test_focus_is_told_by_what_the_learner_saw():
    fields = _learn(
        focus_observations=[
            {"focused_image": _input(True), "unfocused_image": _input(False)}
        ]
        * 3
    )
    assert _is("focused", _shown(_input(True)), fields)
    assert not _is("focused", _shown(_input(False)), fields)


def _button(colour: str, text: int | None = None, width: int = 120, chars: int = 6):
    button = np.empty((40, width, 3), dtype=np.uint8)
    button[:] = _bgr(colour)
    if text is not None:
        left = (width - 9 * chars) // 2
        for x in range(left, left + 9 * chars, 9):
            button[13:27, x : x + 5] = text
    return button


def _learn_buttons(enabled: np.ndarray, disabled: np.ndarray) -> GUIEnvironment:
    return _learn(
        click_observations=[
            {"before_image": image, "click_succeeded": works}
            for image, works in ((enabled, True), (disabled, False))
        ]
        * 3
    )


def _detect(element: np.ndarray, environment: GUIEnvironment | None = None):
    bounds = BoundingBox(x=0, y=0, width=element.shape[1], height=element.shape[0])
    detector = StateDetector(environment=environment)
    return lambda state: getattr(detector, f"is_{state}")(bounds, element)[0]


BLUE_AND_GREY = _learn_buttons(_button("#2563EB", 255), _button("#CCCCCC", 120))


@pytest.mark.parametrize("colour, text", [("#FFFFFF", 0), ("#F0F0F0", 0), ("#FFFFFF", None)])
def test_learned_buttons_do_not_decide_about_others(colour, text):
    assert _detect(_button(colour, text), BLUE_AND_GREY)("enabled")


def test_learned_buttons_decide_about_their_like():
    grey = _button("#CCCCCC", 120, width=200, chars=12)
    assert _detect(grey)("enabled")
    assert not _detect(grey, BLUE_AND_GREY)("enabled")
    assert _detect(_button("#2563EB", 255, width=200), BLUE_AND_GREY)("enabled")


def test_the_amount_of_text_does_not_disable_a_button():
    environment = _learn_buttons(_button("#FFFFFF", 0), _button("#FFFFFF", 160))
    assert _detect(_button("#FFFFFF", 0, width=300, chars=2), environment)("enabled")


def _switch(on: bool, track: str = "#374151") -> np.ndarray:
    switch = np.full((24, 44, 3), (39, 24, 17), dtype=np.uint8)
    for x in range(12, 33):
        cv2.circle(switch, (x, 12), 11, _bgr(track), -1)
    cv2.circle(switch, (32 if on else 12, 12), 9, (255, 255, 255), -1)
    return switch


def test_learned_light_boxes_do_not_decide_about_dark_ones():
    boxes = _learn(
        toggle_observations=[
            {"checked_image": _checkbox(True), "unchecked_image": _checkbox(False)}
        ]
        * 3
    )
    for environment in (boxes, None):
        assert not _detect(_button("#1F2937", width=40), environment)("checked")
        assert not _detect(_switch(False), environment)("checked")
        assert _detect(_switch(True), environment)("checked")
        assert _detect(_switch(True, "#2563EB"), environment)("checked")


def test_learned_inputs_do_not_decide_about_a_button():
    fields = _learn(
        focus_observations=[
            {"focused_image": _input(True), "unfocused_image": _input(False)}
        ]
        * 3
    )
    assert not _detect(_button("#2563EB", 255), fields)("focused")
    assert not _detect(_button("#2563EB"), fields)("focused")


@pytest.mark.parametrize("extra", ["hover", "unfocused", "unselected"])
def test_a_state_without_a_name_of_its_own_changes_no_other(extra):
    environment = _environment(
        "button", enabled="#00A000", disabled="#808080", **{extra: STRONG}
    )
    bounds = BoundingBox(x=10, y=10, width=40, height=40)
    result = StateDetector(environment=environment).detect_state(bounds, _box(STRONG))

    assert result.detected_state is not LocalState.DISABLED
    if extra == "hover":
        assert result.detected_state is LocalState.HOVERED
        assert result.confidence == 1.0
    else:
        assert result.confidence < 1.0


@pytest.mark.parametrize(
    "colour, enabled",
    [("#FFFFFF", True), ("#F0F0F0", True), ("#D4D4D4", True), ("#AAAAAA", False)],
)
def test_bright_grey_buttons_with_text_are_enabled(colour, enabled):
    button = _box(colour)
    for y in range(18, 42, 6):
        button[y : y + 3, 14:46] = 30

    assert _is("enabled", button) is enabled
    assert _is("disabled", button) is not enabled


@pytest.mark.parametrize("colour, checked", [("#0F172A", False), ("#2563EB", True)])
def test_only_a_colourful_fill_means_checked(colour, checked):
    assert _is("checked", _box(colour)) is checked


@pytest.mark.parametrize("colour", ["#FFFFFF", "#202020"])
def test_an_empty_box_is_not_checked_and_one_with_a_mark_is(colour):
    box = _box(colour)
    box[10:50, [10, 49]] = box[[10, 49], 10:50] = 128
    assert not _is("checked", box)

    box[26:34, 20:40] = 128
    assert _is("checked", box)


@pytest.mark.parametrize("state", ["enabled", "disabled", "focused", "checked"])
def test_an_element_past_the_edge_of_the_screenshot_has_no_state(state):
    assert not _is(state, _box(STRONG), at=100)
