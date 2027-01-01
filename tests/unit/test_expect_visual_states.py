"""expect() asks the same detector for visual states as the other assertions."""

import asyncio
from types import SimpleNamespace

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


def test_the_learned_colours_decide_what_is_checked():
    boxes = _environment("checkbox", checked="#000000", unchecked="#FFFFFF")
    assert _is("checked", _box("#000000"), boxes)
    assert not _is("checked", _box("#FFFFFF"), boxes)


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
