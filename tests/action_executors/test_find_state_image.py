"""FIND_STATE_IMAGE finds images of one state as FIND does."""

from __future__ import annotations

from typing import Any

import pytest

from qontinui.action_executors import get_executor_class
from qontinui.action_executors.vision import VisionActionExecutor

from .test_mouse_targets import (
    LAST,
    Rig,
    box,
    configure,
    desktop,
    files,
    match_at,
    rig,
    state_image,
    state_model,
)
from .test_waiting_for_targets import Clock, clock

__all__ = ["clock", "configure", "desktop", "files", "rig", "state_model"]


def find(rig: Rig, *image_ids: str, state_id: str = "s", **options: Any) -> bool:
    config: dict[str, Any] = {"stateId": state_id, "imageIds": list(image_ids)}
    if options:
        config["searchOptions"] = options
    return rig.run("FIND_STATE_IMAGE", **config)


@pytest.fixture(autouse=True)
def menu(configure: Any) -> None:
    regions = [box(100, 200, 40, 20), box(300, 200, 40, 20)]
    configure(
        state_image("menu", "light", monitors=[0], searchRegions=regions, threshold=0.6),
        state_image("panel", "dark"),
    )


def test_the_images_of_the_state_are_found_for_the_next_action(rig: Rig):
    assert get_executor_class("FIND_STATE_IMAGE") is VisionActionExecutor
    rig.on_screen = {"dark": match_at(300, 400)}
    assert find(rig, "menu", "panel") is True
    assert rig.searches == [("light", 0.6), ("dark", 0.85)]
    assert rig.context.matches_found == 1
    assert rig.run("CLICK", target=LAST) is True
    assert rig.mouse.moves == [(300 - 1920, 400)]


def test_an_image_of_a_pattern_is_one_of_the_state(rig: Rig):
    rig.on_screen = {"dark": match_at(300, 400)}
    assert find(rig, "dark") is True


def test_it_fails_when_no_image_is_shown(rig: Rig):
    rig.on_screen = {}
    assert find(rig, "menu") is False
    assert rig.context.last_action_result is None


def test_it_waits_as_long_as_its_options_say(rig: Rig, clock: Clock):
    rig.on_screen = {}
    clock.at(1.0, lambda: rig.on_screen.update(dark=match_at(300, 400)))
    assert find(rig, "panel", timeout=5000) is True
    assert clock.elapsed == 1.0


def test_it_uses_the_defined_regions(rig: Rig):
    assert find(rig, "menu", useDefinedRegion=True) is True
    assert rig.searches == []
    assert rig.run("CLICK", target=LAST) is True
    assert rig.mouse.moves == [(-1800, 910)]


@pytest.mark.parametrize(
    "state_id, image_id, reason",
    [
        ("t", "menu", "there is no state 't'"),
        ("s", "other", "state 'S' has no image other"),
    ],
)
def test_an_image_that_is_not_of_the_state_is_named(
    rig: Rig, state_id: str, image_id: str, reason: str
):
    reported: list[Any] = []
    rig.context.emit_action_event = lambda *event: reported.append(event)
    assert find(rig, "menu", image_id, state_id=state_id) is False
    assert rig.searches == []
    [(_, _, _, details)] = reported
    assert reason in details["error"]
