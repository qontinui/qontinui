"""A failed action says what went wrong, not only that it failed."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from qontinui import navigation_api
from qontinui.action_executors import DelegatingActionExecutor, accessibility_action
from qontinui.action_executors.base import ActionOutcome
from qontinui.config import Action

from .test_mouse_targets import (
    Rig,
    configure,
    desktop,
    files,
    image,
    plain_image,
    region,
    rig,
    state_image,
    state_model,
)

__all__ = ["configure", "desktop", "files", "rig", "state_model"]

HERE = {"type": "currentPosition"}
AT = {"type": "coordinates", "coordinates": {"x": 1, "y": 2}}


def outcome_of(rig: Rig, action_type: str, **config: Any) -> ActionOutcome:
    executor = DelegatingActionExecutor(SimpleNamespace(workflows=[]))
    rig.context.emit_action_event = executor.context.emit_action_event
    executor.context = rig.context
    action = Action(id="a1", type=action_type, config=config)
    return asyncio.run(executor.run_action(action))


def reason(rig: Rig, action_type: str, **config: Any) -> str:
    outcome = outcome_of(rig, action_type, **config)
    assert not outcome.success
    return str(outcome.error)


@pytest.mark.parametrize(
    "action_type", ["CLICK", "MOUSE_MOVE", "MOUSE_DOWN", "MOUSE_UP", "SCROLL", "FIND"]
)
@pytest.mark.parametrize("target", [image("off-screen"), plain_image("off-screen")])
def test_a_target_that_is_not_there_is_named(rig: Rig, action_type: str, target: Any):
    config = {"direction": "up"} if action_type == "SCROLL" else {}

    said = reason(rig, action_type, target=target, **config)

    assert f"the {target['type']} target was not found: off-screen" in said


def test_a_button_is_released_although_the_target_is_not_there(rig: Rig):
    outcome = outcome_of(rig, "MOUSE_UP", target=image("off-screen"))

    assert [event for event, *_ in rig.mouse.log] == ["up"]
    # So another attempt would not be the first
    assert not outcome.did_nothing


def test_a_target_that_does_not_vanish(rig: Rig):
    said = reason(
        rig, "VANISH", target=plain_image("desktop"), maxWaitTime=20, pollInterval=1
    )

    assert "still there after 0.02s" in said


def test_a_highlight_that_is_not_drawn(rig: Rig, monkeypatch: pytest.MonkeyPatch):
    def show(self: Any) -> None:
        raise RuntimeError("Nothing can be highlighted in headless mode")

    monkeypatch.setattr(
        "qontinui.action_executors.highlight_overlay.HighlightOverlay.show",
        show,
        raising=False,
    )

    assert "headless mode" in reason(rig, "HIGHLIGHT", target=region("absolute"))


@pytest.mark.parametrize(
    "refused, action_type, config, said",
    [
        ("move", "MOUSE_MOVE", {"target": AT}, "mouse_move"),
        ("move", "CLICK", {"target": AT}, "mouse_move"),
        ("move", "SCROLL", {"target": AT, "direction": "up"}, "mouse_move"),
        ("move", "DRAG", {"source": AT, "destination": AT}, "mouse_move"),
        ("down", "CLICK", {"target": HERE}, "left button"),
        ("down", "MOUSE_DOWN", {"target": AT}, "left button"),
        ("down", "DRAG", {"source": AT, "destination": AT}, "left button"),
        ("up", "MOUSE_UP", {}, "left button"),
        ("up", "MOUSE_UP", {"target": AT}, "left button"),
        ("up", "CLICK", {"target": AT}, "left button"),
        ("up", "DRAG", {"source": AT, "destination": AT}, "left button"),
        ("scroll", "SCROLL", {"direction": "up"}, "scrolling up"),
        ("click", "TYPE", {"text": "x", "clickTarget": AT}, "mouse_click"),
    ],
)
def test_a_device_that_refuses_is_a_failure(
    rig: Rig, refused: str, action_type: str, config: dict[str, Any], said: str
):
    setattr(rig.mouse, refused, lambda *_args, **_kwargs: False)

    assert said in reason(rig, action_type, **config)


def test_a_button_is_released_when_a_click_is_interrupted(rig: Rig):
    def wait(_seconds: float) -> None:
        if rig.mouse.log and rig.mouse.log[-1][0] == "down":
            raise RuntimeError("interrupted")

    rig.context.time.wait = wait

    assert "interrupted" in reason(rig, "CLICK", target=AT)
    assert rig.mouse.log[-1][0] == "up"


def test_a_state_that_is_not_on_screen(rig: Rig, configure: Any):
    configure(state_image("button", "light"))
    navigation_api.reset_for_tests()
    try:
        navigation_api.load_configuration(
            {
                "states": [
                    {
                        "id": "s",
                        "name": "S",
                        "stateImages": [state_image("button", "light")],
                    }
                ]
            }
        )
        rig.on_screen = {}
        said = reason(rig, "FIND_STATE", stateIds=["s"])
    finally:
        navigation_api.reset_for_tests()

    assert "none of these states is on screen: s" in said


def test_a_refused_accessibility_click(rig: Rig, monkeypatch: pytest.MonkeyPatch):
    async def refuse(_result: Any, _hal: Any) -> Any:
        return SimpleNamespace(handled=True, success=False, wait_after_s=0.0)

    monkeypatch.setattr(accessibility_action, "try_accessibility_click", refuse)

    rig.context.hal_container = object()
    rig.context.last_action_result = object()

    assert "accessibility_click" in reason(rig, "CLICK")
