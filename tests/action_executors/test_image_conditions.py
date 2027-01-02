"""Image conditions search the screen exactly as FIND does."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qontinui import registry
from qontinui.action_executors.control_flow import ControlFlowExecutorAdapter
from qontinui.action_executors.delegating_executor import DelegatingActionExecutor
from qontinui.config import Action, get_typed_config

from .test_mouse_targets import (
    Rig,
    configure,
    desktop,
    files,
    match_at,
    plain_image,
    rig,
    state_image,
    state_model,
)

__all__ = ["configure", "desktop", "files", "rig", "state_model"]

CONDITIONS = pytest.mark.parametrize("condition_type", ["image_exists", "image_vanished"])


def _if(condition_type: str, image_id: str) -> Action:
    return Action(
        id="if",
        type="IF",
        config={
            "condition": {"type": condition_type, "imageId": image_id},
            "thenActions": [],
        },
    )


def run(rig: Rig, action: Action) -> tuple[bool, dict[str, Any]]:
    """Run a control flow action: whether it succeeded, and what it reported."""
    events: list[dict[str, Any]] = []
    rig.context.emit_action_event = lambda _type, _id, _ok, data: events.append(data)
    executor = ControlFlowExecutorAdapter(rig.context)
    success = bool(asyncio.run(executor.execute(action, get_typed_config(action))))
    [event] = events
    return success, event


def searched(rig: Rig) -> list[tuple[str, float, int | None]]:
    """What was searched for since the last call: name, similarity, monitor."""
    searches = [
        (name, similarity, monitor)
        for (name, similarity), monitor in zip(
            rig.searches, rig.searched_monitors, strict=True
        )
    ]
    rig.searches.clear()
    rig.searched_monitors.clear()
    return searches


@CONDITIONS
@pytest.mark.parametrize("registered", [True, False])
@pytest.mark.parametrize(
    "image_id, expected",
    [
        ("button", [("light", 0.6, 0), ("dark", 0.55, 0)]),
        ("plain", [("light", 0.85, 1)]),
        ("dark", [("dark", 0.85, 1)]),
    ],
    ids=["state-image", "state-image-without-settings", "image"],
)
def test_if_and_find_search_the_same_images(
    rig: Rig,
    configure: Any,
    condition_type: str,
    registered: bool,
    image_id: str,
    expected: list[tuple[str, float, int | None]],
):
    configure(
        state_image(
            "button",
            "light",
            {"imageId": "dark", "similarity": 0.55},
            threshold=0.6,
            monitors=[0],
        ),
        state_image("plain", "light"),
        registered=registered,
    )
    rig.context.monitor_index = 1
    rig.on_screen = {}

    assert rig.run("FIND", target=plain_image(image_id)) is False
    assert searched(rig) == expected
    success, event = run(rig, _if(condition_type, image_id))
    assert searched(rig) == expected
    assert success
    assert event["condition_result"] is (condition_type == "image_vanished")


def test_an_if_searches_an_image_of_the_configuration(rig: Rig, configure: Any):
    configure(state_image("button", "light", threshold=0.6), registered=False)
    rig.on_screen = {"light": match_at(300, 400)}
    success, event = run(rig, _if("image_exists", "button"))
    assert (success, event["condition_result"]) == (True, True)
    assert [search[:2] for search in searched(rig)] == [("light", 0.6)]


@CONDITIONS
def test_a_state_image_is_seen_by_its_second_pattern(
    rig: Rig, configure: Any, condition_type: str
):
    configure(state_image("button", "light", "dark"), registered=False)
    rig.on_screen = {"dark": match_at(300, 400)}
    _, event = run(rig, _if(condition_type, "button"))
    assert event["condition_result"] is (condition_type == "image_exists")


def test_a_condition_leaves_the_last_find_result(rig: Rig):
    assert rig.run("FIND", target=plain_image("desktop")) is True
    found = rig.context.last_action_result
    run(rig, _if("image_exists", "off-screen"))
    assert rig.context.last_action_result is found


@CONDITIONS
def test_an_if_fails_when_the_search_failed(rig: Rig, condition_type: str):
    rig.errors = {"desktop": "capture broke"}
    success, event = run(rig, _if(condition_type, "desktop"))
    assert not success
    assert "capture broke" in str(event)


@CONDITIONS
@pytest.mark.parametrize("patterns", [("nowhere",), ("nowhere", "light")])
def test_an_if_fails_when_an_image_has_no_file(
    rig: Rig, configure: Any, condition_type: str, patterns: tuple[str, ...]
):
    configure(state_image("button", *patterns), registered=False)
    rig.on_screen = {}
    success, event = run(rig, _if(condition_type, "button"))
    assert not success
    assert "no image file" in str(event).lower()


@CONDITIONS
def test_an_if_cannot_tell_when_one_image_was_never_loaded(
    rig: Rig, configure: Any, condition_type: str
):
    configure(state_image("button", "light", "nowhere"))
    # A host lists only the images that it could load
    registry.register_state_image_patterns("button", ["light"])
    rig.on_screen = {}
    success, event = run(rig, _if(condition_type, "button"))
    assert not success
    assert "Could not tell whether" in str(event) and "'nowhere'" in str(event)


@CONDITIONS
def test_an_if_searches_an_image_that_only_the_registry_lists(
    rig: Rig, configure: Any, condition_type: str
):
    configure(state_image("button", "light"))
    registry.register_state_image_patterns("button", ["light", "dark"])
    rig.on_screen = {"dark": match_at(300, 400)}
    success, event = run(rig, _if(condition_type, "button"))
    assert success
    assert event["condition_result"] is (condition_type == "image_exists")


@CONDITIONS
def test_an_if_searches_the_other_images_when_one_cannot_be_read(
    rig: Rig, configure: Any, files: dict[str, str], condition_type: str
):
    Path(files["light"]).write_text("no image")
    configure(state_image("button", "light", "dark"))
    rig.on_screen = {"dark": match_at(300, 400)}
    success, event = run(rig, _if(condition_type, "button"))
    assert success
    assert event["condition_result"] is (condition_type == "image_exists")

    rig.on_screen = {}
    success, event = run(rig, _if(condition_type, "button"))
    assert not success
    assert "Could not tell whether" in str(event) and "'light'" in str(event)


@CONDITIONS
def test_an_if_names_its_only_image_when_it_cannot_be_read(
    rig: Rig, configure: Any, files: dict[str, str], condition_type: str
):
    Path(files["light"]).write_text("no image")
    configure(state_image("button", "light"))
    success, event = run(rig, _if(condition_type, "button"))
    assert not success
    assert f"image 'light' ({files['light']}): Could not extract" in str(event)


@CONDITIONS
def test_a_while_loop_fails_when_the_search_failed(rig: Rig, condition_type: str):
    rig.errors = {"desktop": "capture broke"}
    loop = Action(
        id="loop",
        type="LOOP",
        config={
            "loopType": "WHILE",
            "condition": {"type": condition_type, "imageId": "desktop"},
            "actions": [],
            "maxIterations": 3,
        },
    )
    success, event = run(rig, loop)
    assert not success
    assert "capture broke" in str(event)
    assert event["iterations_completed"] == 0


def test_a_dispatched_condition_searches_with_the_executor_s_context(rig: Rig):
    executor = DelegatingActionExecutor(SimpleNamespace(workflows=[]))
    executor.context.monitor_index = 1

    outcome = asyncio.run(executor.run_action(_if("image_exists", "desktop")))

    assert outcome.success
    assert searched(rig) == [("desktop", 0.85, 1)]
