"""Regions and locations that move with an image are acted on where the image is."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from qontinui.json_executor import JSONRunner
from qontinui.json_executor.config_parser import StateLocation

from ..cli.test_cli_execution import (
    BUTTON_CENTRE,
    FakeInput,
    FakeScreen,
    mouse,
    workflow,
    write_config,
)

__all__ = ["mouse"]

Spec = dict[str, Any]
# The button is found at (300, 200) and is 40x30. Every place was drawn elsewhere.
DRAWN_REGION = {"bounds": {"x": 10, "y": 20, "width": 8, "height": 6}}
DRAWN_LOCATION = {"x": 14, "y": 23}
DRAWN = (14, 23)
IMAGES = [
    {"id": "shown", "name": "", "patterns": [{"id": "p", "imageId": "button"}]},
    {"id": "broken", "name": "", "patterns": [{"id": "q", "imageId": "missing"}]},
]


@pytest.fixture
def runners() -> Iterator[list[JSONRunner]]:
    loaded: list[JSONRunner] = []
    yield loaded
    for runner in loaded:
        runner.cleanup()


def act_on(
    kind: str, place: Spec, path: Path, runners: list[JSONRunner], act: str = "CLICK"
) -> list[str]:
    """Act on a place of a state, and tell the failures."""
    drawn = DRAWN_REGION if kind == "Region" else DRAWN_LOCATION
    places = [{"id": "place", "name": "Place", **drawn, **place}]
    state = {
        "id": "s1",
        "name": "Start",
        "isInitial": True,
        "stateImages": IMAGES,
        f"{kind.lower()}s": places,
    }
    target = {"type": f"state{kind}", f"{kind.lower()}Id": "place"}
    action = {"id": "a", "type": act, "config": {"target": target}}
    runner = JSONRunner(
        write_config(path / "config.json", [workflow(action)], states=[state])
    )
    runners.append(runner)
    assert runner.load_configuration()
    assert runner.config is not None
    summary = runner.execute_workflow(runner.config.workflow_map["wf"])
    return [error["error"] for error in summary["errors"]]


CORNER = {"percentW": 0.0, "percentH": 1.0}


@pytest.mark.parametrize(
    "kind, place, at",
    [
        # The size of the drawing says nothing
        ("Region", {"referenceImageId": "shown"}, BUTTON_CENTRE),
        (
            "Region",
            {"referenceImageId": "shown", "offsetX": 5, "offsetY": -7},
            (325, 208),
        ),
        ("Region", {"referenceImageId": "shown", "position": CORNER}, (300, 230)),
        ("Location", {"referenceImageId": "shown", "position": CORNER}, (300, 230)),
        ("Location", {"referenceImageId": "shown", "position": CORNER, "offsetX": 5}, (305, 230)),
        ("Location", {"referenceImageId": "shown"}, BUTTON_CENTRE),
        ("Location", {"referenceImageId": "shown", "percentW": 0, "percentH": 0}, (300, 200)),
        ("Location", {"referenceImageId": "shown", **CORNER, "offsetX": 5}, (305, 230)),
        (
            "Location",
            {"referenceImageId": "shown", "percentW": 1, "percentH": 0, "position": CORNER},
            (300, 230),
        ),
        ("Location", {"referenceImageId": "shown", "offsetY": 5}, (320, 220)),
        # Drawn on the screen
        ("Region", {"offsetX": 5, "position": CORNER}, DRAWN),
        ("Location", {"offsetY": 5, "position": CORNER}, DRAWN),
        ("Region", {"referenceImageId": "shown", "fixed": True, "offsetX": 5}, DRAWN),
        ("Location", {"referenceImageId": "shown", "fixed": True, "offsetX": 5}, DRAWN),
    ],
)
def test_a_click_lands_where_the_place_is(
    tmp_path: Path,
    mouse: FakeInput,
    runners: list[JSONRunner],
    kind: str,
    place: Spec,
    at: tuple[int, int],
):
    assert act_on(kind, place, tmp_path, runners) == []
    assert mouse.clicks == [at]


@pytest.mark.parametrize(
    "kind, place, reason",
    [
        ("Region", {"referenceImageId": "pending"}, "'place' is linked to image 'pending'"),
        ("Location", {"referenceImageId": "pending"}, "'place' is linked to image 'pending'"),
        ("Region", {"referenceImageId": "broken"}, "No image file to search for"),
    ],
)
def test_a_place_that_cannot_be_located_is_not_clicked(
    tmp_path: Path,
    mouse: FakeInput,
    runners: list[JSONRunner],
    kind: str,
    place: Spec,
    reason: str,
):
    [error] = act_on(kind, place, tmp_path, runners)

    assert reason in error
    assert mouse.clicks == []


@pytest.mark.parametrize(
    "place, warns",
    [
        ({"referenceImageId": "shown"}, True),
        ({"referenceImageId": "shown", "offsetX": 5}, True),
        ({"referenceImageId": "shown", "position": CORNER}, False),
        ({"referenceImageId": "shown", "percentW": 0, "percentH": 0}, False),
        ({"referenceImageId": "shown", "fixed": True}, False),
        ({}, False),
    ],
)
def test_a_linked_location_without_a_position_is_named_once(
    tmp_path: Path,
    mouse: FakeInput,
    runners: list[JSONRunner],
    caplog: pytest.LogCaptureFixture,
    place: Spec,
    warns: bool,
):
    assert act_on("Location", place, tmp_path, runners) == []
    warnings = [m for m in caplog.messages if "gives no position" in m]
    assert len(warnings) == warns
    assert all("'place'" in m and "'shown'" in m for m in warnings)


@pytest.mark.parametrize(
    "position",
    [
        {"position": {"percentW": 2, "percentH": 0}},
        {"percentW": 2, "percentH": 0},
        {"percentW": 0.5},
        {"percentH": 0.5},
        {"percentW": 0.5, "position": CORNER},
        {"position": {"percentW": 0.5}},
        {"position": {"percentH": 0.5}},
    ],
)
def test_a_position_that_is_not_valid_is_refused(position: Spec):
    with pytest.raises(ValidationError):
        StateLocation.model_validate({"id": "l", "referenceImageId": "shown", **position})


def test_an_empty_position_is_the_centre():
    place = StateLocation.model_validate({"id": "l", "position": {}})
    assert place.position is not None
    assert (place.position.percent_w, place.position.percent_h) == (0.5, 0.5)


@pytest.mark.parametrize("act", ["CLICK", "FIND"])
@pytest.mark.parametrize("kind", ["Region", "Location"])
def test_a_place_whose_image_is_not_on_screen_is_not_there(
    tmp_path: Path,
    mouse: FakeInput,
    runners: list[JSONRunner],
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    act: str,
):
    blank = Image.new("RGB", (800, 600), "grey")
    monkeypatch.setattr(FakeScreen, "capture_screen", lambda *_, **__: blank)
    place = {"referenceImageId": "shown", "offsetX": 1}

    [error] = act_on(kind, place, tmp_path, runners, act)

    assert f"the state{kind} target was not found: place" in error
    assert mouse.clicks == []
