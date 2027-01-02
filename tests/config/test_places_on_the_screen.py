"""The places that an action names are those of qontinui-schemas, in screen coordinates."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from qontinui.config import (
    Action,
    Coordinates,
    Region,
    SearchOptions,
    get_typed_config,
)
from qontinui.config.models import MatchAdjustment

POINT = {"x": 1, "y": 2}
AREA = POINT | {"width": 30, "height": 40}
SOURCE = {"type": "currentPosition"}

PLACES = pytest.mark.parametrize(
    "action_type, place, config",
    [
        ("CLICK", POINT, lambda p: {"target": {"type": "coordinates", "coordinates": p}}),
        ("CLICK", AREA, lambda p: {"target": {"type": "region", "region": p}}),
        ("MOUSE_DOWN", POINT, lambda p: {"coordinates": p}),
        ("MOUSE_UP", POINT, lambda p: {"coordinates": p}),
        ("DRAG", POINT, lambda p: {"source": SOURCE, "destination": p}),
        ("DRAG", AREA, lambda p: {"source": SOURCE, "destination": p}),
        ("SCREENSHOT", AREA, lambda p: {"region": p}),
    ],
)


def load(action_type: str, config: dict[str, Any]) -> Any:
    return get_typed_config(Action(id="a", type=action_type, config=config))


def test_a_search_takes_the_places_that_the_library_exports():
    options = SearchOptions(
        search_regions=[Region(**AREA)],
        adjustment=MatchAdjustment(target_offset=Coordinates(**POINT)),
    )
    assert options.search_regions == [Region(**AREA)]


@PLACES
def test_a_place_in_screen_coordinates_is_read(action_type: str, place: Any, config: Any):
    for given in (place, place | {"system": "screen"}):
        read = load(action_type, config(given)).model_dump(mode="json", exclude_none=True)
        assert str(given)[1:-1] in str(read)


@PLACES
@pytest.mark.parametrize(
    "system",
    [
        {"system": "monitor_relative", "monitorIndex": 1},
        {"system": "virtual"},
        {"monitorIndex": 1},
    ],
)
def test_a_place_in_another_system_is_refused(
    action_type: str, place: Any, config: Any, system: dict[str, Any]
):
    with pytest.raises(ValidationError, match="only screen coordinates are supported"):
        load(action_type, config(place | system))


@pytest.mark.parametrize("target_type", ["image", "text"])
@pytest.mark.parametrize(
    "options",
    [
        {"searchRegions": [AREA | {"system": "monitor_relative", "monitorIndex": 1}]},
        {"adjustment": {"targetOffset": POINT | {"system": "virtual"}}},
    ],
)
def test_a_search_in_another_system_is_refused(target_type: str, options: dict[str, Any]):
    target = {"type": target_type, "imageIds": ["i"], "text": "OK", "searchOptions": options}
    with pytest.raises(ValidationError, match="cannot have a system or a monitorIndex"):
        load("CLICK", {"target": target})


@pytest.mark.parametrize("size", [{"width": 0}, {"height": 0}, {"width": -1}])
def test_a_region_without_an_area_is_no_place_to_drag_to(size: dict[str, int]):
    with pytest.raises(ValidationError, match="greater than 0"):
        load("DRAG", {"source": SOURCE, "destination": AREA | size})


def test_the_exported_schema_has_one_model_of_each():
    exported = Path(__file__).parents[2] / "schemas" / "qontinui-schemas.json"
    assert "__geometry__" not in json.dumps(json.loads(exported.read_text("utf-8")))
