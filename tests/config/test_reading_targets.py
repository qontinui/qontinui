"""The one model that a target is read with, which also says what is wrong with it."""

from typing import Any, get_args

import pytest
from pydantic import ValidationError

from qontinui.config import Action, TargetConfig, get_typed_config
from qontinui.config.models import targets

POINT = {"x": 1, "y": 2}
AREA = POINT | {"width": 3, "height": 4}
VIRTUAL = {"system": "virtual"}
IMAGE = {"imageIds": ["i"]}
MODELS = get_args(get_args(TargetConfig)[0])


def click(target: Any) -> Any:
    return get_typed_config(Action(id="a", type="CLICK", config={"target": target})).target


def drag_from(target: Any) -> Any:
    config = {"source": target, "destination": POINT}
    return get_typed_config(Action(id="a", type="DRAG", config=config)).source


def drag_to(target: Any) -> Any:
    config = {"source": {"type": "currentPosition"}, "destination": target}
    return get_typed_config(Action(id="a", type="DRAG", config=config)).destination


READERS = pytest.mark.parametrize("read", [click, drag_from, drag_to])


@READERS
@pytest.mark.parametrize(
    "target, model",
    [
        (IMAGE, targets.StateImageTarget),
        ({"image_ids": ["i"]}, targets.StateImageTarget),
        ({"imageId": "i"}, targets.StateImageTarget),
        (IMAGE | {"stateId": "s"}, targets.StateImageTarget),
        (IMAGE | {"searchOptions": {"similarity": 0.8}}, targets.StateImageTarget),
        ({"stateId": "s"}, targets.StateImageTarget),
        ({"region": AREA}, targets.RegionTarget),
        ({"coordinates": POINT}, targets.CoordinatesTarget),
        ({"text": "OK"}, targets.TextTarget),
        ({"stateId": "s", "stringIds": ["t"]}, targets.StateStringTarget),
        ({"stateId": "s", "stringIds": ["t"]} | IMAGE, targets.StateStringTarget),
        ({"region": None} | IMAGE, targets.StateImageTarget),
        ({"regionId": "r"}, targets.StateRegionTarget),
        ({"stateId": "s", "regionId": "r"}, targets.StateRegionTarget),
        ({"locationId": "l"}, targets.StateLocationTarget),
        ({"ref": "@e1", "role": "button"}, targets.AccessibilityTarget),
    ],
)
def test_a_target_without_a_type_is_what_its_keys_say(read: Any, target: Any, model: type):
    assert type(read(target)) is model


@pytest.mark.parametrize(
    "target, model",
    [
        ({"role": "button"}, targets.AccessibilityTarget),
        ({"name_contains": "Save"}, targets.AccessibilityTarget),
        ({"index": 1}, targets.ResultIndexTarget),
    ],
)
def test_no_key_that_tells_the_type_is_ignored(target: Any, model: type):
    assert type(click(target)) is model


@pytest.mark.parametrize("model", MODELS)
def test_a_target_with_a_type_is_read_with_the_model_of_that_type(model: type):
    everything = {
        **IMAGE,
        "imageId": "i",
        "region": AREA,
        "coordinates": POINT,
        "text": "OK",
        "stateId": "s",
        "stringIds": ["t"],
        "regionId": "r",
        "locationId": "l",
        "role": "button",
    }
    target_type = model.model_fields["type"].default  # type: ignore[attr-defined]
    target = click(everything | {"type": target_type})
    assert type(target) is model
    assert click(target) == target


@READERS
@pytest.mark.parametrize(
    "target, refusal",
    [
        (
            IMAGE | {"searchOptions": {"searchRegions": [AREA | VIRTUAL]}},
            "cannot have a system or a monitorIndex",
        ),
        (
            IMAGE | {"searchOptions": {"searchRegions": [AREA | {"width": 0}]}},
            "greater than 0",
        ),
        (IMAGE | {"searchOptions": {"maxMatches": -1}}, "greater than or equal to 0"),
        ({"coordinates": POINT | VIRTUAL}, "only screen coordinates are supported"),
        ({"region": AREA | VIRTUAL}, "only screen coordinates are supported"),
        ({"region": AREA | {"width": 0}}, "greater than 0"),
        ({"type": "region", "region": AREA | {"width": 0}}, "greater than 0"),
        ({"type": "text"}, "Field required"),
        ({"stringIds": ["t"]}, "Field required"),
    ],
)
def test_what_its_model_refuses_is_read_as_nothing_else(
    read: Any, target: Any, refusal: str
):
    with pytest.raises(ValidationError, match=refusal) as refused:
        read(target)
    assert refused.value.error_count() == 1


@READERS
@pytest.mark.parametrize(
    "target, problem",
    [
        ({}, "has none of the keys"),
        ({"junk": 1}, "has none of the keys"),
        ({"searchOptions": {}}, "has none of the keys"),
        ({"type": "picture"} | IMAGE, "'picture' is no type"),
        ({"type": None} | IMAGE, "None is no type"),
        ({"type": ["image"]} | IMAGE, "is no type"),
        ({"imageIds": None}, "has none of the keys"),
        ("Last Find Result", "an object with a type, not a str"),
        (["image"], "an object with a type, not a list"),
    ],
)
def test_a_target_that_fits_no_model_is_refused_with_the_types(
    read: Any, target: Any, problem: str
):
    with pytest.raises(ValidationError, match=problem) as refused:
        read(target)
    assert refused.value.error_count() == 1
    message = str(refused.value)
    for model in MODELS:
        assert model.model_fields["type"].default in message


def test_a_bare_place_is_a_target_only_to_drag_to():
    assert drag_to(POINT).x == 1
    for read in (click, drag_from):
        with pytest.raises(ValidationError, match="has none of the keys"):
            read(POINT)
