"""The search regions a project configures limit every search for its images.

Each test loads a project configuration and searches a drawn screen with the
real matcher, through the three ways an image is looked for: as the target of an
action, by FIND_STATE and by navigation.
"""

import asyncio
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from qontinui import navigation_api, registry
from qontinui.action_executors.find_state import FindStateExecutor
from qontinui.action_executors.target_resolver import TargetResolver
from qontinui.actions import Action as Performer
from qontinui.actions import Actions
from qontinui.actions.action_result import ActionResult, ActionResultBuilder
from qontinui.actions.basic.find import Find, PatternFindOptionsBuilder
from qontinui.actions.composite.drag import DragOptionsBuilder
from qontinui.actions.find import FindAction
from qontinui.actions.find.find_options_builder import (
    CascadeContext,
    cascade_search_regions,
)
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.actions.object_collection import ObjectCollectionBuilder
from qontinui.config import Action, ImageTarget, get_typed_config
from qontinui.config.models.search import SearchOptions
from qontinui.coordinates import CoordinateService, VirtualDesktopInfo
from qontinui.exceptions import ActionExecutionError
from qontinui.find import Find as FluentFind
from qontinui.hal.factory import HALFactory
from qontinui.json_executor.config_parser import State as ConfigState
from qontinui.mock import MockModeManager
from qontinui.model.element import Image, Location, Pattern, Region
from qontinui.model.search_regions import SearchRegions
from qontinui.model.state.state_image import StateImage
from qontinui.navigation_visibility import VisualSearchError
from qontinui.wrappers.mouse import Mouse

from .test_search_region_applied_once import ICON, OTHER_ICON, FakeScreen

PRIMARY = 0
LEFT = 1  # its top-left is at (-800, 100)
MONITORS = ((0, 0, 1000, 900), (-800, 100, 800, 700))

ON_PRIMARY = (600, 550)
ON_LEFT = (-200, 550)

AROUND = (500, 450, 200, 200)  # around ON_PRIMARY, or ON_LEFT on its monitor
AROUND_ON_LEFT = (-300, 500, 200, 200)  # around ON_LEFT, absolute
ELSEWHERE = (0, 0, 200, 200)


def box(bounds: tuple[int, int, int, int], box_id: str = "r", **extra: Any) -> dict:
    x, y, width, height = bounds
    area = {"x": x, "y": y, "width": width, "height": height}
    return {"id": box_id, "name": box_id, **area, **extra}


def button(
    *on_state_image: dict, on_pattern: tuple[dict, ...] = (), **extra: Any
) -> dict:
    pattern = {"imageId": "icon", "searchRegions": list(on_pattern)}
    return {
        "id": "button",
        "name": "button",
        "patterns": [pattern],
        "threshold": 0.8,
        "searchRegions": list(on_state_image),
        **extra,
    }


@pytest.fixture(autouse=True)
def images(tmp_path):
    navigation_api.reset_for_tests()
    registry.clear_all()
    for name, pixels in (("icon", ICON), ("other", OTHER_ICON)):
        path = tmp_path / f"{name}.png"
        cv2.imwrite(str(path), pixels)
        image = Image.from_numpy(pixels.copy(), name=name)
        registry.register_image(name, image, file_path=str(path), name=name)
    yield
    navigation_api.reset_for_tests()
    registry.clear_all()


@pytest.fixture
def draw(monkeypatch):
    """Put a screen with these icons in front of every find."""

    def draw(*icons: tuple[int, int]) -> FakeScreen:
        screen = FakeScreen(icons, MONITORS)
        monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *a, **k: screen)
        monkeypatch.setattr(
            RealFindImplementation, "_create_cascade_detector", lambda *a: None
        )
        return screen

    return draw


def _context(state_image: dict, monitor: int | None) -> Any:
    state = ConfigState.model_validate(
        {"id": "b", "name": "B", "stateImages": [state_image]}
    )
    return SimpleNamespace(
        config=SimpleNamespace(state_map={"b": state}, states=[state], image_map={}),
        state_executor=object(),
        monitor_index=monitor,
        variable_context=None,
        emit_action_event=lambda *_: None,
    )


def locate(
    state_image: dict, monitor: int | None = None, **search_options: Any
) -> list[tuple[int, int]]:
    """Where an action finds the image, relative to what was captured."""
    target = ImageTarget.model_validate(
        {
            "type": "image",
            "imageIds": [state_image["id"]],
            "searchOptions": search_options or None,
        }
    )
    resolver = TargetResolver(_context(state_image, monitor))
    result = asyncio.run(resolver.locate(target))
    return [] if result is None else [(m.region.x, m.region.y) for m in result.matches]


def action_finds(state_image: dict, monitor: int | None) -> bool:
    return bool(locate(state_image, monitor))


def find_state_finds(state_image: dict, monitor: int | None) -> bool:
    action = Action(id="act", type="FIND_STATE", config={"stateIds": ["b"]})
    executor = FindStateExecutor(_context(state_image, monitor))
    return asyncio.run(executor.execute(action, get_typed_config(action)))


def navigation_finds(state_image: dict, monitor: int | None) -> bool:
    """Navigation runs the transition to a state exactly if it does not see it."""
    ran = open_state(state_image, monitor)
    return not ran


def open_state(state_image: dict, monitor: int | None) -> list[str]:
    ran: list[str] = []

    def execute_workflow(workflow_id: str, context: Any = None) -> dict[str, Any]:
        ran.append(workflow_id)
        return {"success": True}

    workflow = {"id": "a-b", "actions": [{"type": "WAIT"}]}
    transition = {"id": "a-b", "fromState": "a", "toState": "b"}
    navigation_api.load_configuration(
        {
            "states": [
                {"id": "a", "name": "A", "isInitial": True, "stateImages": []},
                {"id": "b", "name": "B", "stateImages": [state_image]},
            ],
            "transitions": [{**transition, "inlineWorkflows": [workflow]}],
        }
    )
    navigation_api.set_workflow_executor(
        SimpleNamespace(execute_workflow=execute_workflow)
    )
    try:
        navigation_api.open_states(["B"], monitor_index=monitor)
    except VisualSearchError:
        assert ran == []
        raise
    return ran


EVERY_SEARCH = pytest.mark.parametrize(
    "finds", [action_finds, find_state_finds, navigation_finds]
)


@EVERY_SEARCH
@pytest.mark.parametrize(
    "state_image, found",
    [
        pytest.param(button(), True, id="no-regions"),
        pytest.param(button(box(AROUND)), True, id="inside"),
        pytest.param(button(box(ELSEWHERE)), False, id="outside"),
        pytest.param(button(box(ELSEWHERE), box(AROUND)), True, id="in-one-of-two"),
        pytest.param(
            button(on_pattern=(box(ELSEWHERE),)), False, id="outside-the-pattern-region"
        ),
        pytest.param(
            button(box(ELSEWHERE, "s"), on_pattern=(box(AROUND, "p"),)),
            True,
            id="pattern-wins-inside",
        ),
        pytest.param(
            button(box(AROUND, "s"), on_pattern=(box(ELSEWHERE, "p"),)),
            False,
            id="pattern-wins-outside",
        ),
        pytest.param(
            button(
                box(ELSEWHERE), on_pattern=(box(ELSEWHERE),), source="web-extraction"
            ),
            True,
            id="extracted-page-box",
        ),
        pytest.param(
            button(
                box(ELSEWHERE),
                box(ELSEWHERE, "user"),
                on_pattern=(box(ELSEWHERE),),
                source="web-extraction",
            ),
            False,
            id="user-region-on-an-extracted-image",
        ),
        pytest.param(
            button(box(ELSEWHERE), on_pattern=(box(ELSEWHERE),), source="upload"),
            False,
            id="same-region-on-both-levels",
        ),
        pytest.param(button(box((900, 850, 0, 0))), True, id="without-an-area"),
        pytest.param(
            button(box(ELSEWHERE, "s"), on_pattern=(box((0, 0, 0, 0), "p"),)),
            False,
            id="without-an-area-on-the-pattern",
        ),
        pytest.param(
            button(box(ELSEWHERE, referenceImageId="other")), True, id="linked"
        ),
        pytest.param(
            button(
                box(ELSEWHERE, "s"),
                on_pattern=(
                    box(ELSEWHERE, "p"),
                    box(ELSEWHERE, "q", referenceImageId="other"),
                ),
            ),
            True,
            id="linked-on-the-winning-level",
        ),
        pytest.param(
            button(
                box(ELSEWHERE, "s", referenceImageId="other"),
                on_pattern=(box(ELSEWHERE, "p"),),
            ),
            False,
            id="linked-on-the-losing-level",
        ),
    ],
)
def test_an_image_is_searched_in_its_configured_regions(
    draw, finds, state_image, found
):
    draw(ON_PRIMARY)

    assert finds(state_image, None) is found


@EVERY_SEARCH
@pytest.mark.parametrize("monitor", [LEFT, None], ids=["monitor", "whole-desktop"])
@pytest.mark.parametrize(
    "state_image",
    [
        pytest.param(button(box(AROUND), monitors=[LEFT]), id="on-its-monitor"),
        pytest.param(button(box(AROUND_ON_LEFT)), id="absolute"),
        pytest.param(button(box(AROUND_ON_LEFT), monitors=[-1]), id="all-monitors"),
    ],
)
def test_regions_are_relative_to_the_monitor_of_the_state_image(
    draw, finds, state_image, monitor
):
    draw(ON_LEFT)

    assert finds(state_image, monitor) is True

    draw(ON_PRIMARY, (-790, 110))
    assert finds(state_image, monitor) is False


@EVERY_SEARCH
@pytest.mark.parametrize("captured", [PRIMARY, LEFT, None])
@pytest.mark.parametrize(
    "regions", [(), (box(AROUND),)], ids=["whole-monitor", "in-a-region"]
)
def test_an_image_is_searched_on_its_monitor_whichever_one_the_run_selects(
    draw, finds, regions, captured
):
    draw(ON_LEFT)
    assert finds(button(*regions, monitors=[LEFT]), captured) is True
    assert finds(button(*regions, monitors=[PRIMARY]), captured) is False


@EVERY_SEARCH
@pytest.mark.parametrize("monitors", [[-1], [PRIMARY, LEFT], [LEFT, PRIMARY]])
@pytest.mark.parametrize("place", [ON_PRIMARY, ON_LEFT])
def test_an_image_on_several_monitors_is_searched_on_all(draw, finds, monitors, place):
    draw(place)

    assert finds(button(monitors=monitors), PRIMARY) is True


@EVERY_SEARCH
def test_a_region_of_an_image_on_several_monitors_is_on_the_first(draw, finds):
    state_image = button(box(AROUND), monitors=[LEFT, PRIMARY])
    draw(ON_LEFT)
    assert finds(state_image, PRIMARY) is True

    draw(ON_PRIMARY)
    assert finds(state_image, PRIMARY) is False


@EVERY_SEARCH
def test_the_run_selects_the_monitor_of_an_image_without_one(draw, finds):
    draw(ON_LEFT)

    assert finds(button(), LEFT) is True
    assert finds(button(), PRIMARY) is False


@EVERY_SEARCH
@pytest.mark.parametrize("registered", ["button", "icon"])
def test_the_monitor_can_be_registered_with_an_image(draw, finds, registered):
    draw(ON_LEFT)
    registry.get_image_metadata("icon")["monitors"] = (
        [LEFT] if registered == "icon" else None
    )
    if registered == "button":
        icon = registry.get_image("icon")
        path = registry.get_image_metadata("icon")["file_path"]
        registry.register_image("button", icon, file_path=path, monitors=[LEFT])

    assert finds(button(), PRIMARY) is True


@pytest.mark.parametrize("finds", [find_state_finds, open_state])
@pytest.mark.parametrize(
    "state_image, cause",
    [
        (button(box(AROUND)), "does not overlap the captured screen"),
        (button(box(AROUND), monitors=[7]), "Screenshot capture failed"),
    ],
    ids=["absolute", "no-such-monitor"],
)
def test_a_region_off_the_captured_screen_is_not_an_absent_image(
    draw, finds, state_image, cause
):
    draw(ON_PRIMARY)

    with pytest.raises((ActionExecutionError, VisualSearchError), match=cause):
        finds(state_image, LEFT)


def test_monitors_that_are_no_list_of_numbers_are_refused(draw):
    draw(ON_PRIMARY)

    with pytest.raises(Exception, match="The monitors of 'button' are not valid"):
        open_state(button(monitors=["left"]), None)


def test_an_action_finds_the_copy_inside_the_region_not_a_better_one(draw):
    screen = draw((100, 100))
    worse = np.clip(ICON.astype(int) + np.indices(ICON.shape)[1] * 4 - 60, 0, 255)
    screen.draw(*ON_PRIMARY, worse.astype(np.uint8))

    # Relative to the desktop, which starts at (-800, 0)
    assert locate(button()) == [(900, 100)]
    assert locate(button(box(AROUND))) == [(1400, 550)]
    assert locate(button(box(AROUND)), searchStrategy="BEST") == [(1400, 550)]


def test_the_regions_of_the_action_win(draw):
    draw(ON_PRIMARY)
    state_image = button(box(ELSEWHERE, "s"), on_pattern=(box(ELSEWHERE, "p"),))
    around = dict(zip(("x", "y", "width", "height"), AROUND, strict=True))

    assert locate(state_image) == []
    assert locate(state_image, searchRegions=[around]) == [(1400, 550)]


def test_an_action_does_not_search_the_screen_for_a_region_without_an_area(draw):
    draw(ON_PRIMARY)
    nowhere = {"x": 0, "y": 0, "width": 0, "height": 0}
    with pytest.raises(ValueError, match="has no area"):
        locate(button(), searchRegions=[nowhere])


@EVERY_SEARCH
def test_each_pattern_has_its_own_regions(draw, finds):
    screen = draw(ON_PRIMARY)
    state_image = button()
    state_image["patterns"] = [
        {"imageId": "icon", "searchRegions": [box(ELSEWHERE, "p")]},
        {"imageId": "other", "searchRegions": [box(AROUND, "q")]},
    ]
    assert finds(state_image, None) is False

    screen.draw(*ON_PRIMARY, OTHER_ICON)
    assert finds(state_image, None) is True


def test_navigation_ignores_a_region_without_an_id(draw):
    # The runner's fallback extraction writes bare page boxes
    draw(ON_PRIMARY)
    bare = {k: v for k, v in box(ELSEWHERE).items() if k not in ("id", "name")}

    assert navigation_finds(button(bare, on_pattern=(bare,)), None)


def test_an_invalid_region_fails_the_load_and_names_the_image(draw):
    draw(ON_PRIMARY)
    with pytest.raises(
        navigation_api.NavigationConfigurationError,
        match="search regions of 'button' are not valid",
    ):
        navigation_finds(button(box((0.5, 0, 200, 200))), None)


def test_a_region_set_on_a_state_image_keeps_its_own_origin():
    # The image has a configured monitor, and no region of its own
    pattern = Pattern.from_image(Image.from_numpy(ICON.copy(), name="icon"))
    pattern.search_regions.monitor_index = LEFT
    state_image = StateImage(image=pattern)
    state_image.set_search_region(Region(*AROUND_ON_LEFT))

    regions = state_image.get_pattern().search_regions
    assert regions.get_regions_for_search() == [Region(*AROUND_ON_LEFT)]
    assert regions.monitor_index is None


async def _basic_find(state_image: StateImage) -> bool:
    options = PatternFindOptionsBuilder().set_similarity(0.8).build()
    result = ActionResultBuilder(options)
    collection = ObjectCollectionBuilder().with_images(state_image).build()
    await Find(find_action=FindAction()).perform(result, collection)
    return bool(result.build().success)


async def test_the_basic_find_uses_the_regions_of_a_state_image(draw):
    draw(ON_PRIMARY)
    state_image = StateImage(image=Image.from_numpy(ICON.copy(), name="icon"))
    assert await _basic_find(state_image)

    state_image.set_search_regions(SearchRegions([Region(*ELSEWHERE)]))
    assert not await _basic_find(state_image)

    state_image.set_search_regions(SearchRegions([Region(*AROUND)]))
    assert await _basic_find(state_image)


@pytest.mark.parametrize("size", [(0, 0), (0, 50), (50, 0), (-5, 50)], ids=str)
def test_a_region_without_an_area_is_not_the_whole_screen(size: tuple[int, int]):
    region = {"x": 1, "y": 2, "width": size[0], "height": size[1]}
    options = SearchOptions.model_validate({"searchRegions": [region]})
    with pytest.raises(ValueError, match="has no area"):
        cascade_search_regions(CascadeContext(search_options=options))


async def test_the_fluent_find_uses_the_regions_of_its_pattern(draw):
    draw(ON_LEFT)
    pattern = Pattern.from_image(Image.from_numpy(ICON.copy(), name="icon"))
    pattern.search_regions = SearchRegions([Region(*AROUND)])

    pattern.search_regions.monitor_index = LEFT
    assert (await FluentFind(pattern).execute()).found
    pattern.search_regions.monitor_index = PRIMARY
    assert not (await FluentFind(pattern).execute()).found

    around = Region(*AROUND_ON_LEFT)
    assert (await FluentFind(pattern).search_region(around).execute()).found


@pytest.fixture
def pointer(monkeypatch):
    """What the mouse did, and where, on the monitors of the drawn screen."""
    log: list[tuple[str, int, int]] = []

    class Controller:
        def __getattr__(self, name: str) -> Any:
            return lambda x, y, *_args, **_kwargs: not log.append((name, x, y))

    bounds = ((-800, 0, 1800, 900), *MONITORS)
    keys = ("left", "top", "width", "height")
    service = CoordinateService.__new__(CoordinateService)
    service._virtual_desktop = VirtualDesktopInfo.from_mss_monitors(
        [dict(zip(keys, monitor, strict=True)) for monitor in bounds]
    )
    monkeypatch.setattr(CoordinateService, "_instance", service)
    monkeypatch.setattr(MockModeManager, "is_mock_mode", lambda: False)
    monkeypatch.setattr(Mouse, "_get_controller", lambda: Controller())
    return log


def _limited(monitor: int | None, bounds: tuple[int, int, int, int]) -> StateImage:
    regions = SearchRegions([Region(*bounds)])
    regions.monitor_index = monitor
    state_image = StateImage(image=Image.from_numpy(ICON.copy(), name="icon"))
    return state_image.set_search_regions(regions)


async def _click(target: StateImage | Pattern) -> ActionResult:
    if isinstance(target, Pattern):
        return await Actions().click(target)
    return await Performer().click(target)


async def _drag(target: StateImage | Pattern) -> ActionResult:
    if isinstance(target, Pattern):
        return await Actions().drag(target, (5, 5))
    ends = [
        ObjectCollectionBuilder().with_images(target).build(),
        ObjectCollectionBuilder().with_locations(Location(5, 5)).build(),
    ]
    return await Performer().perform(DragOptionsBuilder().build(), *ends)


AS_EITHER = pytest.mark.parametrize("as_pattern", [False, True])


@AS_EITHER
@pytest.mark.parametrize("monitor, bounds", [(LEFT, AROUND), (None, AROUND_ON_LEFT)])
async def test_click_and_drag_use_the_copy_in_the_region(
    draw, pointer, as_pattern, monitor, bounds
):
    draw((100, 100), ON_LEFT)
    target = _limited(monitor, bounds)
    target = target.get_pattern() if as_pattern else target

    assert (await _click(target)).success
    assert pointer == [("mouse_click", -185, 560)]

    pointer.clear()
    assert (await _drag(target)).success
    assert pointer == [
        ("mouse_down", -185, 560),
        ("mouse_move", 5, 5),
        ("mouse_up", None, None),  # where the mouse is
    ]


@AS_EITHER
async def test_a_copy_outside_the_region_is_not_acted_on(draw, pointer, as_pattern):
    draw((100, 100))
    target = _limited(LEFT, AROUND)
    target = target.get_pattern() if as_pattern else target

    for act in (_click, _drag):
        result = await act(target)
        assert not result.success
        assert "not in its search regions" in result.output_text
    assert pointer == []
