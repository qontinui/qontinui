"""The search regions a project configures limit every search for its images.

Each test loads a project configuration and searches a drawn screen with the
real matcher, through the three ways an image is looked for: as the target of an
action, by FIND_STATE and by navigation.
"""

import asyncio
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from qontinui import navigation_api, registry
from qontinui.action_executors.find_state import FindStateExecutor
from qontinui.action_executors.target_resolver import TargetResolver
from qontinui.action_executors.vision import VisionActionExecutor
from qontinui.actions import Action as Performer
from qontinui.actions import Actions
from qontinui.actions.action_result import ActionResult, ActionResultBuilder
from qontinui.actions.basic.find import Find, PatternFindOptionsBuilder
from qontinui.actions.composite.drag import DragOptionsBuilder
from qontinui.actions.find import FindAction, FindOptions, undecided
from qontinui.actions.find.find_options_builder import (
    CascadeContext,
    CascadedRegions,
    cascade_search_regions,
)
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.actions.find.state_image_find import find_state_images
from qontinui.actions.find.where_to_search import where_to_search
from qontinui.actions.object_collection import ObjectCollectionBuilder
from qontinui.actions.screen_points import find_on_screen
from qontinui.config import Action, ImageTarget, get_typed_config
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.config.models.search import SearchOptions
from qontinui.config_exceptions import NavigationConfigurationError
from qontinui.configured_search import SearchedMonitors, monitor_to_search
from qontinui.coordinates import CoordinateService, VirtualDesktopInfo
from qontinui.exceptions import ActionExecutionError
from qontinui.find import Find as FluentFind
from qontinui.find import FindImage, search_frame
from qontinui.find.backends.cascade import CascadeDetector
from qontinui.hal import config as hal_config
from qontinui.hal.config import HALConfig
from qontinui.hal.factory import HALFactory
from qontinui.json_executor.config_parser import MatchSettingsConfig
from qontinui.json_executor.config_parser import State as ConfigState
from qontinui.linked_regions import UnplacedRegionError
from qontinui.mock import MockModeManager
from qontinui.model.element import Image, Location, Pattern, Region
from qontinui.model.match import Match as ModelMatch
from qontinui.model.search_regions import SearchRegions
from qontinui.model.state.state_image import StateImage
from qontinui.navigation_visibility import (
    ImageSearcher,
    VisualSearchError,
    loaded_image_searches,
)
from qontinui.reporting import EventCollector, EventType
from qontinui.wrappers.find_wrapper import FindWrapper
from qontinui.wrappers.mouse import Mouse

from .test_search_region_applied_once import (
    ICON,
    OTHER_ICON,
    FakeScreen,
    FixedBackend,
    H,
    W,
    _noise,
)

PRIMARY = 0
LEFT = 1  # its top-left is at (-800, 100)
type Images = Sequence[dict]

RIGHT = 2  # its top-left is at (1000, 0)
MONITORS = ((0, 0, 1000, 900), (-800, 100, 800, 700))
THREE_MONITORS = (*MONITORS, (1000, 0, 800, 900))

PANEL = _noise(150, 120, seed=7)  # an image with room for the icon

FRAME = _noise(450, 400, seed=8)  # and one with room for that

ON_PRIMARY = (600, 550)
ON_LEFT = (-200, 550)
ON_RIGHT = (1400, 550)

AROUND = (500, 450, 200, 200)  # around ON_PRIMARY, or ON_LEFT on its monitor
AROUND_ON_LEFT = (-300, 500, 200, 200)  # around ON_LEFT, absolute
ELSEWHERE = (0, 0, 200, 200)
COPY = (900, 850)  # not in any of these


def box(bounds: tuple[int, int, int, int], box_id: str = "r", **extra: Any) -> dict:
    x, y, width, height = bounds
    numbers = {"x": x, "y": y, "width": width, "height": height}
    return {"id": box_id, "name": box_id, **numbers, **extra}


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
    for name, pixels in (
        ("icon", ICON),
        ("other", OTHER_ICON),
        ("panel", PANEL),
        ("frame", FRAME),
    ):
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

    def draw(
        *icons: tuple[int, int],
        monitors: tuple[tuple[int, int, int, int], ...] = MONITORS,
    ) -> FakeScreen:
        screen = FakeScreen(icons, monitors)
        monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *a, **k: screen)
        monkeypatch.setattr(
            RealFindImplementation, "_create_cascade_detector", lambda *a: None
        )
        return screen

    return draw


def _states(state_image: dict, same_state: Images, other_state: Images) -> list[dict]:
    """State B with the image, and state C, which is loaded after it."""
    states = [{"id": "b", "name": "B", "stateImages": [state_image, *same_state]}]
    if other_state:
        states.append({"id": "c", "name": "C", "stateImages": list(other_state)})
    return states


def _context(
    state_image: dict,
    monitor: int | None,
    same_state: Images = (),
    other_state: Images = (),
) -> Any:
    states = [
        ConfigState.model_validate(state)
        for state in _states(state_image, same_state, other_state)
    ]
    state_map = {state.id: state for state in states}
    return SimpleNamespace(
        config=SimpleNamespace(state_map=state_map, states=states, image_map={}),
        matches_found=0,
        state_executor=object(),
        monitor_index=monitor,
        variable_context=None,
        emit_action_event=lambda *_: None,
    )


def locate(
    state_image: dict,
    monitor: int | None = None,
    same_state: Images = (),
    other_state: Images = (),
    **search_options: Any,
) -> list[tuple[int, int]]:
    """Where an action finds the image, relative to what was captured."""
    target = ImageTarget.model_validate(
        {
            "type": "image",
            "imageIds": [state_image["id"]],
            "searchOptions": search_options or None,
        }
    )
    resolver = TargetResolver(_context(state_image, monitor, same_state, other_state))
    result = asyncio.run(resolver.locate(target))
    return [] if result is None else [(m.region.x, m.region.y) for m in result.matches]


def action_finds(state_image: dict, monitor: int | None, **others: Images) -> bool:
    return bool(locate(state_image, monitor, **others))


def find_state_finds(
    state_image: dict,
    monitor: int | None,
    search_options: dict | None = None,
    **others: Images,
) -> bool:
    config = {"stateIds": ["b"], "searchOptions": search_options}
    action = Action(id="act", type="FIND_STATE", config=config)
    executor = FindStateExecutor(_context(state_image, monitor, **others))
    return asyncio.run(executor.execute(action, get_typed_config(action)))


def navigation_finds(state_image: dict, monitor: int | None, **others: Images) -> bool:
    """Navigation runs the transition to a state exactly if it does not see it."""
    ran = open_state(state_image, monitor, **others)
    return not ran


def open_state(
    state_image: dict,
    monitor: int | None,
    same_state: Images = (),
    other_state: Images = (),
) -> list[str]:
    ran: list[str] = []

    def execute_workflow(workflow_id: str, context: Any = None) -> dict[str, Any]:
        ran.append(workflow_id)
        return {"success": True}

    # Navigation starts from C if it sees that one
    transitions = [
        {
            "id": f"{start}-b",
            "fromState": start,
            "toState": "b",
            "inlineWorkflows": [{"id": f"{start}-b", "actions": [{"type": "WAIT"}]}],
        }
        for start in (["a", "c"] if other_state else ["a"])
    ]
    navigation_api.load_configuration(
        {
            "states": [
                {"id": "a", "name": "A", "isInitial": True, "stateImages": []},
                *_states(state_image, same_state, other_state),
            ],
            "transitions": transitions,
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


def panel(*regions: dict, image_id: str = "panel", **extra: Any) -> dict:
    """A StateImage that is large enough to have the icon in it."""
    return {
        "id": image_id,
        "name": image_id,
        "patterns": [{"imageId": "panel"}],
        "threshold": 0.8,
        "searchRegions": list(regions),
        **extra,
    }


def anchor(*regions: dict) -> dict:
    """A second small StateImage."""
    return panel(*regions, image_id="other", patterns=[{"imageId": "other"}])


def frame() -> dict:
    """A StateImage with room for the panel, which covers a part of it."""
    return panel(image_id="frame", patterns=[{"imageId": "frame"}], threshold=0.7)


def link(image_id: str = "panel", region_id: str = "linked") -> dict:
    """A linked region. Its own place is where the image is not."""
    return box(ELSEWHERE, region_id, referenceImageId=image_id)


LINKED = pytest.mark.parametrize(
    "linked",
    [
        pytest.param(button(link()), id="linked"),
        pytest.param(button(link(), box(ELSEWHERE)), id="next-to-a-region"),
        pytest.param(
            button(box(ELSEWHERE), on_pattern=(link(),)), id="linked-on-the-pattern"
        ),
        pytest.param(
            button(box((0, 0, 0, 0), referenceImageId="panel")), id="without-an-area"
        ),
    ],
)
OWNER = pytest.mark.parametrize("owner", ["same_state", "other_state"])


def put(screen: FakeScreen, corner: tuple[int, int], *, icon: bool = True) -> None:
    """Draw the panel, with the icon in it or not."""
    screen.draw(*corner, PANEL)
    if icon:
        screen.draw(corner[0] + 50, corner[1] + 50, ICON)


def outcome(
    finds: Callable[..., bool],
    state_image: dict,
    monitor: int | None = None,
    **others: Images,
) -> bool | str:
    """Whether the image is found, or why that could not be told."""
    try:
        return finds(state_image, monitor, **others)
    except (VisualSearchError, ActionExecutionError) as e:
        return str(e)


@EVERY_SEARCH
@LINKED
def test_a_linked_region_follows_its_image(draw, pointer, finds, linked):
    others = {"other_state": [panel()]}  # which is loaded later
    for place in ((550, 500), (-700, 300)):
        put(draw(COPY), place)
        assert finds(linked, None, **others) is True
        # In any state that uses the shared panel, so it does not identify one
        assert finds(linked, None, same_state=[panel(shared=True)]) is True
        put(draw(COPY), place, icon=False)
        assert finds(linked, None, **others) is False


@EVERY_SEARCH
@LINKED
def test_it_is_unknown_where_an_image_is_if_the_linked_one_is_not_on_screen(
    draw, pointer, finds, linked
):
    draw(COPY)
    for others in (
        {"other_state": [panel()]},
        {"same_state": [panel(shared=True)]},
        {"other_state": [panel(link("other")), anchor()]},
    ):
        why = outcome(finds, linked, **others)
        assert isinstance(why, str) and "linked to image 'panel'" in why


@LINKED
def test_a_state_is_not_shown_if_the_linked_image_that_identifies_it_is_absent(
    draw, pointer, linked
):
    draw(COPY)
    for images_of_state in ([panel()], [panel(link("other")), anchor()]):
        for finds in (find_state_finds, navigation_finds):
            assert outcome(finds, linked, same_state=images_of_state) is False
        why = outcome(action_finds, linked, same_state=images_of_state)
        assert isinstance(why, str) and "linked to image 'panel'" in why


@EVERY_SEARCH
def test_the_other_regions_are_searched_without_the_linked_image(draw, pointer, finds):
    draw(ON_PRIMARY)
    state_image = button(link(), box(AROUND))
    assert finds(state_image, None, other_state=[panel()]) is True


@EVERY_SEARCH
def test_a_chain_of_links_follows_the_last_image(draw, pointer, finds):
    """The panel that counts is the one in the frame."""
    others = {"other_state": [panel(link("frame")), frame()]}
    for icon in (True, False):
        screen = draw()
        put(screen, (-780, 120), icon=not icon)
        screen.draw(400, 400, FRAME)
        put(screen, (450, 450), icon=icon)
        assert finds(button(link()), None, **others) is icon


@EVERY_SEARCH
def test_an_image_can_be_linked_to_one_whose_links_go_in_a_circle(draw, pointer, finds):
    others = [panel(link("other"), box((500, 450, 300, 300))), anchor(link())]
    for icon in (True, False):
        put(draw(COPY), (550, 500), icon=icon)
        assert finds(button(link()), None, other_state=others) is icon


@EVERY_SEARCH
@OWNER
@pytest.mark.parametrize(
    "state_image, others, circle",
    [
        pytest.param(button(link("button")), [], "'button' -> 'button'", id="self"),
        pytest.param(
            button(link()),
            [panel(link("button"))],
            "'button' -> 'panel' -> 'button'",
            id="two",
        ),
        pytest.param(
            button(link()),
            [panel(link("other")), anchor(link("button"))],
            "'button' -> 'panel' -> 'other' -> 'button'",
            id="three",
        ),
    ],
)
def test_links_in_a_circle_are_reported(
    draw, pointer, finds, state_image, others, circle, owner
):
    screen = draw(ON_PRIMARY)
    screen.draw(100, 100, OTHER_ICON)
    why = outcome(finds, state_image, **{owner: others})
    assert isinstance(why, str) and circle in why


@EVERY_SEARCH
def test_a_link_that_leads_nowhere_is_reported(draw, pointer, finds):
    draw(ON_PRIMARY).draw(100, 100, OTHER_ICON)
    # "other" is the ID of an image file, but of no StateImage here
    for image_id in ("pending", "other"):
        why = outcome(finds, button(link(image_id)))
        assert isinstance(why, str) and f"linked to image '{image_id}'" in why

    no_file = panel(patterns=[{"imageId": "missing"}])
    why = outcome(finds, button(link()), other_state=[no_file])
    assert isinstance(why, str) and "linked to image 'panel'" in why


def test_a_linked_region_off_the_monitors_of_its_image_has_no_place(
    draw, three_monitors
):
    put(draw(monitors=THREE_MONITORS), (1300, 500))  # on RIGHT
    for more in ((), (box(ELSEWHERE),)):
        state_image = button(link(), *more, monitors=[PRIMARY, LEFT])
        for finds in (action_finds, find_state_finds, navigation_finds):
            why = outcome(finds, state_image, other_state=[panel()])
            assert isinstance(why, str) and "has no room" in why


@pytest.mark.parametrize("more", [(), (box(ELSEWHERE),)], ids=["alone", "and-more"])
async def test_the_find_of_state_images_reports_a_link_off_their_monitors(
    draw, three_monitors, more
):
    load(button(link(), *more, monitors=[PRIMARY, LEFT]), panel())
    state_image = registry.get_state_image("button")
    assert state_image is not None
    options = FindOptions(similarity=0.8)

    put(draw(monitors=THREE_MONITORS), (1300, 500))  # on RIGHT
    [found] = await find_state_images(FindAction(), [state_image], options)
    assert not found.found
    assert "has no room" in (found.debug_data or {})["error"]

    put(draw(monitors=THREE_MONITORS), (300, 500))  # on PRIMARY
    [found] = await find_state_images(FindAction(), [state_image], options)
    assert found.found


@EVERY_SEARCH
@pytest.mark.parametrize("corner", [(-75, 500), (-30, 500)], ids=["across", "on-one"])
def test_a_linked_region_can_lie_across_two_monitors_of_its_image(
    draw, three_monitors, finds, corner
):
    """The panel does both times. The icon in it does only the first time."""
    put(draw(monitors=THREE_MONITORS), corner)
    state_image = button(link(), monitors=[PRIMARY, LEFT])
    assert outcome(finds, state_image, other_state=[panel()]) is True


@EVERY_SEARCH
@pytest.mark.parametrize("more", [(), (box(ELSEWHERE),)], ids=["alone", "and-more"])
def test_a_place_that_cannot_hold_the_image_is_no_place(draw, pointer, finds, more):
    put(draw(ON_PRIMARY), (-700, 300))  # The panel is on another monitor
    state_image = button(link(), *more, monitors=[PRIMARY])
    why = outcome(finds, state_image, other_state=[panel(monitors=[LEFT])])
    assert isinstance(why, str) and "has no room" in why

    screen = draw()
    put(screen, (550, 500), icon=False)
    screen.draw(100, 100, OTHER_ICON)
    why = outcome(finds, panel(link("other"), *more), other_state=[anchor()])
    assert isinstance(why, str) and "has no room" in why


@EVERY_SEARCH
def test_regions_of_a_monitor_and_linked_ones_are_searched_together(
    draw, pointer, finds
):
    state_image = button(box(AROUND), link(), monitors=[LEFT, PRIMARY])
    others = {"other_state": [panel(monitors=[PRIMARY])]}
    put(draw(COPY), (550, 300))
    assert finds(state_image, None, **others) is True
    put(draw(COPY, ON_LEFT), (550, 300), icon=False)
    assert finds(state_image, None, **others) is True
    put(draw(COPY, ON_PRIMARY), (550, 300), icon=False)  # AROUND, on the other one
    assert finds(state_image, None, **others) is False


def test_an_action_gets_the_place_on_the_monitor_of_the_linked_image(draw, pointer):
    put(draw((-790, 110), COPY), (-700, 300))
    others = [panel(monitors=[LEFT])]
    # Relative to the whole desktop, whose left edge is at -800
    assert locate(button(link()), other_state=others) == [(150, 350)]


def test_the_regions_of_an_action_win_over_linked_ones(draw, pointer):
    draw(ON_PRIMARY)
    for bounds, found in ((AROUND, [ON_PRIMARY]), (ELSEWHERE, [])):
        x, y, width, height = bounds
        region = {"x": x, "y": y, "width": width, "height": height}
        assert (
            locate(
                button(link()),
                PRIMARY,
                other_state=[panel()],
                searchRegions=[region],
            )
            == found
        )
        options = {"searchRegions": [region]}
        others = {"other_state": [panel()]}
        assert find_state_finds(button(link()), PRIMARY, options, **others) is bool(
            found
        )


def test_every_look_of_an_action_finds_the_linked_image_again(draw, pointer):
    resolver = TargetResolver(_context(button(link()), PRIMARY, [panel()]))
    target = ImageTarget.model_validate({"type": "image", "imageIds": ["button"]})
    draw(COPY)
    with pytest.raises(VisualSearchError, match="'panel'"):
        asyncio.run(resolver.locate(target))
    for x, y in ((550, 500), (100, 600)):
        put(draw(COPY), (x, y))
        result = asyncio.run(resolver.locate(target))
        assert result is not None
        region = result.matches[0].region
        assert (region.x, region.y) == (x + 50, y + 50)


@pytest.mark.parametrize("returns", [True, False])
def test_vanish_waits_until_the_linked_image_can_be_seen(draw, pointer, returns):
    """What disappears together with its linked image is not known to be gone."""
    context = _context(button(link()), None, [panel()])
    failures: list[Any] = []
    context.emit_action_event = lambda *args: failures.append(args)
    looks: list[float] = []

    def wait(seconds: float) -> None:
        looks.append(seconds)
        if returns:
            put(draw(COPY), (550, 500), icon=False)

    start = datetime(2026, 1, 1)
    context.update_last_action_result = lambda *_: None
    context.wait = wait
    context.time = SimpleNamespace(now=lambda: start + timedelta(seconds=sum(looks)))
    target = {"type": "image", "imageIds": ["button"]}
    config = {"target": target, "maxWaitTime": 2000, "pollInterval": 500}
    action = Action(id="act", type="VANISH", config=config)

    draw(COPY)
    executor = VisionActionExecutor(context)
    vanished = asyncio.run(executor.execute(action, get_typed_config(action)))
    assert vanished is returns, failures
    assert len(looks) == (1 if returns else 4)
    assert returns or "linked to image 'panel'" in str(failures)


def test_vanish_does_not_wait_for_an_image_that_has_no_file(draw, pointer):
    """Only a linked region can get a place later."""
    patterns = [{"imageId": "icon"}, {"imageId": "missing"}]
    context = _context(button(patterns=patterns), None)
    now = datetime(2026, 1, 1)
    waits: list[float] = []

    def wait(seconds: float) -> None:
        nonlocal now
        waits.append(seconds)
        now += timedelta(minutes=5)

    context.wait = wait
    context.time = SimpleNamespace(now=lambda: now)
    context.emit_action_event = lambda *_: None
    context.update_last_action_result = lambda *_: None
    target = {"type": "image", "imageIds": ["button"]}
    action = Action(id="act", type="VANISH", config={"target": target})
    draw()
    executor = VisionActionExecutor(context)
    assert not asyncio.run(executor.execute(action, get_typed_config(action)))
    assert waits == []


@pytest.fixture
def searched(monkeypatch) -> list[str]:
    """The names of the images that were searched for."""
    names: list[str] = []
    find = FindAction.find

    async def recorded(
        self: FindAction, pattern: Any, options: Any, *limit: int
    ) -> Any:
        names.extend(
            p.name for p in (pattern if isinstance(pattern, list) else [pattern])
        )
        return await find(self, pattern, options, *limit)

    monkeypatch.setattr(FindAction, "find", recorded)
    return names


@pytest.fixture
def asked(monkeypatch) -> list[tuple[str, FindOptions]]:
    """The name of each image that a find was asked for, and the options of the find."""
    asked: list[tuple[str, FindOptions]] = []
    find = FindAction.find

    async def recorded(
        self: FindAction, pattern: Any, options: Any, *limit: int
    ) -> Any:
        asked.append((pattern.name, options))
        return await find(self, pattern, options, *limit)

    monkeypatch.setattr(FindAction, "find", recorded)
    return asked


def the_icon(**on_pattern: Any) -> list[dict]:
    return [{"imageId": "icon", **on_pattern}]


@EVERY_SEARCH
@pytest.mark.parametrize(
    "state_image, expected",
    [
        pytest.param(
            button(patterns=the_icon(similarity=0.7)),
            {"similarity": 0.7},
            id="similarity-of-the-pattern",
        ),
        pytest.param(button(), {"similarity": 0.8}, id="threshold-of-the-state-image"),
        pytest.param(
            button(threshold=None), {"similarity": 0.85}, id="without-a-similarity"
        ),
        pytest.param(
            button(threshold=7), {"similarity": 1.0}, id="threshold-above-the-range"
        ),
        pytest.param(
            button(box(ELSEWHERE, "s"), on_pattern=(box(AROUND, "p"),)),
            {
                "search_regions": [Region(500, 450, 200, 200)],
                "search_regions_are_absolute": True,
            },
            id="regions-of-the-pattern",
        ),
        pytest.param(
            button(box(AROUND)),
            {
                "search_regions": [Region(500, 450, 200, 200)],
                "search_regions_are_absolute": True,
            },
            id="regions-of-the-state-image",
        ),
        pytest.param(
            button(link(), box(ELSEWHERE)),
            {
                "search_regions": [Region(0, 0, 200, 200), Region(550, 500, 150, 120)],
                "search_regions_are_absolute": True,
            },
            id="linked-region",
        ),
        pytest.param(
            button(link(), box(AROUND), monitors=[LEFT]),
            {
                "monitor_index": LEFT,
                "search_regions": [Region(-300, 550, 200, 200)],
                "search_regions_are_absolute": True,
            },
            id="linked-region-off-the-monitor-of-the-image",
        ),
        pytest.param(
            button(box(AROUND), monitors=[LEFT]),
            {
                "monitor_index": LEFT,
                "search_regions": [Region(500, 450, 200, 200)],
                "search_regions_monitor": LEFT,
            },
            id="one-monitor",
        ),
        pytest.param(
            button(monitors=[LEFT, PRIMARY]),
            {"monitor_index": None, "only_monitors": (LEFT, PRIMARY)},
            id="two-monitors",
        ),
        pytest.param(
            button(monitors=[-1]), {"monitor_index": None}, id="every-monitor"
        ),
    ],
)
def test_every_search_asks_the_find_for_the_same(
    draw, pointer, asked, finds, state_image, expected
):
    put(draw(), (550, 500))
    outcome(finds, state_image, PRIMARY, other_state=[panel()])

    options = [options for name, options in asked if name == "icon"]
    assert options
    defaults: dict[str, Any] = {"similarity": 0.8, "monitor_index": PRIMARY}
    assert options == [FindOptions(**defaults | expected)] * len(options)


@EVERY_SEARCH
@pytest.mark.parametrize("registered", ["button", "icon"])
def test_every_search_asks_for_the_monitor_registered_for_an_image(
    draw, asked, finds, registered
):
    draw(ON_LEFT)
    icon = registry.get_image("icon")
    path = registry.get_image_metadata("icon")["file_path"]
    registry.register_image(
        registered, icon, file_path=path, name=registered, monitors=[LEFT]
    )
    assert finds(button(), PRIMARY) is True

    options = [options for name, options in asked if name == "icon"]
    assert options
    expected = FindOptions(similarity=0.8, monitor_index=LEFT)
    assert options == [expected] * len(options)


@EVERY_SEARCH
def test_a_threshold_that_is_not_a_number_is_refused(draw, asked, finds):
    """It would look like a valid one and find nothing."""
    draw(ON_PRIMARY)
    with pytest.raises(Exception, match="image 'icon' is not a number: nan"):
        finds(button(threshold=float("nan")), None)
    assert asked == []


def test_find_state_reports_such_a_threshold_like_any_image_it_cannot_search(draw):
    draw(ON_PRIMARY)
    broken = panel(image_id="broken", threshold=float("nan"))
    assert find_state_finds(button(), None, same_state=[broken]) is True

    context = _context(button(), None, other_state=[broken])
    events: list[tuple] = []
    context.emit_action_event = lambda *event: events.append(event)
    config = {"stateIds": ["b", "c"]}
    action = Action(id="act", type="FIND_STATE", config=config)
    with pytest.raises(ActionExecutionError, match="state 'C' image 'broken'"):
        asyncio.run(
            FindStateExecutor(context).execute(action, get_typed_config(action))
        )
    [failure] = events
    assert "is not a number: nan" in str(failure)


@EVERY_SEARCH
def test_a_threshold_can_be_a_number_in_a_string(draw, finds):
    draw(ON_PRIMARY)
    assert finds(button(threshold="0.8"), None) is True


@EVERY_SEARCH
def test_an_image_without_pixels_does_not_hide_another_one(draw, tmp_path, finds):
    broken = tmp_path / "broken.png"
    broken.write_text("no image")
    image = Image.from_numpy(OTHER_ICON.copy(), name="broken")
    registry.register_image("broken", image, file_path=str(broken), name="broken")
    draw(ON_PRIMARY)

    patterns = [{"imageId": "broken"}, {"imageId": "icon"}]
    assert outcome(finds, button(patterns=patterns)) is True


@EVERY_SEARCH
def test_an_image_that_was_never_registered_is_not_an_absent_one(draw, finds):
    registry.register_state_image_patterns("button", ["icon"])
    draw()

    patterns = [{"imageId": "icon"}, {"imageId": "unregistered"}]
    why = outcome(finds, button(patterns=patterns))
    assert isinstance(why, str) and "unregistered" in why


@EVERY_SEARCH
def test_images_with_the_same_link_share_one_search_for_it(
    draw, pointer, searched, finds
):
    put(draw(COPY), (550, 500), icon=False)
    if finds is action_finds:
        pattern = {"imageId": "icon"}
        patterns = [pattern, {"imageId": "other"}]
        assert (
            finds(button(link(), patterns=patterns), None, other_state=[panel()])
            is False
        )
    else:
        many = [{**button(link()), "id": f"b{i}", "name": f"b{i}"} for i in range(40)]
        why = outcome(finds, button(link()), same_state=many, other_state=[panel()])
        assert why is False
    looks = 2 if finds is navigation_finds else 1  # It checks the other states too
    assert 1 <= searched.count("panel") <= looks


def load(*state_images: dict) -> None:
    states = [
        {"id": "s", "name": "S", "isInitial": True, "stateImages": list(state_images)}
    ]
    navigation_api.load_configuration({"states": states, "transitions": []})


async def _library_finds(picture: Any = None) -> list[tuple[bool, str]]:
    """What each find of the library says about the loaded button."""
    state_image = registry.get_state_image("button")
    assert state_image is not None
    pattern = state_image.get_pattern()
    fluent = await FluentFind(pattern).similarity(0.8).screenshot(picture).execute()
    outcomes = [(fluent.found, "; ".join(fluent.metadata.get("errors", [])))]
    if picture is None:
        result = await Actions().find(pattern)
        outcomes.append((result.success, result.output_text))
        looked = await FindWrapper().find(pattern)
        outcomes.append((looked.found, (looked.debug_data or {}).get("error", "")))
    options = FindOptions(similarity=0.8, image=picture)
    [found] = await find_state_images(FindAction(), [state_image], options)
    outcomes.append((found.found, (found.debug_data or {}).get("error", "")))
    return outcomes


@pytest.mark.parametrize("more", [(), (box(ELSEWHERE),)], ids=["alone", "and-more"])
async def test_the_finds_of_the_library_follow_the_linked_image(draw, pointer, more):
    load(button(link(), *more), panel())
    put(draw(COPY), (-700, 300))
    assert await _library_finds() == [(True, "")] * 4

    put(draw(COPY), (-700, 300), icon=False)
    assert await _library_finds() == [(False, "")] * 4

    draw(COPY)
    for found, why in await _library_finds():
        assert not found
        assert "linked to image 'panel'" in why


@pytest.mark.parametrize("more", [(), (box(ELSEWHERE),)], ids=["alone", "and-more"])
async def test_the_linked_image_is_searched_for_in_the_picture(monkeypatch, more):
    def no_screen(*_: Any, **__: Any) -> None:
        raise AssertionError("the screen was captured")

    monkeypatch.setattr(HALFactory, "get_screen_capture", no_screen)
    monkeypatch.setattr(CoordinateService, "get_instance", no_screen)
    monkeypatch.setattr(
        RealFindImplementation, "_create_cascade_detector", lambda *_: None
    )
    load(button(link(), *more, monitors=[LEFT]), panel(monitors=[LEFT]))

    screen = FakeScreen([COPY])
    put(screen, (550, 500))
    assert await _library_finds(screen.desktop) == [(True, "")] * 2
    put(screen, (550, 500), icon=False)
    assert await _library_finds(screen.desktop) == [(False, "")] * 2
    for found, why in await _library_finds(FakeScreen([COPY]).desktop):
        assert not found
        assert "linked to image 'panel'" in why


@pytest.fixture
def no_display(monkeypatch) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise RuntimeError("no display")

    monkeypatch.setattr(HALFactory, "get_screen_capture", fail)
    monkeypatch.setattr(CoordinateService, "get_instance", fail)


@pytest.mark.parametrize("more", [(), (box(ELSEWHERE),)], ids=["alone", "and-more"])
async def test_a_mocked_find_needs_no_display(monkeypatch, no_display, more):
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", True)
    load(button(link(), *more, monitors=[LEFT]), panel(monitors=[LEFT]))
    for found, why in await _library_finds():
        assert found, why


async def test_a_find_says_why_it_had_nothing_to_search(draw, no_display):
    load(button(link()), panel())
    for found, why in [*await _library_finds(), *await _library_finds("nope")]:
        assert not found
        assert "nothing to search" in why


def test_an_action_says_why_it_had_nothing_to_search(draw, no_display):
    draw(ON_PRIMARY)
    why = outcome(action_finds, button(link()), other_state=[panel()])
    assert isinstance(why, str) and "no display" in why


@EVERY_SEARCH
def test_a_place_outside_a_capture_of_one_monitor_is_not_searched(
    draw, pointer, monkeypatch, finds
):
    """With multi-monitor support off, only the primary monitor is captured."""
    config = HALConfig(enable_multi_monitor=False)
    monkeypatch.setattr(hal_config, "_config", config)
    state_image = button(link(), box(ELSEWHERE))
    screen = draw()
    screen.config = config
    put(screen, (-700, 300))
    why = outcome(finds, state_image, other_state=[panel(monitors=[LEFT])])
    assert isinstance(why, str) and "has no room" in why

    screen = draw()
    screen.config = config
    put(screen, (550, 500))
    assert finds(state_image, None, other_state=[panel()]) is True


async def test_the_given_find_action_searches_for_the_linked_image(draw, pointer):
    class Recorder(FindAction):
        names: list[str] = []

        async def find(self, pattern: Any, options: Any) -> Any:
            patterns = pattern if isinstance(pattern, list) else [pattern]
            self.names.extend(p.name for p in patterns)
            return await super().find(pattern, options)

    load(button(link()), panel())
    put(draw(COPY), (550, 500))
    state_image = registry.get_state_image("button")
    assert state_image is not None
    options = FindOptions(similarity=0.8)
    [found] = await find_state_images(Recorder(), [state_image], options)
    assert found.found
    assert "panel" in Recorder.names


async def test_a_link_is_not_looked_up_in_an_earlier_configuration(draw, pointer):
    put(draw(), (550, 500))
    load(button(link()), panel())
    load(button(link()))
    for found, why in await _library_finds():
        assert not found
        assert "no StateImage" in why

    broken = {"id": "x", "name": "X", "stateImages": "none"}
    good = {"id": "s", "name": "S", "stateImages": [button()]}
    with pytest.raises(NavigationConfigurationError):
        navigation_api.load_configuration({"states": [good, broken, good]})
    assert registry.get_state_image("button") is None

    load(button(name="first"), button(name="second"))
    loaded = registry.get_state_image("button")
    assert loaded is not None and loaded.name == "first"
    registry.clear_all()
    assert registry.get_state_image("button") is None


def test_regions_with_a_link_cannot_be_searched_by_mistake():
    regions = SearchRegions([Region(*AROUND)])
    regions.linked_images = ["panel"]
    regions.linked_from = "button"
    for linked in (regions, SearchRegions(regions)):
        assert (linked.linked_images, linked.linked_from) == (["panel"], "button")
        assert not linked.is_empty()
        for read in (
            linked.get_regions_for_search,
            lambda linked=linked: linked.get_regions(fixed=False),
            lambda linked=linked: linked.get_regions(fixed=True),
            lambda linked=linked: linked.get_fixed_if_defined_or_random_region(False),
            lambda linked=linked: CascadedRegions.stored(linked),
        ):
            with pytest.raises(VisualSearchError, match="'panel'"):
                read()

    copied = SearchRegions(regions)
    copied.set_fixed_region(Region(*ELSEWHERE))
    assert copied.get_regions_for_search() == [Region(*ELSEWHERE)]
    # The link stays unplaced, so an empty list here would mean the whole screen
    copied.regions = []
    assert copied.get_regions(fixed=False) == [Region(*ELSEWHERE)]
    copied = SearchRegions(regions)
    copied.set_regions([])
    assert copied.is_empty()
    assert SearchRegions(regions).clear().is_empty()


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
def test_an_image_on_several_monitors_is_not_found_on_another_one(draw, finds):
    draw(ON_RIGHT, monitors=THREE_MONITORS)

    assert finds(button(monitors=[PRIMARY, LEFT]), PRIMARY) is False


def test_an_action_locates_nothing_for_an_image_drawn_only_on_another_monitor(draw):
    draw(ON_RIGHT, monitors=THREE_MONITORS)

    assert locate(button(monitors=[PRIMARY, LEFT]), PRIMARY) == []


# Where an icon is on a capture of THREE_MONITORS, which starts at (-800, 0)
CAPTURED_ON_PRIMARY = (1400, 550)
CAPTURED_ON_LEFT = (600, 550)
CAPTURED_ON_RIGHT = (2200, 550)

SEVERAL = pytest.mark.parametrize(
    "monitors", [[PRIMARY, LEFT], [LEFT, PRIMARY]], ids=["0-1", "1-0"]
)


@SEVERAL
@pytest.mark.parametrize(
    "icons, places",
    [
        ((ON_PRIMARY,), [CAPTURED_ON_PRIMARY]),
        ((ON_LEFT,), [CAPTURED_ON_LEFT]),
        ((ON_RIGHT, ON_LEFT), [CAPTURED_ON_LEFT]),
        ((ON_RIGHT,), []),
    ],
    ids=["on-the-first", "on-the-second", "on-another-and-the-second", "on-another"],
)
def test_an_image_on_several_monitors_is_found_where_it_is_on_them(
    draw, monitors, icons, places
):
    draw(*icons, monitors=THREE_MONITORS)

    assert locate(button(monitors=monitors), PRIMARY) == places
    for finds in (find_state_finds, navigation_finds):
        assert finds(button(monitors=monitors), PRIMARY) is bool(places)


def test_an_image_across_two_of_its_monitors_is_found(draw):
    draw((-W // 2, 400), monitors=THREE_MONITORS)  # half on LEFT, half on PRIMARY

    for monitors in ([PRIMARY, LEFT], [LEFT, PRIMARY]):
        state_image = button(monitors=monitors)
        # Once, although it lies in more than one of the searched areas
        assert locate(state_image) == [(800 - W // 2, 400)]
        for finds in (action_finds, find_state_finds, navigation_finds):
            assert finds(state_image, None) is True


@EVERY_SEARCH
@SEVERAL
@pytest.mark.parametrize(
    "corner",
    [(1000 - W // 2, 400), (-400, 100 - H // 2)],
    ids=["another-monitor", "no-monitor"],
)
def test_an_image_that_reaches_off_its_monitors_is_not_found(
    draw, finds, monitors, corner
):
    draw(corner, monitors=THREE_MONITORS)
    assert finds(button(monitors=monitors), None) is False
    # It is there
    assert len(locate(button(monitors=[-1]))) == 1


@EVERY_SEARCH
@pytest.mark.parametrize(
    "monitors",
    [[-1], None, [PRIMARY, -1], [-1, PRIMARY], [PRIMARY, LEFT, -1]],
    ids=str,
)
def test_an_image_on_every_monitor_is_found_on_any(draw, finds, monitors):
    draw(ON_RIGHT, monitors=THREE_MONITORS)
    state_image = button() if monitors is None else button(monitors=monitors)

    assert finds(state_image, None) is True
    assert locate(state_image) == [CAPTURED_ON_RIGHT]


@EVERY_SEARCH
@pytest.mark.parametrize(
    "monitors, on_it, off_it, place",
    [
        ([RIGHT], ON_RIGHT, ON_PRIMARY, (400, 550)),
        ([PRIMARY, PRIMARY], ON_PRIMARY, ON_RIGHT, (600, 550)),
    ],
    ids=["one", "one-twice"],
)
def test_an_image_on_one_monitor_is_searched_on_a_capture_of_it(
    draw, finds, monitors, on_it, off_it, place
):
    """Its matches are relative to that monitor, as before."""
    draw(on_it, monitors=THREE_MONITORS)
    assert finds(button(monitors=monitors), None) is True
    assert locate(button(monitors=monitors)) == [place]

    draw(off_it, monitors=THREE_MONITORS)
    assert finds(button(monitors=monitors), None) is False


@EVERY_SEARCH
@SEVERAL
def test_a_region_is_cut_to_the_monitors_of_its_image(draw, finds, monitors):
    # Relative to the first monitor of the image, and from PRIMARY onto RIGHT
    across = {PRIMARY: (500, 450, 1100, 200), LEFT: (1300, 350, 1100, 200)}
    state_image = button(box(across[monitors[0]]), monitors=monitors)

    draw(ON_RIGHT, monitors=THREE_MONITORS)
    assert finds(state_image, None) is False
    # Without the monitors, the same place is in the region
    assert finds(button(box((500, 450, 1100, 200))), None) is True

    draw(ON_PRIMARY, monitors=THREE_MONITORS)
    assert finds(state_image, None) is True
    assert locate(state_image) == [CAPTURED_ON_PRIMARY]


@pytest.mark.parametrize("finds", [find_state_finds, open_state])
@pytest.mark.parametrize(
    "state_image, multi_monitor, cause",
    [
        (button(monitors=[PRIMARY, 5]), True, "Monitor 5 does not exist"),
        (
            button(box(AROUND), monitors=[PRIMARY, 5]),
            True,
            "Monitor 5 does not exist",
        ),
        (
            button(box((1300, 350, 200, 200)), monitors=[LEFT, RIGHT]),
            True,
            "does not overlap the part of the captured screen that shows monitors 1, 2",
        ),
        (
            button(monitors=[LEFT, RIGHT]),
            False,
            "The captured screen does not show monitors 1, 2",
        ),
        (
            button(box((1300, 350, 200, 200)), monitors=[LEFT, RIGHT]),
            False,
            "The captured screen does not show monitors 1, 2",
        ),
    ],
    ids=[
        "no-such-monitor",
        "region-and-no-such-monitor",
        "region",
        "not-captured",
        "region-and-not-captured",
    ],
)
def test_nothing_to_search_on_the_monitors_of_an_image_is_not_an_absent_image(
    draw, finds, state_image, multi_monitor, cause
):
    """The region of the image on LEFT and RIGHT is on PRIMARY. Without
    multi-monitor capture, only PRIMARY is captured."""
    screen = draw(ON_PRIMARY, monitors=THREE_MONITORS)
    screen.config.enable_multi_monitor = multi_monitor

    with pytest.raises((ActionExecutionError, VisualSearchError), match=cause):
        finds(state_image, None)


def test_an_action_does_not_call_an_image_absent_if_a_monitor_of_it_does_not_exist(
    draw,
):
    draw(ON_PRIMARY, monitors=THREE_MONITORS)

    with pytest.raises(VisualSearchError, match="Monitor 5 does not exist"):
        locate(button(monitors=[PRIMARY, 5]))


async def test_a_picture_is_searched_beyond_the_monitors_of_an_image(monkeypatch):
    def no_screen(*_: Any, **__: Any) -> None:
        raise AssertionError("the screen was asked")

    monkeypatch.setattr(HALFactory, "get_screen_capture", no_screen)
    monkeypatch.setattr(
        RealFindImplementation, "_create_cascade_detector", lambda *_: None
    )
    load(button(monitors=[PRIMARY, LEFT]))
    [search] = loaded_image_searches("button")
    assert search.monitors == [PRIMARY, LEFT]
    picture = FakeScreen([ON_RIGHT], THREE_MONITORS).desktop

    [pattern] = search.patterns()
    result, unplaced = await ImageSearcher(picture=picture).look(search, pattern)

    assert result is not None and result.best_match is not None
    region = result.best_match.get_region()
    assert (region.x, region.y) == CAPTURED_ON_RIGHT
    assert unplaced == []


@pytest.mark.parametrize("monitors", [[PRIMARY, LEFT], [LEFT, PRIMARY]], ids=str)
async def test_the_find_of_state_images_keeps_to_the_monitors_of_each(draw, monitors):
    load(button(monitors=monitors))
    state_image = registry.get_state_image("button")
    assert state_image is not None
    options = FindOptions(similarity=0.8)

    draw(ON_RIGHT, monitors=THREE_MONITORS)
    [found] = await find_state_images(FindAction(), [state_image], options)
    assert not found.found
    assert not (found.debug_data or {}).get("error")

    draw(ON_RIGHT, ON_LEFT, monitors=THREE_MONITORS)
    [found] = await find_state_images(FindAction(), [state_image], options)
    places = [(m.get_region().x, m.get_region().y) for m in found.matches]
    assert places == [CAPTURED_ON_LEFT]


async def _state_image_places(
    options: FindOptions, **button_config: Any
) -> list[tuple[int, int]]:
    """Where find_state_images finds the button, on what was captured."""
    load(button(**button_config))
    state_image = registry.get_state_image("button")
    assert state_image is not None
    [found] = await find_state_images(FindAction(), [state_image], options)
    assert not (found.debug_data or {}).get("error")
    return [(m.get_region().x, m.get_region().y) for m in found.matches]


@pytest.mark.parametrize(
    "more", [{}, {"scale_invariant": True}], ids=["as-is", "scaled"]
)
@pytest.mark.parametrize(
    "similarity, match_settings, found",
    [
        (0.9, {"minConfidence": 0.5}, True),
        (0.5, {"minConfidence": 0.9}, False),
        (0.5, {"maxBackends": 1}, True),
        (0.9, {"maxBackends": 1}, False),
        (0.5, None, True),
    ],
)
async def test_the_minimum_confidence_of_an_image_replaces_the_similarity(
    draw, monkeypatch, similarity, match_settings, found, more
):
    """In the searches that follow when the image itself is not on screen."""
    draw()
    backend = FixedBackend(box=(10, 10, W, H), confidence=0.7)
    monkeypatch.setattr(
        RealFindImplementation,
        "_create_cascade_detector",
        lambda *_: CascadeDetector(backends=[backend]),
    )
    options = FindOptions(similarity=similarity, **more)
    with EventCollector([EventType.MATCH_ATTEMPTED]) as collector:
        places = await _state_image_places(options, matchSettings=match_settings)
    assert bool(places) is found
    assert backend.sizes
    [event] = collector.get_events()
    assert (event.data["found"], event.data["confidence"]) == (found, 0.7 * found)
    if found:
        assert event.data["threshold"] == 0.5


@pytest.mark.parametrize("minimum", [-0.1, 80])
def test_a_minimum_confidence_is_from_zero_to_one(minimum):
    with pytest.raises(ValidationError, match="minConfidence"):
        MatchSettingsConfig(minConfidence=minimum)


async def test_match_settings_that_cannot_be_read_are_named_in_the_log(draw, caplog):
    draw(ON_PRIMARY)
    settings = {"minConfidence": 80}
    assert await _state_image_places(FindOptions(), matchSettings=settings)
    assert "failed to parse matchSettings" in caplog.text


async def test_the_find_of_state_images_keeps_to_the_one_monitor_of_each(draw):
    options = FindOptions(similarity=0.8)

    draw(ON_PRIMARY, monitors=THREE_MONITORS)
    assert await _state_image_places(options, monitors=[RIGHT]) == []

    draw(ON_PRIMARY, ON_RIGHT, monitors=THREE_MONITORS)
    # The capture is the caller's, of all monitors, and so are the coordinates
    assert await _state_image_places(options, monitors=[RIGHT]) == [CAPTURED_ON_RIGHT]


async def test_the_find_of_state_images_keeps_to_the_monitors_of_the_image(draw):
    options = FindOptions(similarity=0.8, find_all=True)
    draw(ON_RIGHT, ON_LEFT, monitors=THREE_MONITORS)
    registry.get_image_metadata("icon")["monitors"] = [LEFT]
    assert await _state_image_places(options) == [CAPTURED_ON_LEFT]
    # Those of the StateImage win
    assert await _state_image_places(options, monitors=[RIGHT]) == [CAPTURED_ON_RIGHT]


async def test_each_image_of_a_state_image_keeps_to_its_own_monitors(draw):
    screen = draw(ON_LEFT, ON_RIGHT, monitors=THREE_MONITORS)
    screen.draw(-500, 300, OTHER_ICON)
    screen.draw(1100, 300, OTHER_ICON)
    registry.get_image_metadata("icon")["monitors"] = [LEFT]
    registry.get_image_metadata("other")["monitors"] = [RIGHT]
    places = await _state_image_places(
        FindOptions(similarity=0.8, find_all=True),
        patterns=[{"imageId": "icon"}, {"imageId": "other"}],
    )
    assert sorted(places) == [CAPTURED_ON_LEFT, (1900, 300)]


@pytest.mark.parametrize("captured", ["one-monitor", "all-monitors", "picture"])
async def test_the_best_image_wins_whichever_monitors_each_is_on(draw, captured):
    screen = draw(monitors=THREE_MONITORS)
    noise = np.random.default_rng(1).integers(-60, 60, ICON.shape)
    screen.draw(300, 300, np.clip(ICON + noise, 0, 255).astype(np.uint8))
    screen.draw(600, 600, OTHER_ICON)
    registry.get_image_metadata("icon")["monitors"] = [PRIMARY]
    registry.get_image_metadata("other")["monitors"] = [PRIMARY, LEFT]
    options = FindOptions(
        similarity=0.6,
        monitor_index=PRIMARY if captured == "one-monitor" else None,
        image=screen.desktop if captured == "picture" else None,
    )
    icon, other = {"imageId": "icon"}, {"imageId": "other"}

    [(x, y)] = await _state_image_places(options, patterns=[icon, other])

    assert (x, y) == (600 if captured == "one-monitor" else 1400, 600)
    # The noisy one is found too, if the best one is not looked for
    assert len(await _state_image_places(options, patterns=[icon])) == 1


@pytest.mark.parametrize("seen", [True, False], ids=["seen", "not-seen"])
@pytest.mark.parametrize("seen_first", [True, False], ids=["first", "last"])
async def test_the_fallback_is_for_an_image_on_none_of_its_monitors(
    draw, monkeypatch, seen, seen_first
):
    """A match on one monitor makes it needless on the others."""
    tried: list[str] = []

    def fall_back(self, pattern, image, options, area=None):
        tried.append(pattern.name)
        place = Region(area.x + 10, 10, W, H)
        target = Location(x=place.x, y=place.y, region=place)
        return [ModelMatch(score=0.99, target=target, name=pattern.name)]

    screen = draw(monitors=THREE_MONITORS)
    monkeypatch.setattr(
        RealFindImplementation, "_create_cascade_detector", lambda *_: 1
    )
    monkeypatch.setattr(RealFindImplementation, "_try_cascade_fallback", fall_back)
    if seen:
        noise = np.random.default_rng(1).integers(-60, 60, ICON.shape)
        screen.draw(600, 600, np.clip(ICON + noise, 0, 255).astype(np.uint8))
    registry.get_image_metadata("icon")["monitors"] = [PRIMARY]
    registry.get_image_metadata("other")["monitors"] = [RIGHT]
    patterns = [{"imageId": "icon"}, {"imageId": "other"}]
    if not seen_first:
        patterns.reverse()

    places = await _state_image_places(FindOptions(similarity=0.6), patterns=patterns)

    if seen:
        assert (places, tried) == ([(1400, 600)], [])
    else:
        assert len(places) == 1 and places[0] in [(810, 10), (1810, 10)]
        assert len(tried) == 2


async def test_an_image_without_its_monitor_does_not_hide_the_others(draw, monkeypatch):
    draw(ON_PRIMARY, monitors=THREE_MONITORS).draw(1100, 300, OTHER_ICON)
    singles: list[Any] = []
    monkeypatch.setattr(
        RealFindImplementation, "_execute_single", lambda *args: singles.append(args)
    )
    registry.get_image_metadata("icon")["monitors"] = [5]
    registry.get_image_metadata("other")["monitors"] = [RIGHT]
    patterns = [{"imageId": "icon"}, {"imageId": "other"}]

    places = await _state_image_places(FindOptions(similarity=0.8), patterns=patterns)

    assert places == [(1900, 300)]
    assert singles == []  # One batch did it


@pytest.mark.parametrize("mock", [True, False])
async def test_the_monitors_by_pattern_must_be_one_entry_for_each(monkeypatch, mock):
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", mock)
    pattern = Pattern.from_image(Image.from_numpy(ICON.copy(), name="icon"))
    options = FindOptions(only_monitors_by_pattern=((LEFT,), (RIGHT,)))
    with pytest.raises(ValueError, match="is for 2 patterns, not 1"):
        await FindAction().find([pattern], options)


@pytest.mark.parametrize("negative", [(-1,), (PRIMARY, -1)], ids=str)
def test_find_options_refuse_a_monitor_without_an_index(negative):
    with pytest.raises(ValueError, match=r"only_monitors holds \[-1\]"):
        FindOptions(only_monitors=negative)
    with pytest.raises(ValueError, match=r"only_monitors holds \[-1\]"):
        FindOptions(only_monitors_by_pattern=((LEFT,), negative))


@pytest.mark.parametrize(
    "monitors, multi_monitor, cause",
    [
        ([5], True, "Monitor 5 does not exist: there are 3"),
        ([LEFT], False, "The captured screen does not show monitors 1"),
    ],
    ids=["no-such-monitor", "not-captured"],
)
async def test_the_find_of_state_images_fails_without_the_monitor_of_one(
    draw, monitors, multi_monitor, cause
):
    """It is neither called absent nor searched for on the other monitors."""
    screen = draw(ON_PRIMARY, ON_LEFT, ON_RIGHT, monitors=THREE_MONITORS)
    screen.config.enable_multi_monitor = multi_monitor
    load(button(monitors=monitors))
    state_image = registry.get_state_image("button")
    assert state_image is not None

    options = FindOptions(similarity=0.8)
    [found] = await find_state_images(FindAction(), [state_image], options)

    assert not found.found
    assert cause in (found.debug_data or {})["error"]


async def test_the_monitors_of_a_state_image_replace_those_of_the_options(draw):
    options = FindOptions(similarity=0.8, only_monitors=(RIGHT,))
    draw(ON_RIGHT, monitors=THREE_MONITORS)
    assert await _state_image_places(options, monitors=[PRIMARY, LEFT]) == []
    assert await _state_image_places(options, monitors=[LEFT]) == []

    draw(ON_LEFT, monitors=THREE_MONITORS)
    assert await _state_image_places(options, monitors=[PRIMARY, LEFT]) == [
        CAPTURED_ON_LEFT
    ]
    assert await _state_image_places(options, monitors=[LEFT]) == [CAPTURED_ON_LEFT]


@pytest.mark.parametrize("monitors", [None, [-1], [PRIMARY, -1]], ids=str)
async def test_a_state_image_on_every_monitor_keeps_the_monitors_of_the_options(
    draw, monitors
):
    options = FindOptions(similarity=0.8, only_monitors=(RIGHT,))
    config = {} if monitors is None else {"monitors": monitors}

    draw(ON_LEFT, monitors=THREE_MONITORS)
    assert await _state_image_places(options, **config) == []

    draw(ON_LEFT, ON_RIGHT, monitors=THREE_MONITORS)
    assert await _state_image_places(options, **config) == [CAPTURED_ON_RIGHT]


async def test_the_search_for_state_images_to_act_on_keeps_to_their_monitors(
    draw, pointer
):
    """Through find_on_screen, which the actions on StateImages use."""
    load(button(monitors=[PRIMARY, LEFT]))
    state_image = registry.get_state_image("button")
    assert state_image is not None

    draw(ON_RIGHT, monitors=THREE_MONITORS)
    found, failures = await find_on_screen(FindAction(), [state_image], 0.8)
    assert found == []
    assert failures == ["Could not find 'button': not on the screen"]

    draw(ON_RIGHT, ON_LEFT, monitors=THREE_MONITORS)
    found, failures = await find_on_screen(FindAction(), [state_image], 0.8)
    # The centre of the icon, in absolute screen coordinates
    assert [(match.x, match.y) for match in found] == [
        (ON_LEFT[0] + W // 2, ON_LEFT[1] + H // 2)
    ]
    assert failures == []


@EVERY_SEARCH
def test_a_monitor_that_is_not_captured_is_left_out_with_a_warning(draw, finds, caplog):
    """Without multi-monitor capture, only PRIMARY is captured."""
    state_image = button(monitors=[PRIMARY, LEFT])
    screen = draw(ON_LEFT, ON_PRIMARY, monitors=THREE_MONITORS)
    screen.config.enable_multi_monitor = False
    warning = "The captured screen does not show monitors 1: searching only monitors 0"
    search_frame._warn_not_shown.cache_clear()  # It is said once per process

    caplog.clear()
    assert finds(state_image, None) is True
    assert caplog.text.count(warning) == 1

    caplog.clear()
    assert locate(state_image) == [ON_PRIMARY]
    assert finds(state_image, None) is True
    assert warning not in caplog.text

    # Other monitors are another warning
    caplog.clear()
    assert finds(button(monitors=[PRIMARY, RIGHT]), None) is True
    assert caplog.text.count("does not show monitors 2: searching only monitors 0") == 1

    screen = draw(ON_LEFT, monitors=THREE_MONITORS)
    screen.config.enable_multi_monitor = False
    assert finds(state_image, None) is False


@pytest.mark.parametrize(
    "monitors, default, searched",
    [
        ([], None, SearchedMonitors(None)),
        ([], LEFT, SearchedMonitors(LEFT)),
        ([-1], LEFT, SearchedMonitors(None)),
        ([RIGHT], LEFT, SearchedMonitors(RIGHT)),
        ([PRIMARY, PRIMARY], LEFT, SearchedMonitors(PRIMARY)),
        ([PRIMARY, LEFT], RIGHT, SearchedMonitors(None, (PRIMARY, LEFT))),
        ([LEFT, PRIMARY, LEFT], RIGHT, SearchedMonitors(None, (LEFT, PRIMARY))),
        ([PRIMARY, -1], RIGHT, SearchedMonitors(None)),
        ([-1, PRIMARY], RIGHT, SearchedMonitors(None)),
    ],
    ids=str,
)
def test_the_monitors_of_an_image_say_what_to_capture_and_where_to_search(
    monitors, default, searched
):
    assert monitor_to_search(monitors, None, default=default) == searched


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


async def test_the_basic_find_keeps_to_the_monitors_of_a_state_image(draw):
    load(button(monitors=[PRIMARY, LEFT]))
    state_image = registry.get_state_image("button")
    assert state_image is not None

    draw(ON_RIGHT, monitors=THREE_MONITORS)
    assert not await _basic_find(state_image)
    draw(ON_LEFT, monitors=THREE_MONITORS)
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

    _set_desktop(monkeypatch, (-800, 0, 1800, 900), *MONITORS)
    monkeypatch.setattr(MockModeManager, "is_mock_mode", lambda: False)
    monkeypatch.setattr(Mouse, "_get_controller", lambda: Controller())
    return log


@pytest.fixture
def three_monitors(pointer, monkeypatch):
    """As pointer, on THREE_MONITORS."""
    _set_desktop(monkeypatch, (-800, 0, 2600, 900), *THREE_MONITORS)


def _set_desktop(
    monkeypatch: pytest.MonkeyPatch, *bounds: tuple[int, int, int, int]
) -> None:
    """Set the place of the desktop, and of each of its monitors."""
    keys = ("left", "top", "width", "height")
    service = CoordinateService.__new__(CoordinateService)
    service._virtual_desktop = VirtualDesktopInfo.from_mss_monitors(
        [dict(zip(keys, monitor, strict=True)) for monitor in bounds]
    )
    monkeypatch.setattr(CoordinateService, "_instance", service)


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


@pytest.fixture
def redraw(draw):
    """Change what is on the one screen, which a find that is used again keeps."""
    screen = draw()

    def redraw(*icons: tuple[int, int]) -> FakeScreen:
        screen.desktop = FakeScreen(icons, MONITORS).desktop
        return screen

    return redraw


def _loaded(state_image_id: str = "button") -> Pattern:
    state_image = registry.get_state_image(state_image_id)
    assert state_image is not None
    return state_image.get_pattern()


WRAPPER_FINDS = ("find", "find_all", "wait_for", "exists", "find_patterns")
EVERY_WRAPPER_FIND = pytest.mark.parametrize("method", WRAPPER_FINDS)


async def wrapper_finds(method: str, **options: Any) -> bool | str:
    """Whether a method of the FindWrapper finds the button, or why it cannot tell."""
    target: Any = [_loaded()] if method == "find_patterns" else _loaded()
    if method == "wait_for":
        options["timeout"] = 0.01
    try:
        result = await getattr(FindWrapper(), method)(target, **options)
    except VisualSearchError as e:
        assert method in ("find_all", "wait_for", "exists")
        assert isinstance(e, UnplacedRegionError) is ("no place" in str(e))
        return str(e)
    if method == "find_patterns":
        [result] = result
    if method in ("find", "find_patterns"):
        return result.found or (result.debug_data or {}).get("error") or False
    return bool(result)


@EVERY_WRAPPER_FIND
@pytest.mark.parametrize("region", [box(AROUND), link()], ids=["fixed", "linked"])
async def test_the_find_wrapper_searches_the_images_own_regions(
    draw, pointer, method, region
):
    load(button(region), panel())
    put(draw(COPY), (550, 500), icon=False)
    assert await wrapper_finds(method) is False
    put(draw(COPY), (550, 500))
    assert await wrapper_finds(method) is True

    load(button())
    draw(COPY)
    assert await wrapper_finds(method) is True


async def test_the_find_wrapper_finds_all_in_the_images_own_regions(draw, pointer):
    load(button(link()), panel())
    put(draw(COPY), (-700, 300))
    [match] = await FindWrapper().find_all(_loaded())
    assert (match.x, match.y) == (150, 350)  # The desktop starts at (-800, 0)


@EVERY_WRAPPER_FIND
async def test_a_region_given_to_the_find_wrapper_wins(draw, pointer, searched, method):
    load(button(link(), box(AROUND)), panel())
    put(draw(COPY), (550, 500))
    around_copy = Region(800, 800, 200, 100)
    assert await wrapper_finds(method, search_region=around_copy) is True
    nowhere = Region(*ELSEWHERE)
    assert await wrapper_finds(method, search_region=nowhere) is False
    assert "icon" in searched
    assert "panel" not in searched


@EVERY_WRAPPER_FIND
async def test_the_find_wrapper_says_why_it_cannot_tell(draw, pointer, caplog, method):
    for more in ((), (box(ELSEWHERE),)):
        load(button(link(), *more), panel())
        draw(COPY)
        why = await wrapper_finds(method)
        assert isinstance(why, str) and "linked to image 'panel'" in why

    load(button(link(), box(AROUND)), panel())
    draw(COPY, ON_PRIMARY)
    caplog.clear()
    assert await wrapper_finds(method) is True
    if method == "find_all":
        assert "linked to image 'panel'" in caplog.text


@EVERY_WRAPPER_FIND
async def test_the_find_wrapper_follows_the_shared_rules(draw, pointer, method):
    draw(ON_PRIMARY)
    load(button(link("button")))
    why = await wrapper_finds(method)
    assert isinstance(why, str) and "'button' -> 'button'" in why

    load(button(box(AROUND), monitors=[LEFT]))
    assert await wrapper_finds(method) is False
    draw(ON_LEFT)
    assert await wrapper_finds(method) is True


@pytest.mark.parametrize("method", ["find_all", "wait_for", "exists"])
async def test_a_failed_capture_is_not_an_absent_image(draw, no_display, method):
    load(button())
    why = await wrapper_finds(method)
    assert isinstance(why, str) and "no display" in why


@pytest.fixture
def between_looks(monkeypatch):
    """Run a function in each pause of a wait, on a clock that only the pauses move."""
    now = 0.0

    def between_looks(change: Callable[[], Any]) -> None:
        async def pause(seconds: float) -> None:
            nonlocal now
            now += seconds
            change()

        clock = SimpleNamespace(monotonic=lambda: now)
        monkeypatch.setattr(undecided, "time", clock)
        monkeypatch.setattr(undecided, "asyncio", SimpleNamespace(sleep=pause))

    return between_looks


@pytest.mark.parametrize("before", ["absent", "elsewhere"])
async def test_a_wait_follows_the_linked_image(redraw, pointer, between_looks, before):
    load(button(link()), panel())
    screen = redraw(COPY)
    if before == "elsewhere":
        put(screen, (550, 500), icon=False)
    between_looks(lambda: put(redraw(COPY), (-700, 300)))
    match = await FindWrapper().wait_for(_loaded(), timeout=60)
    assert match is not None and (match.x, match.y) == (150, 350)


async def test_a_wait_ends_with_what_the_last_look_showed(
    redraw, pointer, between_looks
):
    load(button(link()), panel())
    wrapper = FindWrapper()
    redraw(COPY)
    looks = []
    between_looks(lambda: looks.append(1))
    with pytest.raises(UnplacedRegionError, match="linked to image 'panel'"):
        await wrapper.wait_for(_loaded(), timeout=1.2)
    assert len(looks) == 3

    between_looks(lambda: put(redraw(COPY), (550, 500), icon=False))
    assert await wrapper.wait_for(_loaded(), timeout=0.5) is None

    put(redraw(COPY), (550, 500))
    assert await wrapper.wait_for(_loaded(), timeout=0) is not None


@pytest.mark.parametrize("max_concurrent", [15, 1])
async def test_the_find_wrapper_finds_patterns_with_different_regions(
    draw, pointer, max_concurrent
):
    batches: list[list[str]] = []

    class Recorder(FindAction):
        async def find(self, pattern: Any, *args: Any) -> Any:
            patterns = pattern if isinstance(pattern, list) else [pattern]
            batches.append([p.name for p in patterns])
            return await super().find(pattern, *args)

    def image(name: str, picture: str, *regions: dict) -> dict:
        pattern = {"imageId": picture}
        return {**button(*regions, patterns=[pattern]), "id": name, "name": name}

    load(
        image("anywhere", "icon"),
        image("linked", "icon", link()),
        image("fixed", "icon", box(AROUND)),
        image("lost", "icon", link("pending")),
        image("linked-too", "other", link()),
        image("anywhere-too", "other"),
        panel(link("frame")),
        frame(),
    )
    screen = draw(COPY)
    screen.draw(400, 200, FRAME)
    put(screen, (450, 230))
    names = ("anywhere", "linked", "fixed", "lost", "linked-too", "anywhere-too")
    wrapper = FindWrapper()
    wrapper._find_action = Recorder()
    results = await wrapper.find_patterns(
        [_loaded(name) for name in names], max_concurrent=max_concurrent
    )

    assert [r.found for r in results] == [True, True, False, False, False, False]
    assert [r.pattern_name for r in results] == ["icon"] * 4 + ["other"] * 2
    errors = [(r.debug_data or {}).get("error") for r in results]
    assert "linked to image 'pending'" in errors.pop(3)
    assert errors == [None] * 5
    # Those with the same regions together, and each linked image once
    assert sorted(batches[:2]) == [["frame"], ["panel"]]
    assert batches[2:] == [["icon", "other"], ["icon", "other"], ["icon"]]


async def test_the_find_wrapper_refuses_a_limit_that_would_wait_for_ever(draw, pointer):
    draw()
    load(button(link()), panel())
    for patterns in ([_loaded()], []):
        with pytest.raises(ValueError, match="max_concurrent"):
            await FindWrapper().find_patterns(patterns, max_concurrent=0)
    assert await FindWrapper().find_patterns([]) == []


async def test_a_find_leaves_the_links_of_the_pattern(draw, pointer):
    load(button(link()), panel())
    put(draw(), (550, 500))
    pattern = _loaded()
    searcher = ImageSearcher()
    for _ in range(2):
        where = await where_to_search(CascadeContext(pattern=pattern), searcher)
        assert where.regions is not None and where.regions.regions
    assert (await Actions().find(pattern)).success
    assert await FluentFind(pattern).exists()
    assert await FindWrapper().exists(pattern)
    assert pattern.search_regions.unplaced_links == ["panel"]


# What each shortcut of the fluent finds says about an image that is not there
FLUENT_SHORTCUTS: dict[str, tuple[Callable[[FindImage], Any], Any]] = {
    "find": (lambda f: f.find(), None),
    "find_all_matches": (lambda f: _listed(f.find_all_matches()), []),
    "exists": (lambda f: f.exists(), False),
    "wait_until_exists": (lambda f: f.wait_until_exists(0.01), None),
    "wait_until_vanishes": (lambda f: f.wait_until_vanishes(0.01), True),
    "best_match": (lambda f: f.best_match(), None),
    "all_matches": (lambda f: _listed(f.all_matches()), []),
    "count_matches": (lambda f: f.count_matches(), 0),
    "highlight_matches": (lambda f: _nothing(f.highlight_matches()), None),
    "click_best": (lambda f: f.click_best(), False),
    "click_all": (lambda f: f.click_all(), 0),
    "wait_and_click": (lambda f: f.wait_and_click(0.01), False),
}


async def _listed(matches: Any) -> list:
    return list(await matches)


async def _nothing(done: Any) -> None:
    await done


@pytest.mark.parametrize("shortcut", FLUENT_SHORTCUTS)
async def test_the_fluent_finds_do_not_call_an_undecided_image_absent(
    redraw, pointer, shortcut
):
    ask, absent = FLUENT_SHORTCUTS[shortcut]
    load(button(link()), panel())
    find = FindImage()
    find.pattern(_loaded())
    redraw(COPY)
    with pytest.raises(UnplacedRegionError, match="linked to image 'panel'"):
        await ask(find)
    assert pointer == []

    put(redraw(COPY), (550, 500), icon=False)
    assert await ask(find) == absent
    assert pointer == []


async def test_the_fluent_finds_say_that_a_capture_failed(draw, no_display):
    load(button())
    find = FluentFind(_loaded())
    for ask in (find.exists, find.wait_until_vanishes):
        with pytest.raises(VisualSearchError, match="no display") as raised:
            await (ask(0.01) if ask == find.wait_until_vanishes else ask())
        assert not isinstance(raised.value, UnplacedRegionError)


@pytest.mark.parametrize(
    "unusable",
    [box((5000, 0, 200, 200), "u"), box((0, 0, 10, 10), "u")],
    ids=["off-the-screen", "too-small"],
)
async def test_a_region_that_cannot_be_searched_is_skipped_if_another_can(
    redraw, pointer, unusable
):
    load(button(unusable, box(AROUND)))
    find = FluentFind(_loaded())
    redraw(COPY)
    assert await wrapper_finds("exists") is False
    assert (await Actions().wait_vanish(_loaded(), timeout=0)).success
    assert await find.exists() is False
    assert await find.wait_until_vanishes(0) is True
    assert await FindImage().pattern(_loaded()).count_matches() == 0
    redraw(ON_PRIMARY)
    assert await wrapper_finds("exists") is True
    assert await find.exists() is True

    load(button(unusable, {**unusable, "id": "v", "y": 5}))
    assert isinstance(await wrapper_finds("exists"), str)
    with pytest.raises(VisualSearchError):
        await FluentFind(_loaded()).exists()


async def test_a_find_that_looks_again_keeps_its_settings(redraw, pointer, monkeypatch):
    """The icons appear after the regions were searched one by one."""
    unusable = box((5000, 0, 200, 200), "u")
    load(button(unusable, box((0, 0, 1000, 900))))
    redraw()
    find = FindAction.find

    async def late(self: FindAction, pattern: Any, options: Any) -> Any:
        if len(options.search_regions) == 2:
            redraw((600, 550), (100, 100), (300, 300))
        return await find(self, pattern, options)

    monkeypatch.setattr(FindAction, "find", late)
    finder = FindImage()
    finder.pattern(_loaded()).max_matches(2).sort_by("position")
    matches = await finder.all_matches()
    assert [match.y for match in matches] == [110, 310]  # their centres
    assert matches.limit_reached


async def test_a_wait_takes_no_look_after_its_time(redraw, pointer, monkeypatch):
    load(button())
    redraw()
    looks = []
    now = 0.0

    async def slow_find(self: FluentFind) -> None:
        nonlocal now
        looks.append(now)
        now += 3

    monkeypatch.setattr(undecided, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(FluentFind, "find", slow_find)
    assert await FluentFind(_loaded()).wait_until_exists(1) is None
    assert looks == [0.0]


async def test_the_fluent_waits_look_at_least_once(redraw, pointer):
    load(button(link()), panel())
    find = FluentFind(_loaded())
    put(redraw(COPY), (550, 500))
    assert await find.wait_until_exists(0) is not None
    assert await find.wait_until_vanishes(0) is False
    put(redraw(COPY), (550, 500), icon=False)
    assert await find.wait_until_exists(0) is None
    assert await find.wait_until_vanishes(0) is True


async def test_a_fluent_wait_goes_on_while_it_cannot_tell(
    redraw, pointer, between_looks
):
    load(button(link()), panel())
    redraw(COPY)
    between_looks(lambda: put(redraw(COPY), (550, 500), icon=False))
    assert await FluentFind(_loaded()).wait_until_vanishes(60) is True

    redraw(COPY)
    between_looks(lambda: put(redraw(COPY), (550, 500)))
    assert await FluentFind(_loaded()).wait_until_exists(60) is not None
