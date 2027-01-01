"""Mouse actions act on state targets, and an unresolved target fails them.

Every test drives recording fakes; no real mouse, screen or overlay is used.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import numpy as np
import pytest
from PIL import Image as PILImage

from qontinui import navigation_api, registry
from qontinui.action_executors import highlight_overlay, target_resolver
from qontinui.action_executors.code_executor import CodeExecutor
from qontinui.action_executors.delegating_executor import DelegatingActionExecutor
from qontinui.action_executors.find_state import FindStateExecutor
from qontinui.action_executors.keyboard import KeyboardActionExecutor
from qontinui.action_executors.mouse import MouseActionExecutor
from qontinui.action_executors.target_resolver import TargetResolver
from qontinui.action_executors.vision import VisionActionExecutor
from qontinui.actions import Action as LibraryAction
from qontinui.actions.action_result import ActionResult, ActionResultBuilder
from qontinui.actions.basic.click import ClickOptionsBuilder
from qontinui.actions.basic.find.implementations.find_text import (
    EasyOCREngine,
    OCRResult,
)
from qontinui.actions.find import FindAction, FindResult
from qontinui.actions.find.matches import Matches
from qontinui.actions.find.mock_find_implementation import MockFindImplementation
from qontinui.actions.object_collection import ObjectCollectionBuilder
from qontinui.config import Action, Coordinates, SearchOptions, get_typed_config
from qontinui.config.models import targets
from qontinui.coordinates import CoordinateService
from qontinui.coordinates.virtual_desktop import VirtualDesktopInfo
from qontinui.exceptions import (
    ActionExecutionError,
    InputControlError,
    PermanentSearchError,
    VisualSearchError,
)
from qontinui.find.match import Match as FindMatch
from qontinui.find.screenshot.pure_actions_provider import PureActionsScreenshotProvider
from qontinui.hal.interfaces.accessibility_capture import AccessibilityBounds
from qontinui.hal.services.accessibility_session import (
    ElementRef,
    FoundElement,
    FoundElements,
)
from qontinui.json_executor.config_parser import ConfigParser, QontinuiConfig, State
from qontinui.mock import mock_state_management
from qontinui.mock.mock_state_management import MockStateManagement
from qontinui.mock.snapshot import ActionRecord
from qontinui.model.element import Image, Location, Position, Region
from qontinui.model.element.position import PositionName
from qontinui.model.match import Match as ModelMatch
from qontinui.model.match import MatchMetadata
from qontinui.model.state import StateLocation
from qontinui.wrappers.mouse import Mouse

# Monitor 0 is left of the primary and lower, so its origin is negative and the
# virtual desktop, monitor and screen coordinates of one point all differ.
LEFT = {"left": -1920, "top": 700, "width": 1920, "height": 1080}
PRIMARY = {"left": 0, "top": 0, "width": 3840, "height": 2160}
DESKTOP = {"left": -1920, "top": 0, "width": 5760, "height": 2160}

HERE = "here"  # the button acted without a position


def region(region_id: str) -> dict[str, Any]:
    return {"type": "stateRegion", "regionId": region_id}


def location(location_id: str) -> dict[str, Any]:
    return {"type": "stateLocation", "locationId": location_id}


def image(*image_ids: str) -> dict[str, Any]:
    return {"type": "stateImage", "stateId": "s", "imageIds": list(image_ids)}


def plain_image(*image_ids: str, **search_options: Any) -> dict[str, Any]:
    target: dict[str, Any] = {"type": "image", "imageIds": list(image_ids)}
    if search_options:
        target["searchOptions"] = search_options
    return target


LAST: dict[str, Any] = {"type": "lastFindResult"}

# Each target with the screen point it must act on.
STATE_TARGETS = [
    pytest.param(region("on-left"), (-1800, 910), id="region-on-left-monitor"),
    pytest.param(region("absolute"), (120, 210), id="region-without-monitor"),
    pytest.param(region("anywhere"), (120, 210), id="region-on-all-monitors"),
    pytest.param(location("on-left"), (-1890, 740), id="location-on-left-monitor"),
    pytest.param(location("absolute"), (30, 40), id="location-without-monitor"),
    pytest.param(region("linked"), (-1853, 769), id="linked-region"),
    pytest.param(region("linked-fixed"), (120, 210), id="linked-region-kept-fixed"),
    pytest.param(location("linked"), (-1848, 764), id="linked-location"),
    pytest.param(location("linked-fixed"), (30, 40), id="linked-location-kept-fixed"),
    pytest.param(image("on-left"), (-1855, 772), id="image-on-left-monitor"),
    pytest.param(image("desktop"), (-1855, 72), id="image-on-whole-desktop"),
    pytest.param(image("anywhere"), (-1855, 72), id="image-on-all-monitors"),
]

UNRESOLVED = [
    pytest.param(region("unknown"), id="unknown-region"),
    pytest.param(location("unknown"), id="unknown-location"),
    pytest.param(region("empty"), id="zero-size-region"),
    pytest.param(region("no-such-monitor"), id="invalid-monitor"),
    pytest.param(image(), id="no-images"),
    pytest.param(image("off-screen"), id="image-not-on-screen"),
    pytest.param(
        region("linked-off-screen"), id="region-linked-to-an-image-not-on-screen"
    ),
    pytest.param(
        location("linked-off-screen"), id="location-linked-to-an-image-not-on-screen"
    ),
    pytest.param(region("linked-unknown"), id="region-linked-to-an-unknown-image"),
    pytest.param(location("linked-unknown"), id="location-linked-to-an-unknown-image"),
    pytest.param(
        {"type": "stateString", "stateId": "s", "stringIds": ["x"]},
        id="unknown-state-string",
    ),
]


class FakeMouse:
    def __init__(self) -> None:
        self.log: list[tuple[Any, ...]] = []

    def position(self) -> SimpleNamespace:
        return SimpleNamespace(x=7, y=7)

    def move(self, x: int, y: int, duration: float = 0.0) -> bool:
        self.log.append(("move", x, y))
        return True

    def down(self, x: Any = None, y: Any = None, button: Any = None) -> bool:
        self.log.append(("down", HERE if x is None else (x, y)))
        return True

    def up(self, x: Any = None, y: Any = None, button: Any = None) -> bool:
        self.log.append(("up", HERE if x is None else (x, y)))
        return True

    def click(self, *point: int) -> bool:
        self.log.append(("click", *point))
        return True

    def scroll(self, clicks: int, *, horizontal_clicks: int = 0) -> bool:
        self.log.append(("scroll", clicks, horizontal_clicks))
        return True

    @property
    def moves(self) -> list[tuple[int, int]]:
        return [(entry[1], entry[2]) for entry in self.log if entry[0] == "move"]


class Rig:
    def __init__(self) -> None:
        self.mouse = FakeMouse()
        self.typed: list[str] = []
        self.searched_monitors: list[int | None] = []
        self.searches: list[tuple[str, float]] = []
        self.on_screen: dict[str, ModelMatch | list[ModelMatch]] | None = None
        self.errors: dict[str, str] = {}  # images whose search fails, and why
        self.cut_short: set[str] = set()
        self.a11y_clicks: list[Any] = []
        self.elements: list[FoundElement] = []  # those of the accessibility tree
        self.element_is_at: tuple[int, int] | None = None  # when the mouse goes there
        self.highlights: list[tuple[int, int]] = []
        self.context: Any = SimpleNamespace(
            mouse=self.mouse,
            keyboard=SimpleNamespace(type=self._type),
            time=SimpleNamespace(wait=lambda _s: None, now=datetime.now),
            defaults=None,
            variable_context=None,
            accessibility=None,
            page_field=None,
            page_field_clicked=False,
            page_has_focus=False,
            page_field_missed=False,
            pointed_at=None,
            note_press=lambda *_args: None,
            note_find=lambda *_args: None,
            monitor_index=None,
            last_action_result=None,
            matches_found=0,
            wait=lambda seconds: self.context.time.wait(seconds),
            within_time_limit=lambda seconds: seconds,
            within_action_timeout=lambda seconds: seconds,
            time_allowed=lambda seconds: seconds,
            partly_done=None,
            waits_until=None,
            finally_limit=None,
            times_cut_short=0,
            limit_waits=lambda _timeout_ms: None,
            may_try_again_in=lambda _seconds: True,
            halt_reason=lambda: None,
            warn_once=logging.getLogger(__name__).warning,
            emit_action_event=lambda *_args, **_kwargs: None,
            emit_image_recognition_event=lambda *_args, **_kwargs: None,
        )
        self.context.update_last_action_result = self._record

    def _record(self, result: ActionResult | None) -> None:
        self.context.last_action_result = result

    def _type(self, text: str, interval: float = 0.0) -> bool:
        self.typed.append(text)
        return True

    def run(self, action_type: str, **config: Any) -> bool:
        executor: Any = MouseActionExecutor
        if action_type in ("FIND", "FIND_STATE_IMAGE", "EXISTS", "VANISH"):
            executor = VisionActionExecutor
        elif action_type == "FIND_STATE":
            executor = FindStateExecutor
        elif action_type == "TYPE":
            executor = KeyboardActionExecutor
        action = Action(id="a1", type=action_type, config=config)
        typed = get_typed_config(action)
        return bool(asyncio.run(executor(self.context).execute(action, typed)))

    def fails(self, action_type: str, **config: Any) -> bool:
        try:
            return self.run(action_type, **config) is False
        except ActionExecutionError:
            return True


def match_at(x: int, y: int, ref: str | None = None, score: float = 0.9) -> ModelMatch:
    metadata = MatchMetadata()
    if ref is not None:
        metadata.backend_metadata = {
            "ref": ref,
            "role": "button",
            "snapshot": "s1",
            "identity": None,
            "name": "OK",
        }
    return ModelMatch(
        score=score,
        target=Location(x=x, y=y, region=Region(x=x - 5, y=y - 5, width=10, height=10)),
        metadata=metadata,
    )


@pytest.fixture(autouse=True)
def desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    service = CoordinateService.__new__(CoordinateService)
    service._virtual_desktop = VirtualDesktopInfo.from_mss_monitors(
        [DESKTOP, LEFT, PRIMARY]
    )
    monkeypatch.setattr(CoordinateService, "_instance", service)


@pytest.fixture(autouse=True)
def state_model(tmp_path: Path) -> Iterator[None]:
    registry.clear_all()
    registry.register_region("on-left", 100, 200, 40, 20, monitors=[0])
    registry.register_region("absolute", 100, 200, 40, 20)
    registry.register_region("anywhere", 100, 200, 40, 20, monitors=[-1])
    registry.register_region("empty", 100, 200, 0, 0)
    registry.register_region("no-such-monitor", 100, 200, 40, 20, monitors=[9])
    registry.register_location("on-left", 30, 40, monitors=[0])
    registry.register_location("absolute", 30, 40)
    # Linked items name another monitor and point than those of their image.
    link: dict[str, Any] = {"reference_image_id": "on-left", "monitors": [1]}
    link |= {"offset_x": 2, "offset_y": -3}
    registry.register_region("linked", 100, 200, 0, 0, **link)
    registry.register_location("linked", 30, 40, position=Position(1.0, 0.0), **link)
    link |= {"fixed": True}
    registry.register_region("linked-fixed", 100, 200, 40, 20, **link)
    registry.register_location("linked-fixed", 30, 40, **link)
    for name in ("off-screen", "unknown"):
        registry.register_region(
            f"linked-{name}", 100, 200, 40, 20, reference_image_id=name
        )
        registry.register_location(f"linked-{name}", 30, 40, reference_image_id=name)
    for name, monitors in (
        ("on-left", [0]),
        ("desktop", None),
        ("anywhere", [-1]),
        ("off-screen", None),
    ):
        file_path = tmp_path / f"{name}.png"
        PILImage.new("RGB", (10, 10), "red").save(file_path)
        registry.register_image(
            name,
            SimpleNamespace(name=name),  # type: ignore[arg-type]
            file_path=str(file_path),
            name=name,
            monitors=monitors,
        )
    yield
    registry.clear_all()


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Rig:
    rig = Rig()

    async def find(_self: Any, pattern: Any, options: Any) -> Any:
        rig.searched_monitors.append(options.monitor_index)
        rig.searches.append((pattern.name, options.similarity))
        if rig.on_screen is not None:
            match = rig.on_screen.get(pattern.name)
        else:
            match = None if pattern.name == "off-screen" else match_at(65, 72)
        error = rig.errors.get(pattern.name)
        if error:
            match = None
        matches = match if isinstance(match, list) else [match] if match else []
        return FindResult(
            found=bool(matches),
            matches=Matches(matches if options.find_all else matches[:1]),
            debug_data={"error": error} if error else None,
            limit_reached=pattern.name in rig.cut_short,
        )

    async def a11y_click(element: Any) -> Any:
        rig.a11y_clicks.append(element)
        return SimpleNamespace(success=True, wait_after_s=0.0)

    async def a11y_find(_target: Any, *, vanishing: bool = False) -> FoundElements:
        return FoundElements(tuple(rig.elements), in_page=False)

    async def a11y_point(_element: ElementRef) -> tuple[int, int] | None:
        return rig.element_is_at

    class Overlay:
        def __init__(self, x: int, y: int, **_kwargs: Any) -> None:
            rig.highlights.append((x, y))

        def show(self) -> None:
            pass

    monkeypatch.setattr(FindAction, "find", find)
    rig.context.accessibility = SimpleNamespace(
        click=a11y_click, find=a11y_find, point=a11y_point
    )
    monkeypatch.setattr(highlight_overlay, "HighlightOverlay", Overlay)
    return rig


def test_click_on_a_state_region_lands_on_its_centre(rig: Rig):
    assert rig.run("CLICK", target=region("on-left")) is True
    assert rig.mouse.moves == [(-1800, 910)]
    assert ("down", HERE) in rig.mouse.log


@pytest.mark.parametrize(
    "target, point",
    [
        ({"type": "coordinates", "coordinates": {"x": -1900, "y": -30}}, (-1900, -30)),
        (
            {
                "type": "region",
                "region": {"x": -1900, "y": 100, "width": 100, "height": 50},
            },
            (-1850, 125),
        ),
        (LAST, (-1850, 125)),
    ],
    ids=["coordinates", "region", "found-match"],
)
def test_click_left_of_the_primary_monitor(
    rig: Rig, target: dict[str, Any], point: tuple[int, int]
):
    found = ModelMatch.from_region(Region(-1900, 100, 100, 50))
    rig.context.last_action_result = (
        ActionResultBuilder()
        .with_success(True)
        .with_screen_coordinates()
        .add_match(FindMatch(match_object=found))
        .build()
    )
    assert rig.run("CLICK", target=target) is True
    assert rig.mouse.moves == [point]


def on_the_left_monitor(*matches: ModelMatch) -> ActionResult:
    builder = ActionResultBuilder().with_success(True).with_monitor_index(0)
    for match in matches:
        builder.add_match(FindMatch(match_object=match))
    return builder.build()


def of_image(image_id: str, match: ModelMatch) -> ModelMatch:
    match.metadata.source_image_id = image_id
    return match


# For each target type a target and the screen point that a move goes to, or None if
# the move does nothing. The last result has a match of "light" and one of "dark"
WHERE_EACH_TARGET_LEADS: dict[type, tuple[dict[str, Any], tuple[int, int] | None]] = {
    targets.CoordinatesTarget: (
        {"type": "coordinates", "coordinates": {"x": -1900, "y": -30}},
        (-1900, -30),
    ),
    targets.RegionTarget: (
        {
            "type": "region",
            "region": {"x": -1900, "y": 100, "width": 101, "height": 51},
        },
        (-1850, 125),
    ),
    targets.ImageTarget: (plain_image("on-left"), (-1855, 772)),
    targets.StateImageTarget: (image("on-left"), (-1855, 772)),
    targets.StateRegionTarget: (region("on-left"), (-1800, 910)),
    targets.StateLocationTarget: (location("on-left"), (-1890, 740)),
    targets.TextTarget: ({"type": "text", "text": "Save"}, (-1580, 410)),
    targets.StateStringTarget: (
        {"type": "stateString", "stateId": "s", "stringIds": ["quit"]},
        (-1380, 410),
    ),
    # Where the element is now, which is not where it was found
    targets.AccessibilityTarget: (
        {"type": "accessibility", "role": "button"},
        (240, 330),
    ),
    targets.CurrentPositionTarget: ({"type": "currentPosition"}, None),
    targets.LastFindResultTarget: (LAST, (-1855, 772)),
    targets.ResultIndexTarget: ({"type": "resultIndex", "index": 1}, (-1755, 872)),
    targets.AllResultsTarget: ({"type": "allResults"}, (-1855, 772)),
    targets.ResultByImageTarget: (
        {"type": "resultByImage", "imageId": "dark"},
        (-1755, 872),
    ),
}


class TestWhereEachTargetLeads:
    @pytest.fixture(autouse=True)
    def screen(self, rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
        """A button, two texts, and a last result."""
        lines = [
            OCRResult("Save", 0.9, Region(300, 400, 80, 20)),
            OCRResult("Quit", 0.9, Region(500, 400, 80, 20)),
        ]
        monkeypatch.setattr(
            PureActionsScreenshotProvider, "__init__", lambda _self: None
        )
        monkeypatch.setattr(
            PureActionsScreenshotProvider,
            "capture",
            lambda _self, monitor=None: np.zeros((1000, 2500, 3), np.uint8),
        )
        monkeypatch.setattr(EasyOCREngine, "extract_text", lambda *_args: lines)
        quit_string = {"id": "quit", "value": "Quit", "regexPattern": False}
        state = State.model_validate({"id": "s", "name": "S", "strings": [quit_string]})
        rig.context.config = SimpleNamespace(state_map={"s": state}, image_map={})
        bounds = AccessibilityBounds(x=100, y=200, width=40, height=20)
        rig.elements = [FoundElement(ElementRef("e1", "s1", role="button"), bounds)]
        rig.element_is_at = (240, 330)
        rig.context.last_action_result = on_the_left_monitor(
            of_image("light", match_at(65, 72)), of_image("dark", match_at(165, 172))
        )

    def test_there_is_a_case_for_each_type(self):
        assert WHERE_EACH_TARGET_LEADS.keys() == set(get_args(targets.TargetConfig))

    @pytest.mark.parametrize(
        "target, point",
        WHERE_EACH_TARGET_LEADS.values(),
        ids=[kind.__name__ for kind in WHERE_EACH_TARGET_LEADS],
    )
    def test_a_move_goes_there(
        self, rig: Rig, target: dict[str, Any], point: tuple[int, int] | None
    ):
        last = rig.context.last_action_result
        assert rig.run("MOUSE_MOVE", target=target) is (point is not None)
        assert rig.mouse.log == ([] if point is None else [("move", *point)])
        assert rig.context.last_action_result is last

    def test_an_element_that_cannot_be_asked_is_where_it_was_found(self, rig: Rig):
        rig.element_is_at = None
        target, _ = WHERE_EACH_TARGET_LEADS[targets.AccessibilityTarget]
        assert rig.run("MOUSE_MOVE", target=target) is True
        assert rig.mouse.moves == [(120, 210)]

    @pytest.mark.parametrize(
        "last",
        [None, on_the_left_monitor()],
        ids=["no-last-result", "no-match"],
    )
    @pytest.mark.parametrize(
        "target",
        [
            LAST,
            {"type": "resultIndex", "index": 0},
            {"type": "allResults"},
            {"type": "resultByImage", "imageId": "light"},
        ],
        ids=lambda target: target["type"],
    )
    def test_without_a_last_match_there_is_nowhere_to_go(
        self, rig: Rig, target: dict[str, Any], last: ActionResult | None
    ):
        rig.context.last_action_result = last
        assert rig.run("MOUSE_MOVE", target=target) is False
        assert rig.mouse.log == []

    @pytest.mark.parametrize(
        "target",
        [
            {"type": "resultIndex", "index": 2},
            {"type": "resultIndex", "index": -1},
            {"type": "resultByImage", "imageId": "other"},
        ],
        ids=["index-too-high", "negative-index", "other-image"],
    )
    def test_a_match_the_last_result_lacks_is_nowhere(
        self, rig: Rig, target: dict[str, Any]
    ):
        assert rig.run("MOUSE_MOVE", target=target) is False
        assert rig.mouse.log == []


@pytest.mark.parametrize(
    "target",
    [
        targets.ResultIndexTarget(),
        targets.AllResultsTarget(),
        targets.ResultByImageTarget(image_id="light"),
        targets.CurrentPositionTarget(),
    ],
    ids=lambda target: target.type,
)
def test_these_targets_cannot_be_looked_for(rig: Rig, target: Any):
    rig.context.last_action_result = on_the_left_monitor(
        of_image("light", match_at(65, 72))
    )
    with pytest.raises(ValueError, match="Unsupported target type"):
        asyncio.run(TargetResolver(rig.context).locate(target))


def test_every_target_type_has_a_row():
    kinds = set(get_args(targets.TargetConfig))
    assert target_resolver._TARGET_TYPES.keys() == kinds


def test_looking_for_the_last_result_gives_all_of_it(rig: Rig):
    resolver = TargetResolver(rig.context)
    last = on_the_left_monitor(match_at(65, 72), match_at(165, 172))
    rig.context.last_action_result = last
    assert asyncio.run(resolver.locate(targets.LastFindResultTarget())) is last
    rig.context.last_action_result = None
    with pytest.raises(ValueError, match="there is none"):
        asyncio.run(resolver.locate(targets.LastFindResultTarget()))


@pytest.mark.parametrize(
    "action_type",
    ["CLICK", "DOUBLE_CLICK", "RIGHT_CLICK", "MOUSE_MOVE", "SCROLL", "MOUSE_SCROLL"],
)
def test_a_dispatched_action_reaches_its_state_target(rig: Rig, action_type: str):
    executor = DelegatingActionExecutor(SimpleNamespace(workflows=[]))
    executor.context = rig.context
    config: dict[str, Any] = {"target": region("on-left")}
    if "SCROLL" in action_type:
        config["direction"] = "up"
    action = Action(id="a1", type=action_type, config=config)
    assert asyncio.run(executor.execute_action(action)) is True
    assert rig.mouse.moves == [(-1800, 910)]


@pytest.mark.parametrize("target, point", STATE_TARGETS)
class TestEveryActionReachesAStateTarget:
    @pytest.mark.parametrize(
        "action_type", ["CLICK", "DOUBLE_CLICK", "RIGHT_CLICK", "MOUSE_MOVE", "SCROLL"]
    )
    def test_actions_that_move_there(
        self, rig: Rig, action_type: str, target: dict[str, Any], point: Any
    ):
        config = {"direction": "up"} if action_type == "SCROLL" else {}
        assert rig.run(action_type, target=target, **config) is True
        assert rig.mouse.moves == [point]
        acted = {"MOUSE_MOVE": "move", "SCROLL": "scroll"}.get(action_type, "down")
        assert acted in [entry[0] for entry in rig.mouse.log]

    @pytest.mark.parametrize(
        "action_type, event", [("MOUSE_DOWN", "down"), ("MOUSE_UP", "up")]
    )
    def test_button_actions(
        self, rig: Rig, action_type: str, event: str, target: dict[str, Any], point: Any
    ):
        assert rig.run(action_type, target=target) is True
        assert rig.mouse.log == [(event, point)]

    def test_drag_source(self, rig: Rig, target: dict[str, Any], point: Any):
        assert rig.run("DRAG", source=target, destination={"x": 1, "y": 2}) is True
        assert rig.mouse.moves == [point, (1, 2)]

    def test_drag_destination(self, rig: Rig, target: dict[str, Any], point: Any):
        source = {"type": "coordinates", "coordinates": {"x": 1, "y": 2}}
        assert rig.run("DRAG", source=source, destination=target) is True
        assert rig.mouse.moves == [(1, 2), point]

    def test_highlight(self, rig: Rig, target: dict[str, Any], point: Any):
        assert rig.run("HIGHLIGHT", target=target) is True
        assert rig.highlights == [point]

    def test_type_clicks_it_before_typing(
        self, rig: Rig, target: dict[str, Any], point: Any
    ):
        assert rig.run("TYPE", text="hi", clickTarget=target) is True
        assert rig.mouse.log == [("click", *point)]
        assert rig.typed == ["hi"]

    def test_find_then_click_last_find_result(
        self, rig: Rig, target: dict[str, Any], point: Any
    ):
        assert rig.run("FIND", target=target) is True
        assert rig.run("CLICK", target=LAST) is True
        assert rig.mouse.moves == [point]


@pytest.mark.parametrize("image_id, monitor", [("on-left", 0), ("anywhere", None)])
def test_a_state_image_is_searched_where_it_is_configured(
    rig: Rig, image_id: str, monitor: int | None
):
    rig.context.monitor_index = 1
    rig.run("CLICK", target=image(image_id))
    assert rig.searched_monitors == [monitor]


@pytest.mark.parametrize("image_id, monitor", [("on-left", 0), ("anywhere", None)])
def test_an_image_target_is_searched_where_it_is_configured(
    rig: Rig, image_id: str, monitor: int | None
):
    rig.context.monitor_index = 1
    assert rig.run("CLICK", target=plain_image(image_id)) is True
    assert rig.searched_monitors == [monitor]
    assert rig.mouse.moves == [(-1855, 772 if monitor == 0 else 72)]


def register_linked(kind: str, image_id: str, **settings: Any) -> dict[str, Any]:
    """Register a region or location linked to an image, and target it."""
    if kind == "region":
        registry.register_region(
            "r", 1, 2, 3, 4, reference_image_id=image_id, **settings
        )
        return region("r")
    registry.register_location("l", 1, 2, reference_image_id=image_id, **settings)
    return location("l")


REGION_OR_LOCATION = pytest.mark.parametrize("kind", ["region", "location"])
LINKED = pytest.mark.parametrize("linked", [region, location])


def test_click_on_a_linked_location_follows_its_image(rig: Rig):
    for found in ((300, 400), (640, 90)):
        rig.on_screen = {"on-left": match_at(*found)}
        assert rig.run("CLICK", target=location("linked")) is True
    assert rig.mouse.moves == [(-1613, 1092), (-1273, 782)]


def test_click_on_a_linked_region_follows_its_image(rig: Rig):
    for found in ((300, 400), (640, 90)):
        rig.on_screen = {"on-left": match_at(*found)}
        assert rig.run("CLICK", target=region("linked")) is True
    assert rig.mouse.moves == [(-1618, 1097), (-1278, 787)]


@REGION_OR_LOCATION
@pytest.mark.parametrize("offset", [(0, 0), (7, -20)])
@pytest.mark.parametrize(
    "position, point",
    [
        (None, (320, 410)),
        (PositionName.TOPLEFT, (300, 400)),
        (PositionName.TOPMIDDLE, (320, 400)),
        (PositionName.TOPRIGHT, (340, 400)),
        (PositionName.MIDDLELEFT, (300, 410)),
        (PositionName.MIDDLEMIDDLE, (320, 410)),
        (PositionName.MIDDLERIGHT, (340, 410)),
        (PositionName.BOTTOMLEFT, (300, 420)),
        (PositionName.BOTTOMMIDDLE, (320, 420)),
        (PositionName.BOTTOMRIGHT, (340, 420)),
    ],
)
def test_a_linked_item_is_at_its_position_on_the_image(
    rig: Rig,
    kind: str,
    offset: tuple[int, int],
    position: PositionName | None,
    point: tuple[int, int],
):
    # The point the image itself is acted on at is not its centre.
    found = Location(x=301, y=402, region=Region(300, 400, 40, 20))
    rig.on_screen = {"desktop": ModelMatch(score=0.9, target=found)}
    target = register_linked(
        kind,
        "desktop",
        position=Position.from_name(position) if position else None,
        offset_x=offset[0],
        offset_y=offset[1],
    )
    assert rig.run("CLICK", target=target) is True
    assert rig.mouse.moves == [clicked((point[0] + offset[0], point[1] + offset[1]))]


def test_a_linked_region_is_the_rectangle_of_its_image(rig: Rig):
    found = Location(x=320, y=410, region=Region(300, 400, 40, 20))
    rig.on_screen = {"desktop": ModelMatch(score=0.9, target=found)}
    target = register_linked("region", "desktop", offset_x=7, offset_y=-20)
    assert rig.run("FIND", target=target) is True
    [match] = rig.context.last_action_result.matches
    assert match.region == Region(307, 380, 40, 20)
    assert match.score == 0.9


def test_offsets_of_an_unlinked_item_are_not_used(rig: Rig):
    registry.register_region("r", 100, 200, 40, 20, offset_x=5, offset_y=6)
    registry.register_location("l", 30, 40, offset_x=5, offset_y=6)
    for target in (region("r"), location("l")):
        assert rig.run("CLICK", target=target) is True
    assert rig.mouse.moves == [(120, 210), (30, 40)]


@LINKED
def test_the_image_decides_the_monitor_of_a_linked_item(rig: Rig, linked: Any):
    rig.context.monitor_index = 1
    assert rig.run("FIND", target=linked("linked")) is True
    assert rig.searched_monitors == [0]
    assert rig.context.last_action_result.monitor_index == 0


@LINKED
def test_a_find_on_a_linked_item_says_that_its_search_was_cut_short(
    rig: Rig, linked: Any
):
    rig.cut_short = {"on-left"}
    assert rig.run("FIND", target=linked("linked")) is True
    assert rig.context.last_action_result.limit_reached is True


@LINKED
def test_vanish_on_a_linked_item_reads_its_image(rig: Rig, linked: Any):
    target = linked("linked")
    assert rig.run("VANISH", target=target, maxWaitTime=1) is False
    rig.on_screen = {}
    assert rig.run("VANISH", target=target, maxWaitTime=1) is True
    rig.errors = {"on-left": "capture broke"}
    assert rig.run("VANISH", target=target, maxWaitTime=1) is False


@LINKED
def test_an_unknown_image_is_named_with_the_item_linked_to_it(rig: Rig, linked: Any):
    target = Action(id="a", type="CLICK", config={"target": linked("linked-unknown")})
    resolver = TargetResolver(rig.context)
    with pytest.raises(ValueError, match="'linked-unknown'.*'unknown'"):
        asyncio.run(resolver.locate(get_typed_config(target).target))


@REGION_OR_LOCATION
def test_a_linked_item_is_simulated_only_while_its_state_is_shown(
    rig: Rig, configure: Any, monkeypatch: pytest.MonkeyPatch, kind: str
):
    active = {"other"}
    states = MockStateManagement()
    states.set_active_state_source(lambda: active)
    monkeypatch.setattr(
        mock_state_management, "get_mock_state_management", lambda: states
    )

    async def find(_self: Any, pattern: Any, options: Any) -> Any:
        [result] = await MockFindImplementation().execute([pattern], options)
        return result

    monkeypatch.setattr(FindAction, "find", find)
    configure(state_image("button", "light"))
    target = register_linked(kind, "button")
    assert rig.fails("CLICK", target=target)
    assert rig.mouse.log == []
    active.add("S")
    assert rig.run("CLICK", target=target) is True


@pytest.fixture
def files(tmp_path: Path) -> dict[str, str]:
    """Image files known to the configuration only, not to the registry."""
    paths = {}
    for name in ("light", "dark"):
        paths[name] = str(tmp_path / f"{name}.png")
        PILImage.new("RGB", (10, 10), "blue").save(paths[name])
    return paths


@pytest.fixture
def configure(rig: Rig, files: dict[str, str]) -> Callable[..., None]:
    """Configure the StateImages of one state, and register them if asked to."""

    def configure(*state_images: dict[str, Any], registered: bool = True) -> None:
        state = State.model_validate(
            {"id": "s", "name": "S", "stateImages": list(state_images)}
        )
        rig.context.config = SimpleNamespace(
            state_map={"s": state},
            image_map={
                name: SimpleNamespace(name=name, file_path=path)
                for name, path in files.items()
            },
        )
        if not registered:
            return
        for name, path in files.items():
            registry.register_image(
                name,
                SimpleNamespace(name=name),  # type: ignore[arg-type]
                file_path=path,
                name=name,
            )
        for state_image in state.identifying_images:
            registry.register_state_image_patterns(
                state_image.id, [p.image_id for p in state_image.patterns if p.image_id]
            )

    return configure


def state_image(
    state_image_id: str, *patterns: dict[str, Any] | str, **settings: Any
) -> dict[str, Any]:
    listed = [{"imageId": p} if isinstance(p, str) else p for p in patterns]
    return {"id": state_image_id, "name": state_image_id, "patterns": listed} | settings


FIND_AND_CLICK = pytest.mark.parametrize("action_type", ["FIND", "CLICK"])
EITHER_TARGET = pytest.mark.parametrize("target", [image, plain_image])
REGISTERED = pytest.mark.parametrize("registered", [True, False])


def clicked(point: tuple[int, int]) -> tuple[int, int]:
    return (point[0] - 1920, point[1])


def test_click_lands_on_the_second_image_when_only_it_is_on_screen(rig: Rig):
    rig.on_screen = {"desktop": match_at(300, 400)}
    assert rig.run("CLICK", target=plain_image("off-screen", "desktop")) is True
    assert [name for name, _ in rig.searches] == ["off-screen", "desktop"]
    assert rig.mouse.moves == [clicked((300, 400))]


def found_at(rig: Rig) -> tuple[int, int]:
    """Where the last FIND found its target."""
    match = rig.context.last_action_result.matches[0]
    return (match.x, match.y)


def test_find_finds_the_second_image_when_only_it_is_on_screen(rig: Rig):
    rig.on_screen = {"desktop": match_at(300, 400)}
    assert rig.run("FIND", target=plain_image("off-screen", "desktop")) is True
    assert found_at(rig) == (300, 400)


@FIND_AND_CLICK
@pytest.mark.parametrize("strategy, name", [("FIRST", "desktop"), ("BEST", "anywhere")])
def test_the_strategy_decides_when_both_images_are_on_screen(
    rig: Rig, action_type: str, strategy: str, name: str
):
    rig.on_screen = {
        "desktop": match_at(300, 400, score=0.9),
        "anywhere": match_at(500, 600, score=0.95),
    }
    target = plain_image("desktop", "anywhere", strategy=strategy)
    assert rig.run(action_type, target=target) is True
    point = {"desktop": (300, 400), "anywhere": (500, 600)}[name]
    if action_type == "FIND":
        assert found_at(rig) == point
    else:
        assert rig.mouse.moves == [clicked(point)]


@pytest.mark.parametrize("strategy", ["FIRST", "BEST"])
@pytest.mark.parametrize("cut_short", [False, True])
def test_a_find_says_that_its_search_was_cut_short(
    rig: Rig, strategy: str, cut_short: bool
):
    rig.on_screen = {"desktop": match_at(300, 400)}
    rig.cut_short = {"desktop"} if cut_short else set()
    target = plain_image("off-screen", "desktop", strategy=strategy)
    assert rig.run("FIND", target=target) is True
    assert rig.context.last_action_result.limit_reached is cut_short


@FIND_AND_CLICK
@pytest.mark.parametrize("strategy", ["FIRST", "BEST"])
def test_each_image_is_searched_on_its_own_monitor(
    rig: Rig, action_type: str, strategy: str
):
    rig.context.monitor_index = 1
    rig.on_screen = {"on-left": match_at(65, 72)}
    target = plain_image("desktop", "on-left", "anywhere", strategy=strategy)
    assert rig.run(action_type, target=target) is True
    searched = [1, 0] if strategy == "FIRST" else [1, 0, None]
    assert rig.searched_monitors == searched
    assert rig.context.last_action_result is None or (
        rig.context.last_action_result.monitor_index == 0
    )
    if action_type == "CLICK":
        assert rig.mouse.moves == [(-1855, 772)]


@REGISTERED
@EITHER_TARGET
@FIND_AND_CLICK
def test_the_second_pattern_is_found_when_only_it_is_on_screen(
    rig: Rig, configure: Any, action_type: str, target: Any, registered: bool
):
    configure(state_image("button", "light", "dark"), registered=registered)
    rig.on_screen = {"dark": match_at(300, 400)}
    assert rig.run(action_type, target=target("button")) is True
    if action_type == "FIND":
        assert found_at(rig) == (300, 400)
    else:
        assert rig.mouse.moves == [clicked((300, 400))]


@EITHER_TARGET
@FIND_AND_CLICK
@pytest.mark.parametrize("first", ["light", "not-in-the-images"])
def test_a_parsed_state_image_is_found_by_its_second_image(
    rig: Rig, files: dict[str, str], action_type: str, target: Any, first: str
):
    registry.clear_all()
    parser = ConfigParser()
    rig.context.config = parser.parse_config(
        {
            "version": "2.0.0",
            "metadata": {},
            "images": [
                {
                    "id": name,
                    "name": name,
                    "data": base64.b64encode(Path(path).read_bytes()).decode(),
                    "format": "png",
                    "width": 10,
                    "height": 10,
                    "hash": "",
                }
                for name, path in files.items()
            ],
            "states": [
                {
                    "id": "s",
                    "name": "S",
                    "stateImages": [state_image("button", first, "dark")],
                }
            ],
            "workflows": [],
            "transitions": [],
        }
    )
    try:
        rig.on_screen = {"dark": match_at(300, 400)}
        assert rig.run(action_type, target=target("button")) is True
    finally:
        parser.cleanup()
    assert [name for name, _ in rig.searches][-1] == "dark"
    if action_type == "FIND":
        assert found_at(rig) == (300, 400)
    else:
        assert rig.mouse.moves == [clicked((300, 400))]


@pytest.mark.parametrize(
    "pattern, settings, similarity",
    [
        pytest.param({"similarity": 0.55}, {"threshold": 0.6}, 0.55, id="pattern"),
        pytest.param({"similarity": 0.0}, {"threshold": 0.6}, 0.0, id="pattern-zero"),
        pytest.param({"similarity": 7}, {}, 1.0, id="pattern-above-one"),
        pytest.param({}, {"threshold": 0.6}, 0.6, id="threshold"),
        pytest.param({}, {"threshold": -1}, 0.0, id="threshold-below-zero"),
        pytest.param({}, {}, 0.85, id="threshold-not-set"),
    ],
)
@REGISTERED
@EITHER_TARGET
@FIND_AND_CLICK
def test_an_image_is_searched_at_its_configured_similarity(
    rig: Rig,
    configure: Any,
    action_type: str,
    target: Any,
    registered: bool,
    pattern: dict[str, Any],
    settings: dict[str, Any],
    similarity: float,
):
    configure(
        state_image("button", {"imageId": "light"} | pattern, **settings),
        registered=registered,
    )
    assert rig.run(action_type, target=target("button")) is True
    assert rig.searches == [("light", similarity)]


@pytest.mark.parametrize(
    "settings, similarity",
    [({}, 0.85), ({"threshold": None}, 0.85), ({"threshold": 0.6}, 0.6)],
)
def test_an_image_without_a_threshold_is_searched_at_one_similarity(
    rig: Rig, configure: Any, settings: dict[str, Any], similarity: float
):
    button = state_image("button", "light", **settings)
    configure(button)
    pixels = np.zeros((10, 10, 3), dtype=np.uint8)
    registry.register_image("light", Image.from_numpy(pixels, name="light"))
    navigation_api.reset_for_tests()
    try:
        navigation_api.load_configuration(
            {"states": [{"id": "s", "name": "S", "stateImages": [button]}]}
        )
        assert navigation_api.open_state("S")
    finally:
        navigation_api.reset_for_tests()
    assert rig.run("FIND_STATE", stateIds=["s"]) is True
    assert rig.context.matches_found == 1, "a state that was found is a match"
    registry.clear_images()
    assert rig.run("FIND", target=image("button")) is True
    assert rig.run("CLICK", target=image("button")) is True
    assert rig.searches == [("light", similarity)] * 4


@FIND_AND_CLICK
def test_the_similarity_of_the_target_wins(rig: Rig, configure: Any, action_type: str):
    configure(
        state_image("button", {"imageId": "light", "similarity": 0.55}, threshold=0.6)
    )
    assert rig.run(action_type, target=plain_image("button", similarity=0.5)) is True
    assert rig.searches == [("light", 0.5)]


@REGISTERED
@FIND_AND_CLICK
def test_a_plain_image_has_no_configured_similarity(
    rig: Rig, configure: Any, action_type: str, registered: bool
):
    configure(state_image("button", "light", threshold=0.6), registered=registered)
    assert rig.run(action_type, target=plain_image("light")) is True
    assert rig.searches == [("light", 0.85)]


@REGISTERED
@FIND_AND_CLICK
def test_state_images_sharing_an_image_keep_their_own_threshold(
    rig: Rig, configure: Any, action_type: str, registered: bool
):
    configure(
        state_image("strict", "light", threshold=0.95),
        state_image("loose", "light", threshold=0.6),
        registered=registered,
    )
    rig.on_screen = {}
    assert rig.fails(action_type, target=plain_image("strict", "loose"))
    assert rig.searches == [("light", 0.95), ("light", 0.6)]


def test_the_first_of_two_patterns_naming_one_image_decides(rig: Rig, configure: Any):
    patterns = [
        {"imageId": "light", "similarity": 0.55},
        {"imageId": "light", "similarity": 0.9},
    ]
    configure(state_image("button", *patterns))
    rig.run("CLICK", target=image("button"))
    assert rig.searches == [("light", 0.55)]


@pytest.mark.parametrize(
    "monitors, monitor", [([0], 0), ([-1], None), ([0, 1], None), ([], 1)]
)
def test_an_unregistered_state_image_is_searched_on_its_configured_monitor(
    rig: Rig, configure: Any, monitors: list[int], monitor: int | None
):
    configure(state_image("button", "light", monitors=monitors), registered=False)
    rig.context.monitor_index = 1
    assert rig.run("CLICK", target=image("button")) is True
    assert rig.searched_monitors == [monitor]


def test_vanish_uses_the_configured_similarity(rig: Rig, configure: Any):
    configure(state_image("button", "light", threshold=0.6))
    rig.on_screen = {}
    assert rig.run("VANISH", target=image("button"), maxWaitTime=1) is True
    assert set(rig.searches) == {("light", 0.6)}


@EITHER_TARGET
def test_a_click_on_a_simulated_match_lands_on_its_centre(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, target: Any
):
    found = []

    async def find(_self: Any, pattern: Any, options: Any) -> Any:
        [result] = await MockFindImplementation().execute([pattern], options)
        found.extend(result.matches)
        return result

    monkeypatch.setattr(FindAction, "find", find)
    assert rig.run("CLICK", target=target("desktop")) is True
    [match] = found
    centre = (
        match.region.x + match.region.width // 2,
        match.region.y + match.region.height // 2,
    )
    assert rig.mouse.moves == [clicked(centre)]


def test_a_recorded_match_keeps_its_centre():
    found = ModelMatch(
        target=Location(x=30, y=50, region=Region(10, 20, 40, 60)), score=0.9
    )
    saved = ActionRecord(action_type="FIND", action_success=True, match_list=[found])
    [match] = ActionRecord.from_dict(saved.to_dict()).match_list
    assert (match.target.x, match.target.y) == (30, 50)


@pytest.mark.parametrize("action_type", ["SCROLL", "MOUSE_SCROLL"])
@pytest.mark.parametrize(
    "direction, clicks, horizontal",
    [("up", 2, 0), ("down", -2, 0), ("right", 0, 2), ("left", 0, -2)],
)
def test_scroll_goes_in_the_configured_direction(
    rig: Rig, action_type: str, direction: str, clicks: int, horizontal: int
):
    assert rig.run(action_type, direction=direction, clicks=2) is True
    assert rig.mouse.log == [("scroll", clicks, horizontal)]


@pytest.mark.parametrize("target", UNRESOLVED)
class TestAnUnresolvedTargetFailsTheAction:
    @pytest.mark.parametrize(
        "action_type",
        [
            "CLICK",
            "DOUBLE_CLICK",
            "RIGHT_CLICK",
            "MOUSE_MOVE",
            "MOUSE_DOWN",
            "SCROLL",
            "HIGHLIGHT",
        ],
    )
    def test_without_input(self, rig: Rig, action_type: str, target: dict[str, Any]):
        config = {"direction": "up"} if action_type == "SCROLL" else {}
        assert rig.fails(action_type, target=target, **config)
        assert rig.mouse.log == []
        assert rig.highlights == []

    def test_mouse_up_still_releases_the_button(self, rig: Rig, target: dict[str, Any]):
        assert rig.fails("MOUSE_UP", target=target)
        assert rig.mouse.log == [("up", HERE)]

    def test_drag_presses_nothing(self, rig: Rig, target: dict[str, Any]):
        point = {"type": "coordinates", "coordinates": {"x": 1, "y": 2}}
        assert rig.fails("DRAG", source=point, destination=target)
        assert rig.fails("DRAG", source=target, destination=point)
        assert rig.mouse.log == []

    def test_type_types_nothing(self, rig: Rig, target: dict[str, Any]):
        assert rig.fails("TYPE", text="hi", clickTarget=target)
        assert rig.mouse.log == []
        assert rig.typed == []


@pytest.mark.parametrize("config", [{}, {"target": {"type": "currentPosition"}}])
def test_no_target_and_current_position_act_in_place(rig: Rig, config: dict[str, Any]):
    assert rig.run("MOUSE_DOWN", **config) is True
    assert rig.run("MOUSE_UP", **config) is True
    assert rig.run("SCROLL", direction="down", **config) is True
    assert rig.mouse.log == [("down", HERE), ("up", HERE), ("scroll", -3, 0)]


@pytest.mark.parametrize(
    "destination, end",
    [
        ({"x": 300, "y": 400}, (300, 400)),
        ({"x": 300, "y": 400, "width": 60, "height": 20}, (330, 410)),
    ],
)
def test_drag_to_a_raw_point_or_rectangle(rig: Rig, destination: Any, end: Any):
    assert rig.run("DRAG", source=region("absolute"), destination=destination) is True
    assert rig.mouse.moves == [(120, 210), end]


def test_a_drag_that_breaks_releases_the_button(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    move = rig.mouse.move

    def broken(x: int, y: int, duration: float = 0.0) -> bool:
        if (x, y) == (3, 4):
            raise InputControlError("mouse_move", "device broke")
        return move(x, y, duration)

    monkeypatch.setattr(rig.mouse, "move", broken)
    source = {"type": "coordinates", "coordinates": {"x": 1, "y": 2}}

    with pytest.raises(ActionExecutionError, match="device broke"):
        rig.run("DRAG", source=source, destination={"x": 3, "y": 4})
    assert [entry[0] for entry in rig.mouse.log] == ["move", "down", "up"]


def test_a_drag_gives_its_first_error(rig: Rig, monkeypatch: pytest.MonkeyPatch):
    move = rig.mouse.move

    def broken_move(x: int, y: int, duration: float = 0.0) -> bool:
        if (x, y) == (3, 4):
            raise InputControlError("mouse_move", "move broke")
        return move(x, y, duration)

    def broken_up(*_args: Any, **_kwargs: Any) -> bool:
        raise InputControlError("mouse_up", "release broke")

    monkeypatch.setattr(rig.mouse, "up", broken_up)
    source = {"type": "coordinates", "coordinates": {"x": 1, "y": 2}}
    with pytest.raises(ActionExecutionError, match="release broke"):
        rig.run("DRAG", source=source, destination={"x": 3, "y": 4})

    monkeypatch.setattr(rig.mouse, "move", broken_move)
    with pytest.raises(ActionExecutionError, match="move broke"):
        rig.run("DRAG", source=source, destination={"x": 3, "y": 4})


class TestLastFindResult:
    @pytest.mark.parametrize(
        "target",
        [
            {"type": "allResults"},
            {"type": "resultIndex", "index": 0},
            {"type": "resultByImage", "imageId": "a"},
        ],
    )
    def test_every_result_target_uses_the_result_s_coordinate_space(
        self, rig: Rig, target: dict[str, Any]
    ):
        rig.run("FIND", target=region("absolute"))
        found = rig.context.last_action_result.matches[0]
        found.match_object.metadata.source_image_id = "a"
        assert rig.run("CLICK", target=target) is True
        assert rig.mouse.moves == [(120, 210)]

    def test_a_failed_find_leaves_nothing_to_click(self, rig: Rig):
        assert rig.run("FIND", target=image("desktop")) is True
        assert rig.run("FIND", target=image()) is False
        assert rig.fails("CLICK", target=LAST)
        assert rig.mouse.log == []

    def test_a_find_that_raises_leaves_nothing_to_click(self, rig: Rig):
        assert rig.run("FIND", target=image("desktop")) is True
        assert rig.run("FIND", target=region("empty")) is False
        assert rig.fails("CLICK", target=LAST)
        assert rig.mouse.log == []

    @pytest.mark.parametrize(
        "between", [region("on-left"), location("absolute"), image("off-screen")]
    )
    def test_a_click_on_a_state_target_does_not_replace_it(
        self, rig: Rig, between: dict[str, Any]
    ):
        rig.run("FIND", target=image("desktop"))
        found = rig.context.last_action_result
        rig.run("CLICK", target=between)
        assert rig.context.last_action_result is found
        rig.mouse.log.clear()
        assert rig.run("CLICK", target=LAST) is True
        assert rig.mouse.moves == [(-1855, 72)]


@pytest.mark.parametrize(
    "target",
    [
        region("empty"),
        region("unknown"),
        location("unknown"),
        region("linked-unknown"),
        location("linked-unknown"),
        image(),
        image("unknown"),
        LAST,
    ],
)
def test_vanish_does_not_succeed_on_a_target_it_cannot_look_for(
    rig: Rig, target: dict[str, Any]
):
    assert rig.run("VANISH", target=target, maxWaitTime=1) is False


def test_vanish_succeeds_when_the_image_is_not_on_screen(rig: Rig):
    assert rig.run("VANISH", target=image("off-screen"), maxWaitTime=1) is True


@pytest.mark.parametrize("strategy", ["FIRST", "BEST"])
@pytest.mark.parametrize("action_type", ["FIND", "CLICK", "VANISH"])
class TestASearchThatFailed:
    @pytest.fixture(autouse=True)
    def failures(self, rig: Rig) -> list[str]:
        rig.errors = {"desktop": "capture broke"}
        failures: list[str] = []
        rig.context.emit_action_event = lambda _type, _id, ok, data: (
            None if ok else failures.append(str(data))
        )
        return failures

    def test_is_reported_when_nothing_was_found(
        self, rig: Rig, failures: list[str], action_type: str, strategy: str
    ):
        target = plain_image("desktop", "off-screen", strategy=strategy)
        config = {"maxWaitTime": 1} if action_type == "VANISH" else {}
        cause = ""
        try:
            assert rig.run(action_type, target=target, **config) is False
        except ActionExecutionError as e:
            cause = str(e)
        assert "'desktop': capture broke" in cause + "".join(failures)
        assert rig.mouse.log == []

    def test_does_not_hide_an_image_that_was_found(
        self, rig: Rig, action_type: str, strategy: str
    ):
        target = plain_image("desktop", "anywhere", strategy=strategy)
        config = {"maxWaitTime": 1} if action_type == "VANISH" else {}
        found = action_type != "VANISH"
        assert rig.run(action_type, target=target, **config) is found


def test_vanish_does_not_succeed_when_one_of_two_images_has_no_file(
    rig: Rig, configure: Any
):
    configure(state_image("button", "not-in-the-images", "light"))
    rig.on_screen = {}
    assert rig.run("VANISH", target=image("button"), maxWaitTime=1) is False


class TestAccessibilityClick:
    @pytest.fixture(autouse=True)
    def accessibility_find(self, rig: Rig) -> None:
        rig.context.last_action_result = rig.context.pointed_at = (
            ActionResultBuilder()
            .with_success(True)
            .add_match(FindMatch(match_object=match_at(11, 12, ref="e1")))
            .add_match(FindMatch(match_object=match_at(21, 22, ref="e2")))
            .build()
        )

    @pytest.mark.parametrize(
        "config",
        [
            {},
            {"target": LAST},
            {"target": {"type": "resultIndex", "index": 0}},
        ],
    )
    def test_is_used_for_the_first_match(self, rig: Rig, config: dict[str, Any]):
        assert rig.run("CLICK", **config) is True
        assert [(e.ref, e.snapshot) for e in rig.a11y_clicks] == [("e1", "s1")]
        assert rig.mouse.log == []

    def test_is_used_for_each_match_of_all_results(self, rig: Rig):
        assert rig.run("CLICK", target=ALL_RESULTS) is True
        assert [e.ref for e in rig.a11y_clicks] == ["e1", "e2"]
        assert rig.mouse.log == []

    @pytest.mark.parametrize(
        "target, moves",
        [
            (region("on-left"), [(-1800, 910)]),
            (location("absolute"), [(30, 40)]),
            (image("desktop"), [(-1855, 72)]),
            ({"type": "coordinates", "coordinates": {"x": 1, "y": 2}}, [(1, 2)]),
            ({"type": "currentPosition"}, []),
        ],
    )
    def test_is_not_used_for_another_place(
        self, rig: Rig, target: dict[str, Any], moves: Any
    ):
        assert rig.run("CLICK", target=target) is True
        assert rig.a11y_clicks == []
        assert rig.mouse.moves == moves
        assert ("down", HERE) in rig.mouse.log


@pytest.mark.parametrize(
    "target, monitor_index, in_screen_coordinates",
    [(region("on-left"), 0, False), (region("absolute"), None, True)],
)
def test_code_actions_see_the_coordinate_space(
    rig: Rig, target: Any, monitor_index: int | None, in_screen_coordinates: bool
):
    rig.run("FIND", target=target)
    serialized = CodeExecutor(rig.context)._serialize_action_result(
        rig.context.last_action_result
    )
    assert serialized["monitor_index"] == monitor_index
    assert serialized["in_screen_coordinates"] is in_screen_coordinates


def test_the_projects_default_threshold_is_searched_with(rig: Rig):
    def searched_with(**settings: Any) -> float:
        config = QontinuiConfig(
            version="2.0.0", settings={"recognition": {"colorSpace": "rgb", **settings}}
        )
        executor = DelegatingActionExecutor(config)
        rig.context.config = config
        executor.context = rig.context
        rig.searches.clear()
        action = Action(id="a1", type="CLICK", config={"target": image("desktop")})
        assert asyncio.run(executor.execute_action(action)) is True
        [(_, similarity)] = rig.searches
        return similarity

    assert searched_with(defaultThreshold=0.66) == 0.66
    assert searched_with() == 0.85


def test_a_location_on_a_monitor_that_is_not_at_the_origin(
    monkeypatch: pytest.MonkeyPatch,
):
    clicks: list[tuple[int, int]] = []
    monkeypatch.setattr(
        Mouse, "click", lambda x, y, *_args: clicks.append((x, y)) or True
    )
    places = [
        StateLocation(Location(30, 40), monitors=[0]),
        StateLocation(Location(30, 40), monitors=[1]),
        StateLocation(Location(30, 40), monitors=[]),
        StateLocation(Location(30, 40), monitors=[-1]),
        Location(30, 40),
    ]
    collection = ObjectCollectionBuilder().with_locations(*places).build()

    result = asyncio.run(
        LibraryAction().perform(ClickOptionsBuilder().build(), collection)
    )

    assert result.success
    assert clicks == [(-1890, 740), (30, 40), (30, 40), (30, 40), (30, 40)]


# What the search options do with the matches


def box(x: int, y: int, width: int, height: int, **settings: Any) -> dict[str, Any]:
    name = f"box-{x}"
    size = {"x": x, "y": y, "width": width, "height": height}
    return {"id": name, "name": name} | size | settings


THREE = [match_at(65, 72), match_at(165, 72, score=0.8), match_at(265, 72, score=0.7)]


@EITHER_TARGET
def test_a_defined_region_is_clicked_without_a_search(
    rig: Rig, configure: Any, target: Any
):
    regions = [box(100, 200, 40, 20), box(300, 200, 40, 20)]
    configure(state_image("menu", "light", searchRegions=regions, monitors=[0]))
    chosen = target("menu") | {"searchOptions": {"useDefinedRegion": True}}

    assert rig.run("CLICK", target=chosen) is True
    assert rig.mouse.moves == [(-1800, 910)]
    assert rig.searches == []
    assert rig.context.matches_found == 0

    rig.mouse.log.clear()
    chosen["searchOptions"]["maxMatchesToActOn"] = 0
    assert rig.run("CLICK", target=chosen) is True
    assert rig.mouse.moves == [(-1800, 910), (-1600, 910)]


@pytest.mark.parametrize("monitors, point", [([-1], (120, 210)), ([0], (-1800, 910))])
def test_the_regions_of_the_action_win_over_those_of_the_image(
    rig: Rig, configure: Any, monitors: list[int], point: tuple[int, int]
):
    own = [box(700, 700, 40, 20)]
    configure(state_image("menu", "light", searchRegions=own, monitors=monitors))
    given = [{"x": 100, "y": 200, "width": 40, "height": 20}]
    target = plain_image("menu", useDefinedRegion=True, searchRegions=given)
    assert rig.run("FIND", target=target) is True
    assert rig.searches == []
    assert rig.run("CLICK", target=LAST) is True
    assert rig.mouse.moves == [point]


def test_a_defined_region_that_is_linked_is_where_its_image_is(
    rig: Rig, configure: Any
):
    linked = box(0, 0, 0, 0, referenceImageId="panel")
    configure(
        state_image("menu", "light", searchRegions=[linked]),
        state_image("panel", "dark"),
    )
    rig.on_screen = {"dark": match_at(300, 900)}
    target = plain_image("menu", useDefinedRegion=True)
    assert rig.run("CLICK", target=target) is True
    assert rig.mouse.moves == [(-1620, 900)]
    assert [name for name, _ in rig.searches] == ["dark"]

    rig.mouse.log.clear()
    rig.on_screen = {}
    assert rig.fails("CLICK", target=target)
    assert rig.mouse.log == []


def test_a_defined_region_can_be_smaller_than_its_image(rig: Rig, configure: Any):
    linked = box(0, 0, 0, 0, referenceImageId="panel")
    configure(
        state_image("menu", "light", searchRegions=[linked]),
        state_image("panel", "dark"),
    )
    small = Location(x=300, y=900, region=Region(x=298, y=898, width=4, height=4))
    rig.on_screen = {"dark": ModelMatch(score=0.9, target=small)}
    target = plain_image("menu", useDefinedRegion=True)
    assert rig.run("CLICK", target=target) is True
    assert rig.mouse.moves == [(-1620, 900)]


@pytest.mark.parametrize(
    "monitors, own, given, cause",
    [
        ([0], box(2000, 200, 40, 20), None, "is outside of"),
        ([9], box(100, 200, 40, 20), None, "onitor.* 9"),
        ([0], None, box(2000, 200, 40, 20), "is outside of"),
        ([9], None, box(100, 200, 40, 20), "onitor.* 9"),
        ([0, 9], box(100, 200, 40, 20), None, "Monitor 9 does not exist"),
        ([1, 0], box(-1000, 100, 40, 20), None, "is outside of"),
        ([], box(5000, 200, 40, 20), None, "is outside of"),
        # Above the left monitor, where a capture of the desktop shows nothing
        ([], box(-1000, 100, 40, 20), None, "is outside of"),
    ],
)
def test_a_defined_region_off_the_monitors_of_its_image_is_refused(
    rig: Rig, configure: Any, monitors: Any, own: Any, given: Any, cause: str
):
    settings = {"searchRegions": [own]} if own else {}
    configure(state_image("menu", "light", monitors=monitors, **settings))
    options: dict[str, Any] = {"useDefinedRegion": True, "timeout": 60000}
    if given:
        options["searchRegions"] = [
            {side: given[side] for side in ("x", "y", "width", "height")}
        ]
    target = get_typed_config(
        Action(id="a1", type="CLICK", config={"target": plain_image("menu", **options)})
    ).target
    waited: list[float] = []
    rig.context.wait = waited.append

    with pytest.raises(PermanentSearchError, match=cause):
        asyncio.run(TargetResolver(rig.context).wait_for(target))

    assert waited == []
    assert rig.fails("CLICK", target=plain_image("menu", **options))
    assert rig.mouse.log == []


@pytest.mark.parametrize("by_action", [False, True])
def test_only_the_part_of_a_defined_region_on_its_monitor_is_used(
    rig: Rig, configure: Any, by_action: bool
):
    size = {"x": 1900, "y": 200, "width": 100, "height": 20}
    regions = {} if by_action else {"searchRegions": [box(**size)]}
    configure(state_image("menu", "light", monitors=[0], **regions))
    options = {"searchRegions": [size]} if by_action else {}
    target = plain_image("menu", useDefinedRegion=True, **options)

    assert rig.run("CLICK", target=target) is True
    assert rig.mouse.moves == [(-10, 910)]


def test_the_defined_regions_on_the_monitors_remain(rig: Rig, configure: Any):
    regions = [box(2000, 200, 40, 20), box(100, 200, 40, 20)]
    configure(state_image("menu", "light", searchRegions=regions, monitors=[0]))

    assert rig.run("CLICK", target=plain_image("menu", useDefinedRegion=True)) is True
    assert rig.mouse.moves == [(-1800, 910)]


def test_a_linked_region_off_the_monitor_is_waited_for(rig: Rig, configure: Any):
    """The image that it is linked to can move to the monitor."""
    linked = box(0, 0, 0, 0, referenceImageId="panel")
    configure(
        state_image("menu", "light", searchRegions=[linked], monitors=[1]),
        state_image("panel", "dark", monitors=[0]),
    )
    rig.on_screen = {"dark": match_at(300, 400)}
    target = get_typed_config(
        Action(
            id="a1",
            type="CLICK",
            config={"target": plain_image("menu", useDefinedRegion=True)},
        )
    ).target

    with pytest.raises(VisualSearchError, match="is outside of") as raised:
        asyncio.run(TargetResolver(rig.context).wait_for(target))
    assert not isinstance(raised.value, PermanentSearchError)


@pytest.mark.parametrize("panel_shown", [True, False])
@pytest.mark.parametrize("monitors", [[9], [1, 9]])
def test_a_linked_region_on_a_monitor_that_does_not_exist_is_not_waited_for(
    rig: Rig, configure: Any, panel_shown: bool, monitors: list[int]
):
    linked = box(0, 0, 0, 0, referenceImageId="panel")
    configure(
        state_image("menu", "light", searchRegions=[linked], monitors=monitors),
        state_image("panel", "dark"),
    )
    rig.on_screen = {"dark": match_at(300, 400)} if panel_shown else {}
    options = {"useDefinedRegion": True, "timeout": 60000}
    target = get_typed_config(
        Action(id="a1", type="CLICK", config={"target": plain_image("menu", **options)})
    ).target
    waited: list[float] = []
    rig.context.wait = waited.append

    with pytest.raises(PermanentSearchError, match="Monitor 9 does not exist"):
        asyncio.run(TargetResolver(rig.context).wait_for(target))
    assert waited == []


def test_too_few_defined_regions_are_not_called_none(rig: Rig, configure: Any):
    regions = [box(100, 200, 40, 20), box(2000, 200, 40, 20)]
    configure(state_image("menu", "light", searchRegions=regions, monitors=[0]))
    target = get_typed_config(
        Action(
            id="a1",
            type="CLICK",
            config={"target": plain_image("menu", useDefinedRegion=True, minMatches=2)},
        )
    ).target

    with pytest.raises(
        PermanentSearchError, match="^Fewer defined regions than minMatches to use"
    ):
        asyncio.run(TargetResolver(rig.context).wait_for(target))


def test_a_defined_region_is_not_cut_without_a_screen(
    rig: Rig, configure: Any, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("qontinui.linked_regions._is_mock", lambda: True)
    regions = [box(5000, 200, 40, 20)]
    configure(state_image("menu", "light", searchRegions=regions, monitors=[9]))

    assert rig.run("CLICK", target=plain_image("menu", useDefinedRegion=True)) is True
    assert rig.mouse.moves == [(5020, 210)]


def test_an_image_that_several_regions_need_is_searched_once(rig: Rig, configure: Any):
    regions = [box(0, 0, 0, 0, referenceImageId=i) for i in ("panel", "frame")]
    configure(
        state_image("menu", "light", searchRegions=regions),
        state_image("panel", "dark", searchRegions=regions[1:]),
        state_image("frame", "frame"),
        registered=False,
    )
    rig.context.config.image_map["frame"] = SimpleNamespace(
        name="frame", file_path=rig.context.config.image_map["dark"].file_path
    )
    rig.on_screen = {name: match_at(300, 400) for name in ("light", "dark", "frame")}
    assert rig.run("CLICK", target=plain_image("menu")) is True
    assert [name for name, _ in rig.searches] == ["frame", "dark", "light"]


def test_an_image_without_a_region_has_none_to_use(rig: Rig):
    target = plain_image("desktop", useDefinedRegion=True, timeout=60000)
    with pytest.raises(ActionExecutionError, match="'desktop': it has no region"):
        rig.run("CLICK", target=target)
    assert rig.searches == []
    assert rig.mouse.log == []


def test_vanish_looks_at_the_screen_for_an_image_with_a_defined_region(
    rig: Rig, configure: Any, caplog: pytest.LogCaptureFixture
):
    configure(state_image("menu", "light", searchRegions=[box(100, 200, 40, 20)]))
    rig.on_screen = {}
    target = plain_image("menu", useDefinedRegion=True)
    assert rig.run("VANISH", target=target, maxWaitTime=0) is True
    assert [name for name, _ in rig.searches] == ["light"]
    assert "without effect: use_defined_region" in caplog.text


@pytest.mark.parametrize(
    "limit, points",
    [
        (None, [65]),
        (1, [65]),
        (2, [65, 165]),
        (5, [65, 165, 265]),
        (0, [65, 165, 265]),
        (-1, [65, 165, 265]),
    ],
)
@pytest.mark.parametrize(
    "action_type", ["CLICK", "DOUBLE_CLICK", "RIGHT_CLICK", "HIGHLIGHT"]
)
def test_as_many_matches_are_acted_on_as_the_options_say(
    rig: Rig,
    caplog: pytest.LogCaptureFixture,
    action_type: str,
    limit: int | None,
    points: list[int],
):
    rig.on_screen = {"desktop": list(THREE)}
    target = plain_image("desktop", maxMatchesToActOn=limit)
    assert rig.run(action_type, target=target) is True
    acted_on = rig.highlights if action_type == "HIGHLIGHT" else rig.mouse.moves
    assert acted_on == [(x - 1920, 72) for x in points]
    presses = len([entry for entry in rig.mouse.log if entry[0] == "down"])
    each = {"HIGHLIGHT": 0, "DOUBLE_CLICK": 2}.get(action_type, 1)
    assert presses == each * len(points)
    assert "without effect" not in caplog.text


ALL_RESULTS = {"type": "allResults"}


@pytest.fixture
def three_found(rig: Rig) -> Rig:
    rig.on_screen = {"desktop": list(THREE)}
    assert rig.run("FIND", target=plain_image("desktop"), searchOptions={"maxMatches": 3})
    assert rig.context.matches_found == 3
    return rig


@pytest.mark.parametrize("presses, action_type", [(1, "CLICK"), (2, "DOUBLE_CLICK")])
def test_click_on_all_results_clicks_each_match(
    three_found: Rig,
    caplog: pytest.LogCaptureFixture,
    presses: int,
    action_type: str,
):
    rig = three_found
    assert rig.run(action_type, target=ALL_RESULTS) is True
    assert rig.mouse.moves == [(-1855, 72), (-1755, 72), (-1655, 72)]
    assert [e for e, *_ in rig.mouse.log].count("down") == 3 * presses
    assert len(rig.searches) == 1
    assert "used only the first" not in caplog.text


def test_highlight_on_all_results_shows_each_match(three_found: Rig):
    assert three_found.run("HIGHLIGHT", target=ALL_RESULTS) is True
    assert three_found.highlights == [(-1855, 72), (-1755, 72), (-1655, 72)]


def test_a_move_to_all_results_goes_to_the_first_and_says_so(
    three_found: Rig, caplog: pytest.LogCaptureFixture
):
    assert three_found.run("MOUSE_MOVE", target=ALL_RESULTS) is True
    assert three_found.mouse.moves == [(-1855, 72)]
    assert "first" in caplog.text


def test_a_click_on_all_results_ends_with_the_click_that_fails(
    three_found: Rig, monkeypatch: pytest.MonkeyPatch
):
    rig = three_found
    move = rig.mouse.move

    def fail_at_the_second(x: int, y: int, duration: float = 0.0) -> bool:
        if x == -1755:
            raise InputControlError("move", "no pointer")
        return move(x, y, duration)

    monkeypatch.setattr(rig.mouse, "move", fail_at_the_second)
    with pytest.raises(ActionExecutionError, match="1 of 3 matches were clicked, then: .*no pointer"):
        rig.run("CLICK", target=ALL_RESULTS)
    assert rig.mouse.moves == [(-1855, 72)]


@pytest.mark.parametrize("target", [ALL_RESULTS, plain_image("desktop", maxMatchesToActOn=3)])
@pytest.mark.parametrize("act, done", [("CLICK", "clicked"), ("HIGHLIGHT", "highlighted")])
def test_another_attempt_goes_on_with_the_match_that_failed(
    three_found: Rig,
    monkeypatch: pytest.MonkeyPatch,
    target: dict[str, Any],
    act: str,
    done: str,
):
    rig = three_found
    acted_on: list[int] = []
    failures = [1, 1]
    screen_point = TargetResolver.screen_point

    async def fail_twice(self: Any, result: Any, match: Any) -> Any:
        point = await screen_point(self, result, match)
        if point.x == -1755 and failures:
            failures.pop()
            raise InputControlError("move", "no pointer")
        acted_on.append(point.x)
        return point

    monkeypatch.setattr(TargetResolver, "screen_point", fail_twice)
    for _ in range(2):
        with pytest.raises(ActionExecutionError, match=f"1 of 3 matches were {done}, then"):
            rig.run(act, target=target)
    searches = len(rig.searches)
    assert rig.run(act, target=target) is True
    assert acted_on == [-1855, -1755, -1655]
    assert len(rig.searches) == searches


def test_a_click_on_all_results_ends_with_the_run(three_found: Rig):
    rig = three_found
    over = TimeoutError("the run is over")
    rig.context.halt_reason = lambda: over if len(rig.mouse.moves) == 2 else None
    with pytest.raises(ActionExecutionError, match="2 of 3 matches were clicked.*run is over"):
        rig.run("CLICK", target=ALL_RESULTS)
    assert len(rig.mouse.moves) == 2


def test_each_click_on_all_results_has_its_pause(three_found: Rig):
    waits: list[float] = []
    three_found.context.time.wait = waits.append
    assert three_found.run("CLICK", target=ALL_RESULTS, pauseAfterRelease=700) is True
    assert waits.count(0.7) == 3


@pytest.mark.parametrize("searched", [False, True])
def test_a_click_on_no_results_fails(rig: Rig, searched: bool):
    rig.on_screen = {}
    if searched:
        assert rig.run("FIND", target=plain_image("desktop")) is False
    assert rig.fails("CLICK", target=ALL_RESULTS)
    assert rig.mouse.log == []


@pytest.mark.parametrize("wanted", [0, 4])
def test_fewer_matches_than_wanted_are_not_acted_on_when_the_search_was_cut_short(
    rig: Rig, wanted: int
):
    rig.on_screen = {"desktop": list(THREE)}
    rig.cut_short = {"desktop"}
    with pytest.raises(ActionExecutionError, match="more than the 3 matches"):
        rig.run("CLICK", target=plain_image("desktop", maxMatchesToActOn=wanted))
    assert rig.mouse.log == []

    # maxMatches says that no more are wanted
    target = plain_image("desktop", maxMatchesToActOn=wanted, maxMatches=2)
    assert rig.run("CLICK", target=target) is True
    assert len(rig.mouse.moves) == 2


def test_as_many_matches_as_wanted_are_acted_on_when_the_search_was_cut_short(rig: Rig):
    rig.on_screen = {"desktop": list(THREE)}
    rig.cut_short = {"desktop"}
    assert rig.run("CLICK", target=plain_image("desktop", maxMatchesToActOn=3)) is True
    assert len(rig.mouse.moves) == 3


def test_an_absent_image_of_which_several_are_wanted_fails(rig: Rig):
    target = plain_image("off-screen", maxMatchesToActOn=2)
    assert rig.run("CLICK", target=target) is False
    assert rig.mouse.log == []


@pytest.mark.parametrize(
    "target, options, ignored",
    [
        (targets.ImageTarget(image_ids=["desktop"]), {"timeout": 1}, None),
        (
            targets.CoordinatesTarget(coordinates=Coordinates(x=1, y=2)),
            {"timeout": 1},
            "timeout",
        ),
        (targets.AccessibilityTarget(role="button"), {"timeout": 1}, None),
        (targets.AccessibilityTarget(role="button"), {"maxMatches": 3}, "max_matches"),
        (
            targets.AccessibilityTarget(
                role="button", search_options=SearchOptions(max_matches=3)
            ),
            None,
            None,
        ),
    ],
)
def test_a_find_names_the_options_that_its_target_ignores(
    rig: Rig,
    caplog: pytest.LogCaptureFixture,
    target: Any,
    options: dict[str, Any] | None,
    ignored: str | None,
):
    found = FoundElement(
        ElementRef("e1", "s1", role="button"),
        AccessibilityBounds(x=100, y=200, width=40, height=20),
    )
    rig.elements = [found]
    given = SearchOptions.model_validate(options) if options else None
    asyncio.run(TargetResolver(rig.context).wait_for(target, given))
    assert ("without effect" in caplog.text) is (ignored is not None)
    assert f"without effect: {ignored}" in caplog.text or ignored is None


def test_an_action_at_one_place_names_the_limit_it_ignores(
    rig: Rig, caplog: pytest.LogCaptureFixture
):
    rig.on_screen = {"desktop": list(THREE)}
    assert (
        rig.run("MOUSE_MOVE", target=plain_image("desktop", maxMatchesToActOn=2))
        is True
    )
    assert rig.mouse.moves == [(-1855, 72)]
    assert "without effect: max_matches_to_act_on" in caplog.text


@pytest.mark.parametrize(
    "adjustment, point, area",
    [
        ({"addX": 10, "addY": 20}, (75, 92), (70, 87, 10, 10)),
        ({"addW": 20, "addH": 40}, (75, 92), (60, 67, 30, 50)),
        ({"absoluteW": 40, "absoluteH": 20, "addW": 7}, (80, 77), (60, 67, 40, 20)),
        ({"targetPosition": "TOPLEFT"}, (60, 67), (60, 67, 10, 10)),
        ({"targetPosition": "bottom_right"}, (70, 77), (60, 67, 10, 10)),
        ({"targetPosition": "CENTER", "addX": 4}, (69, 72), (64, 67, 10, 10)),
        ({"targetOffset": {"x": 3, "y": -4}}, (68, 68), (60, 67, 10, 10)),
    ],
)
def test_a_match_is_adjusted(
    rig: Rig,
    caplog: pytest.LogCaptureFixture,
    adjustment: dict[str, Any],
    point: tuple[int, int],
    area: tuple[int, int, int, int],
):
    target = plain_image("desktop", adjustment=adjustment)
    assert rig.run("FIND", target=target) is True
    assert found_at(rig) == point
    found = rig.context.last_action_result.matches[0].region
    assert (found.x, found.y, found.width, found.height) == area
    assert rig.run("CLICK", target=target) is True
    assert rig.mouse.moves == [clicked(point)]
    assert "without effect" not in caplog.text


@pytest.mark.parametrize(
    "adjustment, reason",
    [
        ({"targetPosition": "SOMEWHERE"}, "Unknown targetPosition 'SOMEWHERE'"),
        ({"addW": -10}, "leaves nothing of the region"),
        ({"absoluteH": 0}, "leaves nothing of the region"),
    ],
)
def test_an_adjustment_that_cannot_be_made_fails(
    rig: Rig, adjustment: dict[str, Any], reason: str
):
    with pytest.raises(ActionExecutionError, match=reason):
        rig.run("CLICK", target=plain_image("desktop", adjustment=adjustment))
    assert rig.mouse.log == []
