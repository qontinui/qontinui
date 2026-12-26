"""Mouse actions act on state targets, and an unresolved target fails them.

Every test drives recording fakes; no real mouse, screen or overlay is used.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image as PILImage

from qontinui import registry
from qontinui.action_executors import accessibility_action, highlight_overlay
from qontinui.action_executors.code_executor import CodeExecutor
from qontinui.action_executors.delegating_executor import DelegatingActionExecutor
from qontinui.action_executors.keyboard import KeyboardActionExecutor
from qontinui.action_executors.mouse import MouseActionExecutor
from qontinui.action_executors.vision import VisionActionExecutor
from qontinui.actions.action_result import ActionResult, ActionResultBuilder
from qontinui.actions.find import FindAction
from qontinui.config import Action, get_typed_config
from qontinui.coordinates import CoordinateService
from qontinui.coordinates.virtual_desktop import VirtualDesktopInfo
from qontinui.exceptions import ActionExecutionError
from qontinui.find.match import Match as FindMatch
from qontinui.model.element import Location, Region
from qontinui.model.match import Match as ModelMatch
from qontinui.model.match import MatchMetadata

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


LAST: dict[str, Any] = {"type": "lastFindResult"}

# Each target with the screen point it must act on.
STATE_TARGETS = [
    pytest.param(region("on-left"), (-1800, 910), id="region-on-left-monitor"),
    pytest.param(region("absolute"), (120, 210), id="region-without-monitor"),
    pytest.param(region("anywhere"), (120, 210), id="region-on-all-monitors"),
    pytest.param(location("on-left"), (-1890, 740), id="location-on-left-monitor"),
    pytest.param(location("absolute"), (30, 40), id="location-without-monitor"),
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
    pytest.param({"type": "text", "text": "OK"}, id="text"),
    pytest.param(
        {"type": "stateString", "stateId": "s", "stringIds": ["x"]}, id="state-string"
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

    def scroll(self, clicks: int) -> bool:
        self.log.append(("scroll", clicks))
        return True

    @property
    def moves(self) -> list[tuple[int, int]]:
        return [(entry[1], entry[2]) for entry in self.log if entry[0] == "move"]


class Rig:
    def __init__(self) -> None:
        self.mouse = FakeMouse()
        self.typed: list[str] = []
        self.searched_monitors: list[int | None] = []
        self.a11y_clicks: list[Any] = []
        self.highlights: list[tuple[int, int]] = []
        self.context: Any = SimpleNamespace(
            mouse=self.mouse,
            keyboard=SimpleNamespace(type=self._type),
            time=SimpleNamespace(wait=lambda _s: None, now=datetime.now),
            defaults=None,
            variable_context=None,
            hal_container=None,
            monitor_index=None,
            last_action_result=None,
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
        if action_type in ("FIND", "VANISH"):
            executor = VisionActionExecutor
        elif action_type == "TYPE":
            executor = KeyboardActionExecutor
        action = Action(id="a1", type=action_type, config=config)
        typed = get_typed_config(action)
        return asyncio.run(executor(self.context).execute(action, typed))

    def fails(self, action_type: str, **config: Any) -> bool:
        try:
            return self.run(action_type, **config) is False
        except ActionExecutionError:
            return True


def match_at(x: int, y: int, ref: str | None = None) -> ModelMatch:
    metadata = MatchMetadata()
    if ref is not None:
        metadata.backend_metadata = {"ref": ref, "role": "button"}
    return ModelMatch(
        score=0.9,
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
        found = pattern.name != "off-screen"
        return SimpleNamespace(found=found, matches=[match_at(65, 72)] if found else [])

    async def a11y_click(result: Any, _hal: Any) -> Any:
        rig.a11y_clicks.append(result)
        return SimpleNamespace(handled=True, success=True, wait_after_s=0.0)

    class Overlay:
        def __init__(self, x: int, y: int, **_kwargs: Any) -> None:
            rig.highlights.append((x, y))

        def show(self) -> None:
            pass

    monkeypatch.setattr(FindAction, "find", find)
    monkeypatch.setattr(accessibility_action, "try_accessibility_click", a11y_click)
    monkeypatch.setattr(highlight_overlay, "HighlightOverlay", Overlay)
    return rig


def test_click_on_a_state_region_lands_on_its_centre(rig: Rig):
    assert rig.run("CLICK", target=region("on-left")) is True
    assert rig.mouse.moves == [(-1800, 910)]
    assert ("down", HERE) in rig.mouse.log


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
    rig: Rig, monkeypatch: pytest.MonkeyPatch, image_id: str, monitor: int | None
):
    async def find(_self: Any, _pattern: Any, options: Any) -> Any:
        rig.searched_monitors.append(options.monitor_index)
        center = SimpleNamespace(x=65, y=72)
        return SimpleNamespace(found=True, best_match=SimpleNamespace(center=center))

    monkeypatch.setattr(FindAction, "find", find)
    rig.context.monitor_index = 1
    file_path = registry.get_image_metadata(image_id)["file_path"]  # type: ignore[index]
    rig.context.config = SimpleNamespace(
        image_map={image_id: SimpleNamespace(file_path=file_path)}
    )
    assert rig.run("CLICK", target={"type": "image", "imageIds": [image_id]}) is True
    assert rig.searched_monitors == [monitor]
    assert rig.mouse.moves == [(-1855, 772 if monitor == 0 else 72)]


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
    assert rig.mouse.log == [("down", HERE), ("up", HERE), ("scroll", -3)]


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
        image(),
        image("unknown"),
        {"type": "text", "text": "OK"},
        LAST,
    ],
)
def test_vanish_does_not_succeed_on_a_target_it_cannot_look_for(
    rig: Rig, target: dict[str, Any]
):
    assert rig.run("VANISH", target=target, maxWaitTime=1) is False


def test_vanish_succeeds_when_the_image_is_not_on_screen(rig: Rig):
    assert rig.run("VANISH", target=image("off-screen"), maxWaitTime=1) is True


class TestAccessibilityClick:
    @pytest.fixture(autouse=True)
    def accessibility_find(self, rig: Rig) -> None:
        rig.context.hal_container = object()
        rig.context.last_action_result = (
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
            {"target": {"type": "allResults"}},
            {"target": {"type": "resultIndex", "index": 0}},
        ],
    )
    def test_is_used_for_the_first_match(self, rig: Rig, config: dict[str, Any]):
        assert rig.run("CLICK", **config) is True
        assert len(rig.a11y_clicks) == 1
        assert rig.mouse.log == []

    @pytest.mark.parametrize(
        "target, moves",
        [
            (region("on-left"), [(-1800, 910)]),
            (location("absolute"), [(30, 40)]),
            (image("desktop"), [(-1855, 72)]),
            ({"type": "coordinates", "coordinates": {"x": 1, "y": 2}}, [(1, 2)]),
            ({"type": "currentPosition"}, []),
            ({"type": "resultIndex", "index": 1}, [(21 - 1920, 22)]),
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
