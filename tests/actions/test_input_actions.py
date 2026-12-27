"""Click, Drag, MoveMouse and TypeText act on the devices, and only then succeed."""

from typing import Any

import numpy as np
import pytest

from qontinui.actions import Action, Actions
from qontinui.actions.action_result import ActionResult, ActionResultBuilder
from qontinui.actions.basic.click import ClickOptionsBuilder
from qontinui.actions.basic.find import PatternFindOptionsBuilder
from qontinui.actions.basic.mouse import (
    MouseButton,
    MouseMoveOptionsBuilder,
    MousePressOptions,
)
from qontinui.actions.basic.type import TypeOptionsBuilder
from qontinui.actions.composite.drag import DragOptionsBuilder
from qontinui.actions.find import FindAction, FindResult
from qontinui.actions.find.matches import Matches
from qontinui.actions.object_collection import ObjectCollectionBuilder
from qontinui.actions.verification_options import Event, VerificationOptions
from qontinui.coordinates import CoordinateService
from qontinui.coordinates.virtual_desktop import VirtualDesktopInfo
from qontinui.find.match import Match
from qontinui.hal.interfaces import MouseButton as HALMouseButton
from qontinui.mock import MockModeManager
from qontinui.model.element import Image, Location, Pattern, Region
from qontinui.model.match import Match as ModelMatch
from qontinui.model.state.state_image import StateImage
from qontinui.wrappers.keyboard import Keyboard
from qontinui.wrappers.mouse import Mouse
from qontinui.wrappers.time_wrapper import TimeWrapper

LEFT, RIGHT = HALMouseButton.LEFT, HALMouseButton.RIGHT

# A monitor left of the primary, so the virtual desktop starts at a negative x.
MONITOR = {"left": -1920, "top": 0, "width": 1920, "height": 1080}
PRIMARY = {"left": 0, "top": 0, "width": 1920, "height": 1080}
DESKTOP = {"left": -1920, "top": 0, "width": 3840, "height": 1080}


class Devices:
    """Mouse and keyboard; a method named in `refuse` returns False."""

    def __init__(self) -> None:
        self.log: list[tuple[Any, ...]] = []
        self.refuse: set[str] = set()

    def _act(self, name: str, *args: Any) -> bool:
        self.log.append((name, *args))
        return name not in self.refuse

    def mouse_click(self, x: int, y: int, button: Any, clicks: int) -> bool:
        return self._act("click", x, y, button, clicks)

    def mouse_down(self, x: Any, y: Any, button: Any) -> bool:
        return self._act("down", x, y, button)

    def mouse_up(self, x: Any, y: Any, button: Any) -> bool:
        return self._act("up", x, y, button)

    def mouse_move(self, x: int, y: int, duration: float) -> bool:
        return self._act("move", x, y, duration)

    def key_down(self, key: str) -> bool:
        return self._act("key_down", key)

    def key_up(self, key: str) -> bool:
        return self._act("key_up", key)

    def key_press(self, key: str, presses: int, interval: float) -> bool:
        return self._act("key_press", key)

    def type_text(self, text: str, interval: float) -> bool:
        return self._act("type", text)


@pytest.fixture(autouse=True)
def devices(monkeypatch: pytest.MonkeyPatch) -> Devices:
    devices = Devices()
    monkeypatch.setattr(MockModeManager, "is_mock_mode", lambda: False)
    monkeypatch.setattr(Mouse, "_get_controller", lambda: devices)
    monkeypatch.setattr(Keyboard, "_get_controller", lambda: devices)
    now = [0.0]

    def wait(_self: Any, seconds: float) -> None:
        now[0] += seconds
        if seconds:
            devices.log.append(("wait", seconds))

    monkeypatch.setattr(TimeWrapper, "wait", wait)
    monkeypatch.setattr(TimeWrapper, "timestamp", lambda _self: now[0])
    service = CoordinateService.__new__(CoordinateService)
    service._virtual_desktop = VirtualDesktopInfo.from_mss_monitors(
        [DESKTOP, MONITOR, PRIMARY]
    )
    monkeypatch.setattr(CoordinateService, "_instance", service)
    return devices


@pytest.fixture
def screen(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Matches by image name, or a string: why its search cannot run."""
    shown: dict[str, Any] = {}

    def look(pattern: Pattern) -> FindResult:
        entry = shown.get(pattern.name, [])
        error = entry if isinstance(entry, str) else None
        found = [] if error else list(entry)
        return FindResult(
            matches=Matches(found),
            found=bool(found),
            pattern_name=pattern.name,
            debug_data={"error": error} if error else None,
        )

    async def find(_self: Any, pattern: Any, *_args: Any, **_kwargs: Any) -> Any:
        if isinstance(pattern, Pattern):
            return look(pattern)
        return [look(p) for p in pattern]

    monkeypatch.setattr(FindAction, "find", find)
    return shown


def _at(x: int, y: int, score: float = 0.9) -> ModelMatch:
    """A match as a search of the whole desktop gives it."""
    region = Region(x - 5, y - 5, 10, 10)
    return ModelMatch(target=Location(x, y, region=region), score=score)


def _state_image(name: str) -> StateImage:
    pixels = np.zeros((10, 10, 3), dtype=np.uint8)
    return StateImage(image=Image.from_numpy(pixels, name=name), name=name)


def _pattern(name: str) -> Pattern:
    return Pattern(
        id=name,
        name=name,
        pixel_data=np.zeros((10, 10, 3), dtype=np.uint8),
        mask=np.ones((10, 10), dtype=np.float32),
    )


def _to(*places: Any) -> Any:
    return ObjectCollectionBuilder().with_locations(*places).build()


def _points(result: ActionResult) -> list[tuple[int, int]]:
    points = [result.to_screen(match) for match in result.matches]
    return [(point.x, point.y) for point in points]


class TestClick:
    async def test_clicks_every_location(self, devices: Devices):
        result = await Action().click(Location(-100, 5), Region(20, 20, 10, 10))

        assert devices.log == [("click", -100, 5, LEFT, 1), ("click", 25, 25, LEFT, 1)]
        assert result.success
        assert _points(result) == [(-100, 5), (25, 25)]

    async def test_a_state_image_is_clicked_at_its_best_match(
        self, devices: Devices, screen: dict[str, Any]
    ):
        screen["ok"] = [_at(100, 5, 0.85), _at(2000, 50, 0.95)]

        result = await Action().click(_state_image("ok"))

        assert devices.log == [("click", 80, 50, LEFT, 1)]
        assert result.success

    @pytest.mark.parametrize(
        "shown, reason", [([], "not on the screen"), ("capture broke", "capture broke")]
    )
    async def test_nothing_is_clicked_if_an_image_is_missing(
        self, devices: Devices, screen: dict[str, Any], shown: Any, reason: str
    ):
        screen.update(ok=[_at(100, 5)], cancel=shown)

        result = await Action().click(_state_image("ok"), _state_image("cancel"))

        assert devices.log == []
        assert not result.success
        assert "'cancel'" in result.output_text and reason in result.output_text

    async def test_matches_of_a_find_are_clicked_where_the_screen_shows_them(
        self, devices: Devices
    ):
        found = ActionResultBuilder().add_match(Match(_at(100, 5))).build()
        collection = ObjectCollectionBuilder().with_matches(found).build()

        await Action().perform(ClickOptionsBuilder().build(), collection)

        assert devices.log == [("click", -1820, 5, LEFT, 1)]

    async def test_a_button_held_down_is_released(self, devices: Devices):
        press = (
            MousePressOptions.builder()
            .set_button(MouseButton.RIGHT)
            .set_press_duration(0.3)
            .build()
        )
        options = ClickOptionsBuilder().set_press_options(press).build()

        result = await Action().perform(options, _to(Location(1, 2)))

        assert result.success
        assert devices.log == [
            ("down", 1, 2, RIGHT),
            ("wait", 0.3),
            ("up", 1, 2, RIGHT),
        ]

    async def test_a_refused_click_fails_although_others_worked(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        class Second(Devices):
            def mouse_click(self, x: int, *args: Any) -> bool:
                super().mouse_click(x, *args)
                return x != 2

        monkeypatch.setattr(Mouse, "_get_controller", Second)

        result = await Action().click(Location(1, 1), Location(2, 2))

        assert not result.success
        assert result.output_text == "The mouse did not click at (2, 2)"
        assert _points(result) == [(1, 1)]

    async def test_no_target_is_no_success(self, devices: Devices):
        result = await Action().click()

        assert not result.success
        assert "Nothing to click" in result.output_text

    async def test_an_unknown_target_is_refused(self, devices: Devices):
        result = await Action().click(Location(1, 1), "button")  # type: ignore[arg-type]

        assert not result.success
        assert result.output_text == "Cannot click on a str"
        assert devices.log == []

    async def test_a_verification_it_does_not_do_is_refused(self, devices: Devices):
        verification = VerificationOptions.builder().set_event(Event.TEXT_APPEARS)
        options = ClickOptionsBuilder().set_verification(verification).build()

        result = await Action().perform(options, _to(Location(1, 1)))

        assert not result.success
        assert "cannot verify" in result.output_text
        assert devices.log == []


class TestDrag:
    async def test_presses_moves_and_releases(self, devices: Devices):
        options = (
            DragOptionsBuilder()
            .set_delay_between_mouse_down_and_move(0.1)
            .set_move_duration(0.7)
            .set_delay_after_drag(0.2)
            .build()
        )

        result = await Action().perform(
            options, _to(Location(1, 2)), _to(Location(3, 4))
        )

        assert result.success
        assert _points(result) == [(1, 2), (3, 4)]
        assert devices.log == [
            ("down", 1, 2, LEFT),
            ("wait", 0.1),
            ("move", 3, 4, 0.7),
            ("up", None, None, LEFT),
            ("wait", 0.2),
        ]

    @pytest.mark.parametrize("refused", ["down", "move", "up"])
    async def test_a_refused_step_fails_and_releases(
        self, devices: Devices, refused: str
    ):
        devices.refuse = {refused}

        result = await Action().perform(
            DragOptionsBuilder().build(), _to(Location(1, 2)), _to(Location(3, 4))
        )

        assert not result.success
        assert "did not drag from (1, 2) to (3, 4)" in result.output_text
        assert ("up", None, None, LEFT) in devices.log

    async def test_needs_two_ends(self, devices: Devices):
        result = await Action().perform(
            DragOptionsBuilder().build(), _to(Location(1, 2))
        )

        assert not result.success
        assert "source and a destination" in result.output_text
        assert devices.log == []


class TestMove:
    async def test_a_missing_image_fails_and_says_which(
        self, devices: Devices, screen: dict[str, Any]
    ):
        screen["ok"] = [_at(100, 5)]
        images = ObjectCollectionBuilder().with_images(
            _state_image("ok"), _state_image("cancel")
        )

        result = await Action().perform(
            MouseMoveOptionsBuilder().set_instant().build(), images.build()
        )

        assert devices.log == [("move", -1820, 5, 0.0)]
        assert not result.success
        assert "'cancel'" in result.output_text

    async def test_nowhere_to_move_to_is_no_success(self, devices: Devices):
        result = await Action().perform(MouseMoveOptionsBuilder().build(), _to())

        assert not result.success
        assert "Nowhere to move to" in result.output_text


class TestType:
    async def test_types_the_text(self, devices: Devices):
        result = await Action().type_text("hello")

        assert devices.log == [("type", "hello")]
        assert result.success
        assert result.text == "hello"

    async def test_modifiers_are_held_and_released(self, devices: Devices):
        options = TypeOptionsBuilder().set_modifiers("CTRL+SHIFT").build()
        collection = ObjectCollectionBuilder().with_strings("a").build()

        await Action().perform(options, collection)

        assert devices.log == [
            ("key_down", "ctrl"),
            ("key_down", "shift"),
            ("type", "a"),
            ("key_up", "shift"),
            ("key_up", "ctrl"),
        ]

    @pytest.mark.parametrize("refused", ["type", "key_down", "key_up"])
    async def test_a_refused_key_fails_and_releases(
        self, devices: Devices, refused: str
    ):
        devices.refuse = {refused}
        options = TypeOptionsBuilder().set_modifiers("CTRL").build()
        collection = ObjectCollectionBuilder().with_strings("a").build()

        result = await Action().perform(options, collection)

        assert not result.success
        assert "The keyboard did not" in result.output_text
        assert devices.log[-1] == ("key_up", "ctrl")

    async def test_no_text_is_no_success(self, devices: Devices):
        result = await Action().perform(TypeOptionsBuilder().build(), _to())

        assert not result.success
        assert "Nothing to type" in result.output_text


class TestMatch:
    """A match of a find is relative to the desktop, which starts at x = -1920."""

    @pytest.mark.parametrize(
        "method, expected",
        [
            ("click", ("click", -1820, 5, LEFT, 1)),
            ("double_click", ("click", -1820, 5, LEFT, 2)),
            ("right_click", ("click", -1820, 5, RIGHT, 1)),
            ("hover", ("move", -1820, 5, 0.5)),
        ],
    )
    async def test_acts_on_the_screen_point(
        self, devices: Devices, method: str, expected: tuple[Any, ...]
    ):
        result = await getattr(Match(_at(100, 5)), method)()

        assert devices.log == [expected]
        assert result.success

    async def test_a_match_of_a_click_is_on_the_screen_already(self, devices: Devices):
        clicked = await Match(_at(100, 5)).click()

        await clicked.matches[0].click()

        assert devices.log == [("click", -1820, 5, LEFT, 1)] * 2

    async def test_drags_to_another_match(self, devices: Devices):
        result = await Match(_at(100, 5)).drag_to(Match(_at(2000, 7)))

        assert result.success
        assert [e[:3] for e in devices.log if e[0] in ("down", "move")] == [
            ("down", -1820, 5),
            ("move", 80, 7),
        ]

    async def test_clicks_before_it_types(self, devices: Devices):
        result = await Match(_at(100, 5)).type_text("hi")

        assert result.success
        assert devices.log == [("click", -1820, 5, LEFT, 1), ("type", "hi")]

    async def test_does_not_type_if_the_click_failed(self, devices: Devices):
        devices.refuse = {"click"}

        result = await Match(_at(100, 5)).type_text("hi")

        assert not result.success
        assert not any(entry[0] == "type" for entry in devices.log)

    @pytest.mark.parametrize("method", ["click", "hover", "highlight"])
    async def test_an_empty_match_fails_with_the_reason(
        self, devices: Devices, method: str
    ):
        result = getattr(Match.empty(), method)()
        result = result if isinstance(result, ActionResult) else await result

        assert not result.success
        assert result.output_text == "Match does not exist"
        assert devices.log == []

    def test_highlight_draws_or_says_that_it_did_not(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from types import SimpleNamespace

        from qontinui.action_executors import highlight_overlay

        drawn: list[tuple[int, int]] = []

        class Overlay:
            def __init__(self, x: int, y: int, **_kwargs: Any) -> None:
                self.place = (x, y)

            def show(self) -> None:
                drawn.append(self.place)

        monkeypatch.setattr(highlight_overlay, "HighlightOverlay", Overlay)
        for headless in (False, True):
            settings = SimpleNamespace(core=SimpleNamespace(headless=headless))
            monkeypatch.setattr("qontinui.find.match.get_settings", lambda s=settings: s)
            assert Match(_at(100, 5)).highlight().success is not headless

        assert drawn == [(-1820, 5)]


class TestActions:
    async def test_click_finds_the_pattern_first(
        self, devices: Devices, screen: dict[str, Any]
    ):
        screen["ok"] = [_at(100, 5)]

        result = await Actions().click(_pattern("ok"), "right")

        assert result.success
        assert devices.log == [("click", -1820, 5, RIGHT, 1)]

    async def test_click_on_a_missing_pattern_fails_in_mock_mode_too(
        self,
        devices: Devices,
        screen: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ):
        for mock in (False, True):
            monkeypatch.setattr(MockModeManager, "is_mock_mode", lambda m=mock: m)

            result = await Actions().click(_pattern("ok"))

            assert not result.success
            assert "Could not find ok" in result.output_text
        assert devices.log == []

    async def test_click_with_an_unknown_button_raises(self, devices: Devices):
        with pytest.raises(ValueError, match="Invalid button: up"):
            await Actions().click(Location(1, 1), "up")

    async def test_drag_acts_on_both_ends(
        self, devices: Devices, screen: dict[str, Any]
    ):
        screen["ok"] = [_at(100, 5)]

        result = await Actions().drag(_pattern("ok"), (3, 4), duration=0.2)

        assert result.success
        assert [e for e in devices.log if e[0] != "wait"] == [
            ("down", -1820, 5, LEFT),
            ("move", 3, 4, 0.2),
            ("up", None, None, LEFT),
        ]

    def test_key_reports_a_refused_press(self, devices: Devices):
        assert Actions().key("ENTER").success
        devices.refuse = {"key_press"}
        assert not Actions().key("ENTER").success
        assert devices.log == [("key_press", "enter")] * 2

    async def test_waits_until_the_pattern_is_gone(
        self, devices: Devices, screen: dict[str, Any]
    ):
        assert (await Actions().wait_vanish(_pattern("ok"))).success

        screen["ok"] = [_at(100, 5)]
        result = await Actions().wait_vanish(_pattern("ok"), timeout=1.0)

        assert not result.success
        assert result.output_text == "Pattern ok still visible after 1.0s"

    async def test_a_search_that_cannot_run_does_not_show_that_it_is_gone(
        self, devices: Devices, screen: dict[str, Any]
    ):
        screen["ok"] = "capture broke"

        result = await Actions().wait_vanish(_pattern("ok"), timeout=1.0)

        assert not result.success
        assert "capture broke" in result.output_text

    async def test_wait_for_looks_until_the_pattern_is_there(
        self,
        devices: Devices,
        screen: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ):
        assert not (await Actions().wait_for(_pattern("ok"), timeout=1.0)).success

        def appear(_self: Any, _seconds: float) -> None:
            screen["ok"] = [_at(100, 5)]

        monkeypatch.setattr(TimeWrapper, "wait", appear)
        assert (await Actions().wait_for(_pattern("ok"), timeout=1.0)).success


async def test_a_config_without_an_action_says_so():
    from qontinui.actions.basic.mouse import ScrollOptionsBuilder

    result = await Action().perform(ScrollOptionsBuilder().build())

    assert not result.success
    assert "ScrollOptions" in result.output_text


async def test_broken_success_criteria_are_no_success(devices: Devices):
    def criteria(_result: Any) -> bool:
        raise RuntimeError("no idea")

    options = ClickOptionsBuilder().set_success_criteria(criteria).build()

    result = await Action().perform(options, _to(Location(1, 1)))

    assert not result.success
    assert "no idea" in result.output_text


@pytest.mark.parametrize("told, success", [(None, True), (True, True), (False, False)])
def test_matches_do_not_turn_a_failure_into_a_success(told: bool | None, success: bool):
    builder = ActionResultBuilder().add_match(Match(_at(1, 1)))
    if told is not None:
        builder.with_success(told)

    assert builder.success is success
    assert builder.build().success is success


async def test_find_says_why_it_could_not_search(screen: dict[str, Any]):
    screen["ok"] = "capture broke"
    collection = ObjectCollectionBuilder().with_images(_state_image("ok")).build()

    result = await Action().perform(PatternFindOptionsBuilder().build(), collection)

    assert not result.success
    assert "capture broke" in result.output_text
