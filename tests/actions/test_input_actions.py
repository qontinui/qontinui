"""Click, Drag, MoveMouse and TypeText act on the devices, and only then succeed."""

from typing import Any

import numpy as np
import pytest

from qontinui.action_executors.highlight_overlay import HighlightOverlay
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
from qontinui.actions.held_input import hold_button
from qontinui.actions.object_collection import ObjectCollectionBuilder
from qontinui.actions.repetition_options import RepetitionOptions
from qontinui.actions.result_mergers import ResultMerger
from qontinui.actions.screen_points import screen_points
from qontinui.actions.verification_options import Event, VerificationOptions
from qontinui.coordinates import CoordinateService
from qontinui.coordinates.virtual_desktop import VirtualDesktopInfo
from qontinui.exceptions import InputControlError
from qontinui.find.match import Match
from qontinui.hal.interfaces import MouseButton as HALMouseButton
from qontinui.mock import MockModeManager
from qontinui.model.element import Image, Location, Pattern, Position, Region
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
    """Mouse and keyboard; like the real ones, they raise when they fail.

    `refuse` holds what fails: a method, or a method and its first argument.
    """

    def __init__(self) -> None:
        self.log: list[tuple[Any, ...]] = []
        self.refuse: set[str | tuple[str, Any]] = set()

    def _act(self, name: str, *args: Any) -> bool:
        self.log.append((name, *args))
        if name in self.refuse or (name, args[0]) in self.refuse:
            raise InputControlError(name, f"device broke at {args[0]}")
        return True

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
        return self._act("type", text, interval)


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
            ("up", None, None, RIGHT),
        ]

    @pytest.mark.parametrize(
        "refused, log",
        [
            ("down", ["down"]),
            ("up", ["down", "wait", "up"]),
        ],
    )
    async def test_a_held_click_that_breaks_releases_only_what_was_pressed(
        self, devices: Devices, refused: str, log: list[str]
    ):
        devices.refuse = {refused}
        press = MousePressOptions.builder().set_press_duration(0.3).build()
        options = ClickOptionsBuilder().set_press_options(press).build()

        result = await Action().perform(options, _to(Location(1, 2)))

        assert not result.success
        assert f"'{refused}' failed" in result.output_text
        assert [entry[0] for entry in devices.log] == log

    async def test_a_held_click_is_released_when_the_wait_is_interrupted(
        self, devices: Devices, monkeypatch: pytest.MonkeyPatch
    ):
        def interrupt(_self: Any, _seconds: float) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(TimeWrapper, "wait", interrupt)

        with (
            pytest.raises(KeyboardInterrupt),
            hold_button(LEFT, Location(1, 2)),
        ):
            TimeWrapper().wait(1.0)

        assert [entry[0] for entry in devices.log] == ["down", "up"]

    async def test_a_click_is_repeated_with_a_pause_between(self, devices: Devices):
        repetition = (
            RepetitionOptions.builder()
            .set_times_to_repeat_individual_action(3)
            .set_pause_between_individual_actions(0.2)
        )
        options = ClickOptionsBuilder().set_repetition(repetition).build()

        result = await Action().perform(options, _to(Location(1, 2)))

        click, pause = ("click", 1, 2, LEFT, 1), ("wait", 0.2)
        assert devices.log == [click, pause, click, pause, click]
        (match,) = result.matches
        assert match.match_object.metadata.times_acted_on == 3

    async def test_a_click_that_breaks_fails_although_others_worked(
        self, devices: Devices
    ):
        devices.refuse = {("click", 2)}

        result = await Action().click(Location(1, 1), Location(2, 2))

        assert not result.success
        assert result.output_text.startswith("The mouse did not click at (2, 2): ")
        assert "device broke" in result.output_text
        assert _points(result) == [(1, 1)]

    async def test_a_device_that_returns_false_is_a_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(Devices, "mouse_click", lambda *_args: False)

        result = await Action().click(Location(1, 1))

        assert not result.success
        assert "refused" in result.output_text

    async def test_state_images_of_a_collection_are_found_and_clicked(
        self, devices: Devices, screen: dict[str, Any]
    ):
        screen["ok"] = [_at(100, 5, 0.85), _at(2000, 50, 0.95)]
        collection = (
            ObjectCollectionBuilder()
            .with_images(_state_image("ok"))
            .with_locations(Location(1, 2))
            .build()
        )

        result = await Action().perform(ClickOptionsBuilder().build(), collection)

        assert result.success
        assert _points(result) == [(1, 2), (80, 50)]
        assert [entry[1:3] for entry in devices.log] == [(1, 2), (80, 50)]

    async def test_a_state_image_that_is_missing_stops_the_whole_click(
        self, devices: Devices, screen: dict[str, Any]
    ):
        collection = (
            ObjectCollectionBuilder()
            .with_images(_state_image("ok"))
            .with_locations(Location(1, 2))
            .build()
        )

        result = await Action().perform(ClickOptionsBuilder().build(), collection)

        assert not result.success
        assert result.output_text == "Could not find 'ok': not on the screen"
        assert devices.log == []

    async def test_a_location_is_clicked_at_its_offset(self, devices: Devices):
        region = Region(100, 200, 40, 20)
        in_region = Location(region=region, position=Position(0.5, 0.5), offset_y=7)

        await Action().perform(
            ClickOptionsBuilder().build(),
            _to(Location(10, 20, offset_x=3, offset_y=-4), in_region),
        )

        assert [entry[1:3] for entry in devices.log] == [(13, 16), (120, 217)]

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
        press = (
            MousePressOptions.builder()
            .set_button(MouseButton.RIGHT)
            .set_press_duration(1.0)
            .set_pause_after_press(2.0)
            .set_pause_after_release(4.0)
            .build()
        )
        options = (
            DragOptionsBuilder()
            .set_mouse_press_options(press)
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
            ("down", 1, 2, RIGHT),
            ("wait", 3.1),
            ("move", 3, 4, 0.7),
            ("up", None, None, RIGHT),
            ("wait", 4.2),
        ]

    @pytest.mark.parametrize(
        "refused, reason, log",
        [
            ({"down"}, "down", ["down"]),
            ({"move"}, "move", ["down", "wait", "move", "up"]),
            ({"up"}, "up", ["down", "wait", "move", "up"]),
            ({"move", "up"}, "move", ["down", "wait", "move", "up"]),
        ],
    )
    async def test_a_step_that_breaks_fails_and_releases_what_was_pressed(
        self, devices: Devices, refused: set[Any], reason: str, log: list[str]
    ):
        devices.refuse = refused

        result = await Action().perform(
            DragOptionsBuilder().build(), _to(Location(1, 2)), _to(Location(3, 4))
        )

        assert not result.success
        assert "did not drag from (1, 2) to (3, 4)" in result.output_text
        assert f"'{reason}' failed" in result.output_text
        assert [entry[0] for entry in devices.log] == log

    async def test_drags_from_and_to_state_images(
        self, devices: Devices, screen: dict[str, Any]
    ):
        screen.update(file=[_at(100, 5)], bin=[_at(2000, 50)])
        ends = [
            ObjectCollectionBuilder().with_images(_state_image(name)).build()
            for name in ("file", "bin")
        ]

        result = await Action().perform(DragOptionsBuilder().build(), *ends)

        assert result.success
        assert _points(result) == [(-1820, 5), (80, 50)]

        del screen["bin"]
        devices.log.clear()
        result = await Action().perform(DragOptionsBuilder().build(), *ends)

        assert not result.success
        assert result.output_text == "Could not find 'bin': not on the screen"
        assert devices.log == []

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

        assert devices.log == [("type", "hello", 0.02)]
        assert result.success
        assert result.text == "hello"

    async def test_modifiers_are_held_and_released(self, devices: Devices):
        options = TypeOptionsBuilder().set_modifiers("CTRL+SHIFT").build()
        collection = ObjectCollectionBuilder().with_strings("a").build()

        await Action().perform(options, collection)

        assert devices.log == [
            ("key_down", "ctrl"),
            ("key_down", "shift"),
            ("type", "a", 0.02),
            ("key_up", "shift"),
            ("key_up", "ctrl"),
        ]

    @pytest.mark.parametrize(
        "refused, reason, released",
        [
            ({"type"}, "'type' failed", ["shift", "ctrl"]),
            ({("key_down", "shift")}, "'key_down' failed", ["ctrl"]),
            ({("key_down", "ctrl")}, "'key_down' failed", []),
            ({("key_up", "shift")}, "'key_up' failed", ["shift", "ctrl"]),
            ({"key_up"}, "at shift", ["shift", "ctrl"]),
            ({"type", "key_up"}, "'type' failed", ["shift", "ctrl"]),
        ],
    )
    async def test_a_key_that_breaks_fails_and_releases_every_held_one(
        self, devices: Devices, refused: set[Any], reason: str, released: list[str]
    ):
        devices.refuse = refused
        options = TypeOptionsBuilder().set_modifiers("CTRL+SHIFT").build()
        collection = ObjectCollectionBuilder().with_strings("a").build()

        result = await Action().perform(options, collection)

        assert not result.success
        assert reason in result.output_text
        assert [e[1] for e in devices.log if e[0] == "key_up"] == released

    async def test_types_with_the_delay_of_the_options(self, devices: Devices):
        options = TypeOptionsBuilder().set_type_delay(0.25).build()
        collection = ObjectCollectionBuilder().with_strings("ab").build()

        await Action().perform(options, collection)

        assert devices.log == [("type", "ab", 0.25)]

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
        assert devices.log == [("click", -1820, 5, LEFT, 1), ("type", "hi", 0.02)]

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

    @pytest.mark.parametrize("error", [None, RuntimeError("no display")])
    def test_highlight_draws_or_says_that_it_did_not(
        self, monkeypatch: pytest.MonkeyPatch, error: Exception | None
    ):
        drawn: list[tuple[int, int]] = []

        def show(overlay: HighlightOverlay) -> None:
            drawn.append((overlay.x, overlay.y))
            if error:
                raise error

        monkeypatch.setattr(HighlightOverlay, "show", show)

        result = Match(_at(100, 5)).highlight()

        assert drawn == [(-1820, 5)]
        assert result.success is (error is None)
        assert result.output_text == ("no display" if error else "")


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

    def test_wait_waits(self, devices: Devices):
        assert Actions().wait(1.5).success
        assert devices.log == [("wait", 1.5)]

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
        result = Actions().key("ENTER")
        assert not result.success
        assert "device broke" in result.output_text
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


def _result(*matches: Match, monitor: int | None = None) -> ActionResult:
    builder = ActionResultBuilder().with_monitor_index(monitor)
    for match in matches:
        builder.add_match(match)
    return builder.build()


class TestMergedResults:
    """A merged match stays where it was on the screen."""

    @pytest.mark.parametrize(
        "merge", [ResultMerger.add_all_results, ResultMerger.add_match_objects]
    )
    async def test_of_clicks_and_finds_on_different_monitors(self, merge: Any):
        clicked = await Action().click(Location(10, 10))
        desktop = _result(Match(_at(100, 5)))
        primary = _result(Match(_at(100, 5)), monitor=1)

        merged = merge(merge(clicked, desktop), primary)

        assert _points(merged) == [(10, 10), (-1820, 5), (100, 5)]
        assert merged.matches[1].region == Region(-1825, 0, 10, 10)

    @pytest.mark.parametrize(
        "merge",
        [
            ResultMerger.add_all_results,
            ResultMerger.add_match_objects,
            ResultMerger.add_non_match_results,
        ],
    )
    async def test_of_the_same_kind(self, merge: Any):
        clicked = await Action().click(Location(10, 10))
        merged = merge(clicked, _result())
        assert _points(merged) == [(10, 10)]

        primary = _result(Match(_at(100, 5)), monitor=1)
        merged = merge(primary, _result(monitor=0))
        assert _points(merged) == [(100, 5)]
        assert merged.matches == primary.matches

    async def test_a_match_on_the_screen_is_not_translated_again(self):
        clicked = await Action().click(Location(10, 10))

        assert _points(_result(*clicked.matches)) == [(10, 10)]


async def test_find_says_why_it_could_not_search(screen: dict[str, Any]):
    screen["ok"] = "capture broke"
    collection = ObjectCollectionBuilder().with_images(_state_image("ok")).build()

    result = await Action().perform(PatternFindOptionsBuilder().build(), collection)

    assert not result.success
    assert "capture broke" in result.output_text


def test_an_element_in_a_browser_page_has_no_screen_point():
    in_page = (
        ActionResultBuilder()
        .add_match(Match(match_object=ModelMatch(target=Location(5, 6), score=1.0)))
        .with_screen_coordinates()
        .without_screen_position()
        .build()
    )
    collection = ObjectCollectionBuilder().with_matches(in_page).build()

    with pytest.raises(RuntimeError, match="browser page"):
        screen_points(collection)


def test_merging_keeps_elements_of_a_browser_page_off_the_screen():
    match = Match(match_object=ModelMatch(target=Location(5, 6), score=1.0))
    on_screen = ActionResultBuilder().add_match(match).build()
    in_page = ActionResultBuilder().add_match(match).without_screen_position().build()
    empty = ActionResultBuilder().build()

    assert not ResultMerger.add_all_results(in_page, empty).has_screen_position
    assert not ResultMerger.add_match_objects(empty, in_page).has_screen_position
    assert not ResultMerger.add_non_match_results(in_page, empty).has_screen_position
    assert ResultMerger.add_all_results(on_screen, empty).has_screen_position
    with pytest.raises(ValueError, match="browser page"):
        ResultMerger.add_all_results(on_screen, in_page)
