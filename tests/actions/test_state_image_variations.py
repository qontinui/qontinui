"""Find and MoveMouse see every image of a StateImage, not only the first."""

import asyncio
from typing import Any

import numpy as np
import pytest

import qontinui
from qontinui.actions.action_result import ActionResultBuilder
from qontinui.actions.basic.find import Find, PatternFindOptionsBuilder
from qontinui.actions.basic.find.pattern_find_options import DoOnEach, Strategy
from qontinui.actions.basic.mouse import MouseMoveOptionsBuilder, MoveMouse
from qontinui.actions.find import FindAction, FindOptions, FindResult
from qontinui.actions.find.matches import Matches
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.actions.find.state_image_find import find_state_images
from qontinui.actions.object_collection import ObjectCollectionBuilder
from qontinui.coordinates import CoordinateService
from qontinui.coordinates.virtual_desktop import VirtualDesktopInfo
from qontinui.mock.mock_time import MockTime
from qontinui.model.element import (
    Image,
    Location,
    MatchAdjustmentOptions,
    Pattern,
    Region,
)
from qontinui.model.match import Match
from qontinui.model.search_regions import SearchRegions
from qontinui.model.state.state_image import StateImage
from qontinui.wrappers.mouse import Mouse
from qontinui.wrappers.time_wrapper import TimeWrapper

# A monitor left of the primary, so the virtual desktop starts at a negative x.
LEFT = {"left": -1920, "top": 0, "width": 1920, "height": 1080}
PRIMARY = {"left": 0, "top": 0, "width": 1920, "height": 1080}
DESKTOP = {"left": -1920, "top": 0, "width": 3840, "height": 1080}


@pytest.fixture(autouse=True)
def monitors(monkeypatch: pytest.MonkeyPatch) -> None:
    service = CoordinateService.__new__(CoordinateService)
    service._virtual_desktop = VirtualDesktopInfo.from_mss_monitors([DESKTOP, LEFT, PRIMARY])
    monkeypatch.setattr(CoordinateService, "_instance", service)


def _match(x: int, similarity: float, width: int = 10) -> Match:
    region = Region(x, 0, width, 10)
    return Match(target=Location(x + width // 2, 5, region=region), score=similarity)


class _FindAction(FindAction):
    """Finds each image where `shown` says; `errors` fail."""

    def __init__(
        self,
        shown: dict[str, list[Match]] | None = None,
        errors: dict[str, str] | None = None,
    ) -> None:
        self.shown = shown or {}
        self.errors = errors or {}
        self.calls: list[list[str]] = []
        self.regions: list[list[Region]] = []
        self.monitors: list[int | None] = []

    async def find(self, pattern: Any, options: Any = None, *_: Any) -> Any:
        self.calls.append([p.name for p in pattern])
        self.regions.append(options.search_regions)
        self.monitors.append(options.search_regions_monitor)
        return [
            FindResult(
                matches=Matches(self.shown.get(p.name, [])[: None if options.find_all else 1]),
                found=p.name in self.shown,
                pattern_name=p.name,
                debug_data=({"error": self.errors[p.name]} if p.name in self.errors else None),
            )
            for p in pattern
        ]


def _state_image(*names: str) -> StateImage:
    images = [Image.from_numpy(np.zeros((10, 10, 3), dtype=np.uint8), name=name) for name in names]
    return StateImage(image=images[0], additional_images=images[1:])


def _collection(*state_images: StateImage) -> Any:
    builder = ObjectCollectionBuilder()
    for state_image in state_images:
        builder.with_images(state_image)
    return builder.build()


async def _find(find_action: FindAction, *state_images: StateImage) -> Any:
    result = ActionResultBuilder(PatternFindOptionsBuilder().build())
    await Find(find_action=find_action).perform(result, _collection(*state_images))
    return result.build()


@pytest.mark.parametrize(
    "strategy, on_each, found, searches",
    [
        (None, None, [0, 20, 40, 60], 3),
        (Strategy.ALL, None, [0, 20, 40, 60], 3),
        (Strategy.FIRST, None, [0], 2),
        (Strategy.BEST, None, [60], 3),
        (Strategy.EACH, DoOnEach.BEST, [20, 60], 3),
    ],
)
async def test_the_strategy_selects_the_matches(
    strategy: Strategy | None, on_each: DoOnEach | None, found: list[int], searches: int
):
    find_action = _FindAction(
        {
            "a": [_match(0, 0.8), _match(20, 0.85)],
            "b": [_match(40, 0.82), _match(60, 0.9)],
        }
    )
    builder = PatternFindOptionsBuilder()
    if strategy:
        builder.set_strategy(strategy)
    if on_each:
        builder.set_do_on_each(on_each)
    result = ActionResultBuilder(builder.build())

    await Find(find_action=find_action).perform(
        result, _collection(_state_image("gone"), _state_image("a"), _state_image("b"))
    )

    assert [m.region.x for m in result.build().matches] == found
    assert len(find_action.calls) == searches


@pytest.mark.parametrize("on_each, found", [(DoOnEach.FIRST, 0), (DoOnEach.BEST, 50)])
async def test_each_takes_the_first_or_the_best_image_of_a_state_image(
    on_each: DoOnEach, found: int
):
    find_action = _FindAction({"light": [_match(0, 0.8)], "hover": [_match(50, 0.9)]})
    options = PatternFindOptionsBuilder().set_strategy(Strategy.EACH).set_do_on_each(on_each)
    result = ActionResultBuilder(options.build())

    await Find(find_action=find_action).perform(
        result, _collection(_in_regions(light=TOP, hover=BOTTOM))
    )

    assert [m.region.x for m in result.build().matches] == [found]


async def test_find_sees_the_second_variation():
    find_action = _FindAction({"dark": [_match(50, 0.9)]})

    result = await _find(find_action, _state_image("light", "dark"))

    assert result.success
    assert [m.region.x for m in result.matches] == [50]


async def test_find_without_any_variation_on_screen_does_not_succeed():
    result = await _find(_FindAction(), _state_image("light", "dark"))

    assert not result.success


async def test_move_mouse_moves_once_per_state_image(monkeypatch: pytest.MonkeyPatch):
    moves: list[tuple[int, int]] = []

    def move(x: int, y: int, duration: float = 0.0) -> bool:
        moves.append((x, y))
        return True

    monkeypatch.setattr(Mouse, "move", move)
    find_action = _FindAction(
        {
            "light": [_match(0, 0.85)],
            "dark": [_match(100, 0.95)],
            "ok": [_match(200, 0.9)],
        }
    )
    result = ActionResultBuilder(MouseMoveOptionsBuilder().build())

    # The whole desktop is captured, so an image's own monitor shifts nothing
    ok = _state_image("ok")
    ok.monitors = [1]

    await MoveMouse(find_action=find_action).perform(
        result, _collection(_state_image("light", "dark"), ok)
    )

    assert result.build().success
    assert moves == [(-1815, 5), (-1715, 5)]


async def test_similar_state_images_are_both_found(monkeypatch: pytest.MonkeyPatch):
    """The real matcher, on a screen where both StateImages match one place."""
    rng = np.random.default_rng(0)
    screen = rng.integers(0, 256, (80, 120, 3), dtype=np.uint8)
    template = screen[20:44, 30:60].copy()
    monkeypatch.setattr("qontinui.hal.factory.HALFactory.get_screen_capture", lambda: None)
    real = RealFindImplementation()
    monkeypatch.setattr(real.screenshot_provider, "capture", lambda monitor=None: screen)
    find_action = FindAction()
    find_action._wrapper._real_impl = real

    state_images = [
        StateImage(
            image=Image.from_numpy(template, name=f"{name}-1"),
            additional_images=[Image.from_numpy(template, name=f"{name}-2")],
        )
        for name in ("a", "b")
    ]
    results = await find_state_images(
        find_action, state_images, FindOptions(similarity=0.9, find_all=True)
    )

    assert [len(result.matches) for result in results] == [1, 1]
    assert all(result.found for result in results)


@pytest.mark.parametrize("find_all, expected", [(True, [2, 80]), (False, [2])])
async def test_overlapping_variations_give_one_match(find_all: bool, expected: list[int]):
    find_action = _FindAction(
        {"light": [_match(0, 0.8), _match(80, 0.85)], "dark": [_match(2, 0.95)]}
    )

    (result,) = await find_state_images(
        find_action, [_state_image("light", "dark")], FindOptions(find_all=find_all)
    )

    assert [m.region.x for m in result.matches] == expected


@pytest.mark.parametrize("dark_shown", [False, True])
async def test_failed_variation_is_reported_only_if_nothing_was_found(
    dark_shown: bool,
):
    find_action = _FindAction(
        {"dark": [_match(0, 0.9)]} if dark_shown else {}, {"light": "capture broke"}
    )

    (result,) = await find_state_images(find_action, [_state_image("light", "dark")], FindOptions())

    assert result.found is dark_shown
    assert result.debug_data == (None if dark_shown else {"error": "capture broke"})


@pytest.mark.parametrize("broken_first", [False, True])
async def test_image_without_pixels_does_not_hide_the_other_variations(
    caplog: pytest.LogCaptureFixture, broken_first: bool
):
    good = Image.from_numpy(np.zeros((10, 10, 3), dtype=np.uint8), name="good")
    images = [good, Image(name="broken")]
    if broken_first:
        images.reverse()
    state_image = StateImage(image=images[0], additional_images=images[1:])

    result = await _find(_FindAction({"good": [_match(50, 0.9)]}), state_image)

    assert [m.region.x for m in result.matches] == [50]
    assert "Could not search" not in caplog.text


async def test_state_image_without_any_usable_image_reports_why(
    caplog: pytest.LogCaptureFixture,
):
    find_action = _FindAction({"ok": [_match(50, 0.9)]})

    broken, ok = await find_state_images(
        find_action,
        [
            StateImage(
                image=Image(name="broken"),
                name="button",
                additional_images=[Image(name="broken-too")],
            ),
            _state_image("ok"),
        ],
        FindOptions(),
    )

    assert not broken.found
    assert broken.pattern_name == "button"
    assert "image 'broken'" in broken.debug_data["error"]
    assert "image 'broken-too'" in broken.debug_data["error"]
    assert "Could not search for 'button'" in caplog.text
    assert ok.found
    assert find_action.calls == [["ok"]]


async def test_a_variation_that_is_no_image_is_reported():
    state_image = _state_image("good")
    state_image.additional_images = ["good.png"]  # type: ignore[list-item]

    patterns, errors = state_image.build_patterns()

    assert [(p.name, image_id) for p, image_id in patterns] == [("good", None)]
    assert len(errors) == 1 and errors[0].startswith("image 'str':")


async def test_an_unusable_image_does_not_shift_the_ids_of_the_others():
    state_image = _state_image("first", "good")
    state_image.image = "bad.png"  # type: ignore[assignment]
    state_image.image_ids = ["bad-id", "good-id"]

    patterns, _ = state_image.build_patterns()

    assert [(p.name, image_id) for p, image_id in patterns] == [("good", "good-id")]


async def test_single_colour_variations_report_why_they_cannot_match(
    monkeypatch: pytest.MonkeyPatch,
):
    """Through the real matcher, which searches both in one batch first."""
    screen = np.random.default_rng(0).integers(0, 256, (80, 120, 3), dtype=np.uint8)
    monkeypatch.setattr("qontinui.hal.factory.HALFactory.get_screen_capture", lambda: None)
    real = RealFindImplementation()
    monkeypatch.setattr(real.screenshot_provider, "capture", lambda monitor=None: screen)
    find_action = FindAction()
    find_action._wrapper._real_impl = real

    (result,) = await find_state_images(
        find_action, [_state_image("light", "dark")], FindOptions(similarity=0.9)
    )

    assert not result.found
    assert result.debug_data and "single colour" in result.debug_data["error"]


TOP = Region(0, 0, 100, 50)
BOTTOM = Region(0, 50, 100, 50)


def _in_regions(**regions: Region | None) -> StateImage:
    """A StateImage with a pattern per name, each limited to its region, if any."""
    patterns = []
    for name, region in regions.items():
        pixels = np.zeros((10, 10, 3), dtype=np.uint8)
        pattern = Pattern.from_image(Image.from_numpy(pixels, name=name))
        pattern.set_search_regions_to(region)
        patterns.append(pattern)
    return StateImage(image=patterns[0], additional_images=patterns[1:])


async def test_find_searches_each_variation_in_its_own_regions():
    find_action = _FindAction({"dark": [_match(50, 0.9)]})
    state_image = _in_regions(light=TOP, hover=BOTTOM, dark=TOP, plain=None)

    [result] = await find_state_images(find_action, [state_image], FindOptions())

    # Variations with equal regions share a search, and a hit makes the rest needless
    assert find_action.calls == [["light", "dark"]]
    assert find_action.regions == [[TOP]]
    assert [m.region.x for m in result.matches.to_list()] == [50]


async def test_find_tries_the_other_regions_until_a_variation_is_found():
    find_action = _FindAction({"hover": [_match(50, 0.9)]})
    state_image = _in_regions(light=TOP, hover=BOTTOM, plain=None)

    [result] = await find_state_images(find_action, [state_image], FindOptions())

    assert find_action.calls == [["light"], ["hover"]]
    assert find_action.regions == [[TOP], [BOTTOM]]
    assert result.found


async def test_find_all_searches_the_regions_of_every_variation():
    find_action = _FindAction({"light": [_match(0, 0.9)], "hover": [_match(50, 0.8)]})
    state_image = _in_regions(light=TOP, hover=BOTTOM)

    result = await _find(find_action, state_image)

    assert find_action.calls == [["light"], ["hover"]]
    assert [m.region.x for m in result.matches] == [0, 50]


async def test_the_regions_of_the_find_win():
    find_action = _FindAction()
    options = FindOptions(search_regions=[BOTTOM])

    await find_state_images(find_action, [_in_regions(light=TOP, dark=None)], options)

    assert find_action.calls == [["light", "dark"]]
    assert find_action.regions == [[BOTTOM]]


async def test_without_regions_the_variations_share_one_search():
    find_action = _FindAction()

    await _find(find_action, _state_image("light", "dark"))

    assert find_action.calls == [["light", "dark"]]
    assert find_action.regions == [[]]


async def test_the_regions_of_the_state_image_are_for_variations_without_any():
    find_action = _FindAction()
    state_image = _in_regions(light=TOP, dark=None)
    state_image.set_search_regions(SearchRegions([BOTTOM]))

    await _find(find_action, state_image)

    assert find_action.calls == [["light"], ["dark"]]
    assert find_action.regions == [[TOP], [BOTTOM]]


async def test_the_regions_of_the_options_replace_those_of_the_state_image():
    find_action = _FindAction()
    regions = SearchRegions([BOTTOM])
    regions.monitor_index = 1
    builder = PatternFindOptionsBuilder().set_search_regions(regions)
    result = ActionResultBuilder(builder.build())

    await Find(find_action=find_action).perform(result, _collection(_in_regions(light=TOP)))

    assert find_action.regions == [[BOTTOM]]
    assert find_action.monitors == [1]


@pytest.mark.parametrize(
    "duration, shown_at, looks, found",
    [(None, 0.5, 1, False), (2.0, 1.0, 3, True), (1.2, 9.0, 4, False), (1.2, 1.2, 4, True)],
)
async def test_a_find_looks_again_for_its_search_duration(
    monkeypatch: pytest.MonkeyPatch,
    duration: float | None,
    shown_at: float,
    looks: int,
    found: bool,
):
    clock = MockTime()
    start = clock.now()
    monkeypatch.setattr(TimeWrapper, "is_mock_mode", lambda _self: True)
    monkeypatch.setattr(TimeWrapper, "mock_time", clock)

    class Appears(_FindAction):
        async def find(self, *args: Any) -> Any:
            if (clock.now() - start).total_seconds() >= shown_at:
                self.shown = {"a": [_match(0, 0.9)]}
            return await super().find(*args)

    builder = PatternFindOptionsBuilder()
    if duration is not None:
        builder.set_search_duration(duration)
    result = ActionResultBuilder(builder.build())
    find_action = Appears()
    await Find(find_action=find_action).perform(result, _collection(_state_image("a")))

    assert result.build().success is found
    assert len(find_action.calls) == looks


async def test_other_tasks_run_before_a_find_looks_again(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(TimeWrapper, "is_mock_mode", lambda _self: False)
    find_action = _FindAction()
    looks_before: list[int] = []

    async def other() -> None:
        await asyncio.sleep(0.01)
        looks_before.append(len(find_action.calls))

    builder = PatternFindOptionsBuilder().set_search_duration(0.2)
    find = Find(find_action=find_action)
    result = ActionResultBuilder(builder.build())
    await asyncio.gather(find.perform(result, _collection(_state_image("a"))), other())

    assert len(find_action.calls) == 2
    assert looks_before == [1]


async def test_move_mouse_does_not_look_outside_the_regions(
    monkeypatch: pytest.MonkeyPatch,
):
    moves: list[tuple[int, int]] = []
    monkeypatch.setattr(Mouse, "move", lambda x, y, _duration: moves.append((x, y)))
    find_action = _FindAction()
    result = ActionResultBuilder(MouseMoveOptionsBuilder().build())

    await MoveMouse(find_action=find_action).perform(result, _collection(_in_regions(light=TOP)))

    assert find_action.regions == [[TOP]]
    assert not result.build().success
    assert moves == []


def test_the_regions_of_a_state_image_do_not_reach_a_shared_pattern():
    shared = _in_regions(light=None).image
    regions = SearchRegions([TOP])
    regions.monitor_index = 1
    limited = StateImage(image=shared).set_search_regions(regions)
    fixed = StateImage(image=shared).set_search_region(BOTTOM)

    for _ in range(2):
        assert limited.get_pattern().search_regions == regions
        assert fixed.get_pattern().get_regions_for_search() == [BOTTOM]

    assert shared.search_regions.is_empty()


async def _found_by(
    builder: PatternFindOptionsBuilder, find_action: FindAction, *state_images: StateImage
) -> list[tuple[int, int]]:
    """The screen points of what the basic find returns."""
    result = ActionResultBuilder(builder.build())
    await Find(find_action=find_action).perform(result, _collection(*state_images))
    found = result.build()
    points = [found.to_screen(match) for match in found.matches]
    return [(point.x, point.y) for point in points]


@pytest.mark.parametrize("limit, xs", [(-1, [5, 45, 65]), (0, [5, 45, 65]), (2, [65, 45])])
async def test_the_best_matches_are_kept_up_to_the_limit(limit: int, xs: list[int]):
    find_action = _FindAction({"a": [_match(0, 0.8), _match(40, 0.85), _match(60, 0.9)]})
    builder = PatternFindOptionsBuilder().set_max_matches_to_act_on(limit)
    found = await _found_by(builder, find_action, _state_image("a"))
    assert found == [(x - 1920, 5) for x in xs]


@pytest.mark.parametrize("limit, limit_reached", [(0, False), (2, True), (3, False)])
async def test_the_result_says_that_matches_were_left_out(limit: int, limit_reached: bool):
    find_action = _FindAction({"a": [_match(0, 0.8), _match(40, 0.85), _match(60, 0.9)]})
    options = PatternFindOptionsBuilder().set_max_matches_to_act_on(limit).build()
    result = ActionResultBuilder(options)
    await Find(find_action=find_action).perform(result, _collection(_state_image("a")))
    assert result.build().limit_reached is limit_reached


async def test_the_basic_find_adjusts_its_matches():
    find_action = _FindAction({"a": [_match(0, 0.8)]})
    adjustment = MatchAdjustmentOptions(add_x=100, absolute_h=40)
    builder = PatternFindOptionsBuilder().set_match_adjustment(adjustment)
    assert await _found_by(builder, find_action, _state_image("a")) == [(-1815, 20)]
    assert await _found_by(
        PatternFindOptionsBuilder(builder.build()), find_action, _state_image("a")
    ) == [(-1815, 20)]


@pytest.mark.parametrize(
    "strategy, points", [(Strategy.ALL, [(105, 25), (305, 25)]), (Strategy.FIRST, [(105, 25)])]
)
async def test_defined_regions_are_found_without_a_search(
    strategy: Strategy, points: list[tuple[int, int]]
):
    find_action = _FindAction()
    state_image = _state_image("light", "dark")
    regions = SearchRegions([Region(100, 20, 10, 10), Region(300, 20, 10, 10)])
    state_image.set_search_regions(regions)
    builder = PatternFindOptionsBuilder().set_strategy(strategy).set_use_defined_region(True)

    assert await _found_by(builder, find_action, state_image) == points
    regions.monitor_index = 0
    on_left = [(x - 1920, y) for x, y in points]
    assert await _found_by(builder, find_action, state_image) == on_left
    regions.set_fixed_region(Region(500, 20, 10, 10))
    assert await _found_by(builder, find_action, state_image) == [(-1415, 25)]
    assert find_action.calls == []


async def test_defined_regions_are_cut_to_the_monitors_of_the_image():
    builder = PatternFindOptionsBuilder().set_strategy(Strategy.ALL).set_use_defined_region(True)
    state_image = _state_image("light")
    state_image.monitors = [0]
    regions = SearchRegions([Region(-10, 20, 100, 10), Region(300, 20, 10, 10)])
    state_image.set_search_regions(regions)

    assert await _found_by(builder, _FindAction(), state_image) == [(-5, 25)]


@pytest.mark.parametrize("fixed", [False, True])
async def test_a_defined_region_off_the_monitors_of_the_image_is_reported(fixed: bool):
    state_image = _state_image("light")
    state_image.monitors = [0]
    regions = SearchRegions([Region(300, 20, 10, 10)])
    if fixed:
        regions.set_fixed_region(Region(300, 20, 10, 10))
    state_image.set_search_regions(regions)
    builder = PatternFindOptionsBuilder().set_use_defined_region(True)
    result = ActionResultBuilder(builder.build())
    await Find(find_action=_FindAction()).perform(result, _collection(state_image))

    failed = result.build()
    assert not failed.success
    assert "image 'light': the region" in failed.output_text
    assert "is outside of" in failed.output_text


async def test_a_fixed_region_on_a_monitor_that_does_not_exist_is_reported():
    state_image = _state_image("light")
    regions = SearchRegions()
    regions.set_fixed_region(Region(300, 20, 10, 10))
    regions.monitor_index = 9
    state_image.set_search_regions(regions)
    builder = PatternFindOptionsBuilder().set_use_defined_region(True)
    result = ActionResultBuilder(builder.build())
    await Find(find_action=_FindAction()).perform(result, _collection(state_image))

    failed = result.build()
    assert not failed.success
    assert "image 'light': " in failed.output_text
    assert "onitor" in failed.output_text and "9" in failed.output_text


async def test_a_state_image_without_a_region_has_none_to_use():
    builder = PatternFindOptionsBuilder().set_use_defined_region(True)
    result = ActionResultBuilder(builder.build())
    await Find(find_action=_FindAction()).perform(result, _collection(_state_image("a")))
    failed = result.build()
    assert not failed.success
    assert failed.output_text == "image 'a': it has no region"


@pytest.mark.parametrize("x, adjusted_x", [(10, 100), (15, 200), (20, 300), (0, -100)])
def test_an_adjusted_target_keeps_its_place_in_the_region(x: int, adjusted_x: int):
    target = Location(x, 12, region=Region(10, 10, 10, 10))
    adjusted = MatchAdjustmentOptions(add_x=90, add_w=190).apply_to(target)
    assert (adjusted.x, adjusted.y) == (adjusted_x, 12)


def test_the_package_exports_the_options_that_a_find_takes():
    assert qontinui.FindOptions is FindOptions


async def test_images_on_different_monitors_share_one_search(
    monkeypatch: pytest.MonkeyPatch,
):
    """So that a mock find, and its chance, is one look for each image."""
    monitors = {"a": [0], "b": [2]}
    monkeypatch.setattr(
        "qontinui.configured_search.registry.get_image_metadata",
        lambda image_id: {"monitors": monitors[image_id]},
    )
    state_image = _state_image("light", "dark")
    state_image.image_ids = ["a", "b"]
    find_action = _FindAction()

    await find_state_images(find_action, [state_image], FindOptions())

    assert find_action.calls == [["light", "dark"]]
