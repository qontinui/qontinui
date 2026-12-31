"""The other find paths agree with a single-pattern find.

A colour screen is compared in one channel order, a batch find applies regions
and monitors like a single find, and Find searches every search region. The
screen is a drawn frame behind a fake HAL; no test here touches the real one.
"""

import threading
import time

import cv2
import numpy as np
import pytest

from qontinui.actions.find import FindAction
from qontinui.actions.find.find_options import FindOptions
from qontinui.actions.find.find_result import FindResult
from qontinui.actions.find.matches import Matches
from qontinui.actions.find.state_image_find import find_state_images
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.find import Find, FindImage
from qontinui.find.backends.cascade import CascadeDetector
from qontinui.find.backends.invariant_match_backend import InvariantMatchBackend
from qontinui.healing import VisionHealer
from qontinui.model.element import Pattern, Region
from qontinui.model.search_regions import SearchRegions
from qontinui.model.state.state_image import StateImage
from qontinui.reporting.events import EventCollector, EventType
from qontinui.validation import VisualValidator

from .test_search_region_applied_once import (
    FakeScreen,
    H,
    W,
    _boxes,
    action_cache,
    find_one,
    make_find,
)

__all__ = ["action_cache", "make_find"]


def _colour_icon(seed):
    """Colour noise, stored as BGR like every pattern."""
    return np.random.default_rng(seed).integers(0, 256, (H, W, 3), np.uint8)


RED_BLUE = _colour_icon(11)
OTHER = _colour_icon(12)


def _screen(*placed, **kwargs):
    screen = FakeScreen([], **kwargs)
    for pixels, x, y in placed:
        screen.draw(x, y, pixels[..., ::-1])  # the screen is RGB
    return screen


def _pattern(pixels, name):
    return Pattern.from_image(pixels.copy(), name=name)


def _blocks(seed):
    """A few areas of similar colours."""
    colours = np.random.default_rng(seed).integers(90, 150, (2, 3, 3), np.uint8)
    return cv2.resize(colours, (W, H), interpolation=cv2.INTER_NEAREST)


def _in_gray(pixels):
    return cv2.cvtColor(cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def _inverted(pixels):
    """The same edges in other colours."""
    return 255 - pixels


def _noisy(pixels):
    noise = np.random.default_rng(3).normal(0, 15, pixels.shape)
    return (pixels + noise).clip(0, 255).astype(np.uint8)


def test_single_find_matches_a_colour_image_in_the_normal_match(make_find):
    find = make_find(_screen((RED_BLUE, 600, 550)))

    result = find_one(find, _pattern(RED_BLUE, "colour"), FindOptions(similarity=0.95))

    assert _boxes(result) == [(600, 550, W, H)]
    assert result.matches.to_list()[0].similarity > 0.99


def test_single_find_does_not_match_the_channel_swapped_image(make_find):
    find = make_find(_screen((RED_BLUE, 600, 550)))

    result = find_one(
        find, _pattern(RED_BLUE[..., ::-1], "swapped"), FindOptions(similarity=0.95)
    )

    assert not result.found


class TestBatch:
    @pytest.mark.asyncio
    async def test_region_is_absolute_on_a_monitor_left_of_the_primary(self, make_find):
        screen = _screen(
            (RED_BLUE, -600, 100),
            (OTHER, -500, 100),
            monitors=((0, 0, 1000, 900), (-800, 0, 800, 900)),
        )
        find = make_find(screen)

        results = await find.execute(
            [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")],
            FindOptions(search_regions=[Region(-650, 50, 300, 200)]),
        )

        # Frame coordinates, the same as a single find
        assert [_boxes(r) for r in results] == [
            [(200, 100, W, H)],
            [(300, 100, W, H)],
        ]

    @pytest.mark.asyncio
    async def test_searches_the_requested_monitor(self, make_find):
        screen = _screen(
            (RED_BLUE, 100, 100),
            (RED_BLUE, 1300, 200),
            (OTHER, 1400, 200),
            monitors=((0, 0, 1000, 900), (1000, 0, 1000, 900)),
        )
        find = make_find(screen)

        results = await find.execute(
            [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")],
            FindOptions(monitor_index=1, search_regions=[Region(250, 150, 300, 200)]),
        )

        assert [_boxes(r) for r in results] == [
            [(300, 200, W, H)],
            [(400, 200, W, H)],
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wanted", [True, False])
    @pytest.mark.parametrize(
        "option, images, change, similarity",
        [
            ({"grayscale": True}, (RED_BLUE, OTHER), _in_gray, 0.95),
            ({"edge_detection": True}, (RED_BLUE, OTHER), _inverted, 0.8),
            ({"color_tolerance": 125}, (_blocks(11), _blocks(12)), _noisy, 0.85),
        ],
        ids=["grayscale", "edge_detection", "color_tolerance"],
    )
    async def test_finds_changed_images_only_with_the_option_for_it(
        self, make_find, option, images, change, similarity, wanted
    ):
        first, second = images
        find = make_find(_screen((change(first), 100, 100), (change(second), 500, 100)))
        options = FindOptions(similarity=similarity, **(option if wanted else {}))

        results = await find.execute(
            [_pattern(first, "a"), _pattern(second, "b")], options
        )

        found = [[(100, 100, W, H)], [(500, 100, W, H)]]
        assert [_boxes(r) for r in results] == (found if wanted else [[], []])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wanted", [True, False])
    async def test_finds_turned_images_only_if_asked(self, make_find, wanted):
        turned = [np.rot90(pixels) for pixels in (RED_BLUE, OTHER)]
        find = make_find(
            _screen((turned[0], 100, 100), (turned[1], 500, 100)),
            CascadeDetector([InvariantMatchBackend()]),
        )

        results = await find.execute(
            [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")],
            FindOptions(similarity=0.95, rotation_invariant=wanted),
        )

        assert [r.found for r in results] == [wanted] * 2

    @pytest.mark.asyncio
    async def test_each_image_is_cached_if_asked(self, make_find, action_cache):
        find = make_find(_screen((RED_BLUE, 100, 100), (OTHER, 500, 100)))
        patterns = [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")]

        await find.execute(patterns, FindOptions(store_in_cache=True))
        find.template_matcher = None  # a search would fail
        results = await find.execute(patterns, FindOptions(use_cache=True))

        assert [_boxes(r) for r in results] == [
            [(100, 100, W, H)],
            [(500, 100, W, H)],
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wanted", [True, False])
    async def test_each_image_is_healed_if_asked(self, make_find, monkeypatch, wanted):
        smaller = [cv2.resize(pixels, (24, 16)) for pixels in (RED_BLUE, OTHER)]
        find = make_find(_screen((smaller[0], 100, 100), (smaller[1], 500, 100)))
        healer = VisionHealer()
        monkeypatch.setattr("qontinui.healing.get_vision_healer", lambda: healer)

        results = await find.execute(
            [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")],
            FindOptions(similarity=0.95, enable_healing=wanted),
        )

        healed = [[(100, 100, 24, 16)], [(500, 100, 24, 16)]]
        assert [_boxes(r) for r in results] == (healed if wanted else [[], []])

    @pytest.mark.asyncio
    async def test_finds_all_gray_copies_beside_the_coloured_ones(self, make_find):
        find = make_find(
            _screen(
                (RED_BLUE, 100, 100),
                (_in_gray(RED_BLUE), 100, 300),
                (OTHER, 500, 100),
                (_in_gray(OTHER), 500, 300),
            )
        )

        results = await find.execute(
            [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")],
            FindOptions(similarity=0.95, grayscale=True, find_all=True),
        )

        assert [_boxes(r) for r in results] == [
            [(100, 100, W, H), (100, 300, W, H)],
            [(500, 100, W, H), (500, 300, W, H)],
        ]

    @pytest.mark.asyncio
    async def test_lists_the_best_candidates_of_each_image_if_asked(self, make_find):
        find = make_find(_screen((RED_BLUE, 100, 100), (OTHER, 500, 100)))

        results = await find.execute(
            [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")],
            FindOptions(collect_debug=True),
        )

        assert [r.debug_data["top_matches"][0]["location"]["x"] for r in results] == [
            100,
            500,
        ]

    @pytest.mark.asyncio
    async def test_the_change_is_checked_for_each_image_if_asked(
        self, make_find, monkeypatch
    ):
        find = make_find(_screen((RED_BLUE, 100, 100), (OTHER, 500, 100)))
        validator = VisualValidator()
        validate = validator.validate
        checked = []

        def count(before, after):
            checked.append(before)
            return validate(before, after)

        monkeypatch.setattr(validator, "validate", count)
        monkeypatch.setattr(
            "qontinui.validation.get_visual_validator", lambda: validator
        )
        before = np.zeros((900, 1000, 3), np.uint8)

        await find.execute(
            [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")],
            FindOptions(enable_validation=True, pre_screenshot=before),
        )

        assert [image is before for image in checked] == [True, True]

    @pytest.mark.asyncio
    async def test_the_debug_data_of_each_image_tells_of_the_change(self, make_find):
        find = make_find(_screen((RED_BLUE, 100, 100), (OTHER, 500, 100)))

        results = await find.execute(
            [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")],
            FindOptions(
                collect_debug=True,
                enable_validation=True,
                pre_screenshot=np.zeros((900, 1000, 3), np.uint8),
            ),
        )

        assert [r.debug_data["validation"]["success"] for r in results] == [True] * 2

    @pytest.mark.asyncio
    async def test_patterns_do_not_suppress_each_other(self, make_find):
        find = make_find(_screen((RED_BLUE, 100, 100)))

        results = await find.execute(
            [_pattern(RED_BLUE, "a"), _pattern(RED_BLUE, "b")], FindOptions()
        )

        assert [_boxes(r) for r in results] == [[(100, 100, W, H)]] * 2

    @pytest.mark.asyncio
    async def test_finds_patterns_that_share_a_name(self, make_find):
        find = make_find(_screen((RED_BLUE, 100, 100), (OTHER, 500, 100)))

        results = await find.execute(
            [_pattern(RED_BLUE, "x"), _pattern(OTHER, "x")], FindOptions()
        )

        assert [_boxes(r) for r in results] == [
            [(100, 100, W, H)],
            [(500, 100, W, H)],
        ]

    @pytest.mark.asyncio
    async def test_a_missing_pattern_gets_a_single_find(self, make_find, monkeypatch):
        find = make_find(_screen((RED_BLUE, 600, 550)))
        singles = []
        single = find._execute_single

        def spy(pattern, options):
            singles.append(pattern.name)
            return single(pattern, options)

        monkeypatch.setattr(find, "_execute_single", spy)

        results = await find.execute(
            [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")], FindOptions()
        )

        assert singles == ["b"]
        assert [r.pattern_name for r in results] == ["a", "b"]
        assert [r.found for r in results] == [True, False]

    @pytest.fixture
    def find_variations(self, make_find, monkeypatch):
        """Finds a StateImage of "a", which may be visible, and "b", which is not:
        its result, and the variations that got a single find."""
        monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", False)

        async def run(visible, find_all=False):
            find = make_find(_screen(*([(RED_BLUE, 600, 550)] if visible else [])))
            singles = []
            single = find._execute_single

            def spy(pattern, options):
                singles.append(pattern.name)
                return single(pattern, options)

            monkeypatch.setattr(find, "_execute_single", spy)
            find_action = FindAction()
            find_action._wrapper._real_impl = find
            state_image = StateImage(
                image=_pattern(RED_BLUE, "a"), additional_images=[_pattern(OTHER, "b")]
            )
            (result,) = await find_state_images(
                find_action, [state_image], FindOptions(find_all=find_all)
            )
            return result, sorted(singles)

        return run

    @pytest.mark.asyncio
    async def test_missing_variation_of_a_found_image_gets_no_single_find(
        self, find_variations
    ):
        result, singles = await find_variations(visible=True)
        assert (result.found, singles) == (True, [])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "visible, find_all, expected",
        [(True, True, ["b"]), (False, False, ["a", "b"])],
        ids=["all-wanted", "none-found"],
    )
    async def test_missing_variation_gets_a_single_find_when_it_may_matter(
        self, find_variations, visible, find_all, expected
    ):
        result, singles = await find_variations(visible, find_all)
        assert (result.found, singles) == (visible, expected)

    @pytest.mark.asyncio
    async def test_match_event_is_like_a_single_finds(self, make_find):
        find = make_find(_screen((RED_BLUE, 100, 100), (OTHER, 500, 100)))

        with EventCollector([EventType.MATCH_ATTEMPTED]) as collector:
            await find.execute(
                [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")], FindOptions()
            )

        for event in collector.get_events():
            assert {"image_id", "location", "screenshot_base64"} <= set(event.data)
        assert len(collector.get_events()) == 2

    @pytest.mark.asyncio
    async def test_names_with_an_at_sign_stay_separate(self, make_find):
        find = make_find(_screen((RED_BLUE, 100, 100)))

        results = await find.execute(
            [_pattern(RED_BLUE, "icon"), _pattern(RED_BLUE, "icon@2x")], FindOptions()
        )

        assert [_boxes(r) for r in results] == [[(100, 100, W, H)]] * 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("find_all, count", [(False, 1), (True, 2)])
    async def test_honours_find_all(self, make_find, find_all, count):
        find = make_find(
            _screen((RED_BLUE, 100, 100), (RED_BLUE, 300, 100), (OTHER, 500, 100))
        )

        results = await find.execute(
            [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")],
            FindOptions(find_all=find_all),
        )

        assert len(results[0].matches.to_list()) == count

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_batch_matching", [True, False])
    @pytest.mark.parametrize("max_concurrent", [1, 2])
    async def test_limits_concurrent_single_finds(
        self, make_find, monkeypatch, use_batch_matching, max_concurrent
    ):
        find = make_find(_screen())
        lock = threading.Lock()
        running = 0
        peak = 0

        def single(pattern, options):
            nonlocal running, peak
            with lock:
                running += 1
                peak = max(peak, running)
            time.sleep(0.05)
            with lock:
                running -= 1
            return FindResult(
                matches=Matches(),
                found=False,
                pattern_name=pattern.name,
                duration_ms=0,
            )

        monkeypatch.setattr(find, "_execute_single", single)
        names = ["a", "b", "c", "d"]

        results = await find.execute(
            [_pattern(OTHER, name) for name in names],
            FindOptions(use_batch_matching=use_batch_matching),
            max_concurrent=max_concurrent,
        )

        assert [r.pattern_name for r in results] == names
        assert peak == max_concurrent

    @pytest.mark.asyncio
    async def test_rejects_a_limit_below_one(self, make_find):
        find = make_find(_screen())

        with pytest.raises(ValueError, match="max_concurrent"):
            await find.execute([_pattern(OTHER, "a")], FindOptions(), max_concurrent=0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mock", [True, False])
    async def test_wrapper_rejects_a_limit_below_one(self, monkeypatch, mock):
        monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", mock)

        with pytest.raises(ValueError, match="max_concurrent"):
            await FindAction().find(
                _pattern(OTHER, "a"), FindOptions(), max_concurrent=0
            )


@pytest.mark.parametrize("find_class", [Find, FindImage])
class TestSearchRegions:
    @pytest.fixture(autouse=True)
    def real_mode(self, monkeypatch):
        monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", False)

    def _find(self, make_find, find_class, screen):
        finder = find_class().pattern(_pattern(RED_BLUE, "icon"))
        finder._find_action = FindAction()
        finder._find_action._wrapper._real_impl = make_find(screen)
        return finder

    @pytest.mark.asyncio
    async def test_searches_only_a_fixed_region(self, make_find, find_class):
        screen = _screen((RED_BLUE, 600, 550), (RED_BLUE, 100, 100))
        finder = self._find(make_find, find_class, screen)
        regions = SearchRegions([Region(50, 50, 200, 200)])
        regions.set_fixed_region(Region(550, 500, 200, 200))

        results = await finder.search_region(regions).find_all(True).execute()

        assert [(m.region.x, m.region.y) for m in results.matches] == [(600, 550)]
        assert results.search_region == regions.fixed_region

    @pytest.mark.asyncio
    async def test_finds_an_image_in_the_second_region(self, make_find, find_class):
        finder = self._find(make_find, find_class, _screen((RED_BLUE, 600, 550)))
        regions = SearchRegions()
        regions.add_region(Region(0, 0, 100, 100))
        regions.add_region(Region(550, 500, 200, 200))

        results = await finder.search_region(regions).find_all(True).execute()

        assert [(m.region.x, m.region.y) for m in results.matches] == [(600, 550)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("find_all, count", [(False, 1), (True, 2)])
    async def test_merges_overlapping_regions(
        self, make_find, find_class, find_all, count
    ):
        screen = _screen((RED_BLUE, 600, 550), (RED_BLUE, 100, 100))
        finder = self._find(make_find, find_class, screen)
        regions = SearchRegions()
        for region in (
            Region(550, 500, 200, 200),
            Region(580, 520, 200, 200),
            Region(50, 50, 200, 200),
        ):
            regions.add_region(region)

        results = await finder.search_region(regions).find_all(find_all).execute()

        assert len(results.matches.to_list()) == count

    @pytest.mark.asyncio
    async def test_keeps_the_best_match_of_a_later_region(self, make_find, find_class):
        weaker = RED_BLUE.copy()
        weaker[:8, :10] = 0
        screen = _screen((weaker, 100, 100), (RED_BLUE, 600, 550))
        finder = self._find(make_find, find_class, screen)
        regions = SearchRegions()
        regions.add_region(Region(50, 50, 200, 200))
        regions.add_region(Region(550, 500, 200, 200))

        results = (
            await finder.search_region(regions)
            .similarity(0.5)
            .find_all(False)
            .execute()
        )

        assert [(m.region.x, m.region.y) for m in results.matches] == [(600, 550)]
        assert results.search_region == regions.regions[1]

    @pytest.mark.asyncio
    async def test_reports_the_matching_region_left_of_the_primary(
        self, make_find, find_class
    ):
        screen = _screen(
            (RED_BLUE, -600, 100),
            monitors=((0, 0, 1000, 900), (-800, 0, 800, 900)),
        )
        finder = self._find(make_find, find_class, screen)
        regions = SearchRegions()
        regions.add_region(Region(100, 50, 300, 200))
        regions.add_region(Region(-650, 50, 300, 200))

        results = await finder.search_region(regions).find_all(False).execute()

        assert results.matches.size() == 1
        assert results.search_region == regions.regions[1]

    @pytest.mark.asyncio
    async def test_mock_find_runs_once(self, monkeypatch, find_class):
        monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", True)
        finder = find_class().pattern(_pattern(RED_BLUE, "icon"))
        searched = []

        async def find(pattern, options):
            searched.append(options.search_regions)
            return FindResult(
                matches=Matches(), found=False, pattern_name="icon", duration_ms=0
            )

        monkeypatch.setattr(finder._find_action, "find", find)
        regions = SearchRegions()
        regions.add_region(Region(0, 0, 100, 100))
        regions.add_region(Region(550, 500, 200, 200))

        await finder.search_region(regions).execute()

        assert searched == [regions.regions[:1]]


@pytest.mark.parametrize("fixed", [False, True])
def test_a_list_of_missing_regions_is_not_defined(fixed):
    regions = SearchRegions()
    regions.regions = [None]  # type: ignore[list-item]

    assert regions.is_empty()
    assert not regions.is_defined(fixed)


def test_a_copy_drops_missing_regions():
    regions = SearchRegions()
    regions.regions = [None, Region(1, 2, 3, 4)]  # type: ignore[list-item]

    assert SearchRegions(regions).regions == [Region(1, 2, 3, 4)]


@pytest.mark.parametrize("from_list", [False, True])
def test_missing_regions_are_not_stored(from_list):
    given = [None, Region(1, 2, 3, 4)]
    if from_list:
        regions = SearchRegions(given)  # type: ignore[arg-type]
    else:
        regions = SearchRegions()
        regions.set_regions(given)  # type: ignore[arg-type]

    assert regions.regions == [Region(1, 2, 3, 4)]
    assert regions.get_regions(fixed=False) == [Region(1, 2, 3, 4)]
