"""A search region is applied to the captured frame exactly once.

The screen is a drawn frame behind a fake HAL whose capture_region really
crops, so a region that is applied twice searches the wrong pixels. No test
here touches the real screen.
"""

import asyncio
import base64

import cv2
import numpy as np
import pytest
from PIL import Image

from qontinui import navigation_api
from qontinui.actions.find.find_options import FindOptions
from qontinui.actions.find.find_options_builder import (
    CascadeContext,
    build_find_options,
)
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.cache import ActionCache, get_action_cache, set_action_cache
from qontinui.config.models.search import SearchOptions
from qontinui.find.backends.base import DetectionBackend, DetectionResult
from qontinui.find.backends.cascade import CascadeDetector, MatchSettings
from qontinui.find.filters import RegionFilter
from qontinui.find.find_executor import FindExecutor
from qontinui.find.matchers import CachedTemplateMatcher, TemplateMatcher
from qontinui.find.screenshot import (
    CachedScreenshotProvider,
    PureActionsScreenshotProvider,
)
from qontinui.hal.config import HALConfig
from qontinui.hal.factory import HALFactory
from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher
from qontinui.hal.interfaces.screen_capture import Monitor
from qontinui.healing import (
    ElementLocation,
    HealingResult,
    HealingStrategy,
    VisionHealer,
)
from qontinui.model.element import Image as ModelImage
from qontinui.model.element import Pattern, Region
from qontinui.model.search_regions import SearchRegions
from qontinui.model.state.state import State
from qontinui.model.state.state_image import StateImage
from qontinui.reporting.events import EventCollector, EventType
from qontinui.vision_exceptions import VisualSearchError

# An image is searched for alone, or with another one in the same find
PATHS = ["alone", "with another image"]

W, H = 30, 20
REGION = Region(500, 500, 200, 200)


def _noise(width, height, seed, low=0, high=256):
    """Gray noise, so that RGB and BGR are the same picture."""
    gray = np.random.default_rng(seed).integers(low, high, (height, width, 1), np.uint8)
    return np.repeat(gray, 3, axis=2)


ICON = _noise(W, H, seed=1)
OTHER_ICON = _noise(W, H, seed=4)


class FakeScreen:
    """HAL screen capture over a drawn desktop, in absolute coordinates."""

    def __init__(self, icons, monitors=((0, 0, 1000, 900),)):
        self.config = HALConfig()
        self.monitors = [
            Monitor(i, *bounds, is_primary=bounds[:2] == (0, 0))
            for i, bounds in enumerate(monitors)
        ]
        self.left = min(m.x for m in self.monitors)
        self.top = min(m.y for m in self.monitors)
        right = max(m.x + m.width for m in self.monitors)
        bottom = max(m.y + m.height for m in self.monitors)
        self.desktop = _noise(right - self.left, bottom - self.top, 2, 100, 110)
        for x, y in icons:
            self.draw(x, y, ICON)

    def draw(self, x, y, pixels):
        x, y = x - self.left, y - self.top
        self.desktop[y : y + pixels.shape[0], x : x + pixels.shape[1]] = pixels

    def _grab(self, x, y, width, height):
        # Like the real one, pixels outside the desktop come back black
        image = Image.fromarray(self.desktop)
        x, y = x - self.left, y - self.top
        return image.crop((x, y, x + width, y + height))

    def capture_screen(self, monitor=None):
        if monitor is not None:
            m = self.monitors[monitor]
            return self._grab(m.x, m.y, m.width, m.height)
        if not self.config.enable_multi_monitor:
            m = self.get_primary_monitor()
            return self._grab(m.x, m.y, m.width, m.height)
        return Image.fromarray(self.desktop)

    def capture_region(self, x, y, width, height, monitor=None):
        if monitor is not None:
            x, y = x + self.monitors[monitor].x, y + self.monitors[monitor].y
        return self._grab(x, y, width, height)

    def get_monitors(self):
        return list(self.monitors)

    def get_primary_monitor(self):
        return next(m for m in self.monitors if m.is_primary)


class FixedBackend(DetectionBackend):
    """Finds a drawn icon like the real backends, or returns a given box."""

    name = "fixed"

    def __init__(self, box=None, confidence=0.95):
        self.box = box
        self.confidence = confidence
        self.seen = None
        self.sizes = []

    def find(self, needle, haystack, config):
        self.seen = np.array(haystack)
        self.sizes.append(self.seen.shape[:2])
        if self.box:
            x, y, w, h = self.box
        else:
            result = cv2.matchTemplate(self.seen, ICON, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(result)
            w, h = W, H
            if score < 0.8:
                return []
        return [
            DetectionResult(
                x, y, w, h, confidence=self.confidence, backend_name=self.name
            )
        ]

    def supports(self, needle_type):
        return True

    def estimated_cost_ms(self):
        return 1.0


@pytest.fixture
def pattern():
    return Pattern.from_image(ICON.copy(), name="icon")


@pytest.fixture
def action_cache(tmp_path):
    previous = get_action_cache()
    cache = ActionCache(cache_dir=tmp_path / "cache")
    set_action_cache(cache)
    yield cache
    set_action_cache(previous)


@pytest.fixture
def make_find(monkeypatch):
    def make(screen, cascade=None):
        monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *a, **k: screen)
        monkeypatch.setattr(
            RealFindImplementation, "_create_cascade_detector", lambda *a: cascade
        )
        return RealFindImplementation()

    return make


def _boxes(result):
    return sorted(
        (r.x, r.y, r.width, r.height)
        for r in (m.target.region for m in result.matches.to_list())
    )


def find_one(find, pattern, options, path="alone"):
    """The result of a pattern that is searched for alone or with another image."""
    patterns = [pattern]
    if path != "alone":
        patterns.append(Pattern.from_image(OTHER_ICON.copy(), name="other"))
    return asyncio.run(find.execute(patterns, options))[0]


def _search_options(*regions):
    fields = ("x", "y", "width", "height")
    return SearchOptions.model_validate(
        {"searchRegions": [{f: getattr(r, f) for f in fields} for r in regions]}
    )


def _executor_boxes(matches):
    return sorted((m.region.x, m.region.y) for m in matches)


def _decode(encoded):
    data = np.frombuffer(base64.b64decode(encoded), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class TestRealFind:
    def test_finds_image_inside_region_in_screen_coordinates(self, make_find, pattern):
        find = make_find(FakeScreen([(600, 550)]))

        result = find_one(find, pattern, FindOptions(search_regions=[REGION]))

        assert _boxes(result) == [(600, 550, W, H)]
        target = result.matches.to_list()[0].target
        assert (target.x, target.y) == (615, 560)

    def test_same_location_with_and_without_region(self, make_find, pattern):
        find = make_find(FakeScreen([(600, 550)]))

        with_region = find_one(find, pattern, FindOptions(search_regions=[REGION]))
        without = find_one(find, pattern, FindOptions())

        assert _boxes(with_region) == _boxes(without) == [(600, 550, W, H)]

    def test_find_all_returns_only_matches_inside(self, make_find, pattern):
        # The third one is half inside
        icons = [(510, 510), (660, 670), (690, 600), (100, 100)]
        find = make_find(FakeScreen(icons))

        result = find_one(
            find, pattern, FindOptions(search_regions=[REGION], find_all=True)
        )

        assert _boxes(result) == [(510, 510, W, H), (660, 670, W, H)]

    @pytest.mark.parametrize("region", [(-50, -40, 100, 100), (950, 850, 100, 100)])
    def test_region_over_the_edge_stays_inside_it(self, make_find, pattern, region):
        # (60, 20) is where a region at x=-50 would reach if only x was clamped
        find = make_find(FakeScreen([(60, 20)]))
        options = FindOptions(search_regions=[Region(*region)])

        assert _boxes(find_one(find, pattern, options)) == []

        find.screenshot_provider.screen.draw(5, 10, ICON)
        find.screenshot_provider.screen.draw(960, 870, ICON)
        found = _boxes(find_one(find, pattern, options))
        assert found == [(5, 10, W, H) if region[0] < 0 else (960, 870, W, H)]

    def test_region_off_the_screen_says_so(self, make_find, pattern):
        find = make_find(FakeScreen([(600, 550)]))

        result = find_one(
            find, pattern, FindOptions(search_regions=[Region(5000, 5000, 100, 100)])
        )

        assert not result.found
        assert "does not overlap" in result.debug_data["error"]

    @pytest.mark.parametrize(
        "variant", [{"grayscale": True}, {"color_tolerance": 25}, {"grayscale": False}]
    )
    def test_preprocessing_variants(self, make_find, pattern, variant):
        find = make_find(FakeScreen([(600, 550)]))

        result = find_one(
            find, pattern, FindOptions(search_regions=[REGION], **variant)
        )

        assert _boxes(result) == [(600, 550, W, H)]


class TestMonitors:
    MONITORS = ((0, 0, 1000, 900), (-800, 100, 800, 700))

    def test_region_and_match_are_relative_to_the_monitor(self, make_find, pattern):
        # Monitor-relative (600, 450) on the left monitor
        find = make_find(FakeScreen([(-200, 550)], self.MONITORS))

        options = FindOptions(
            search_regions=[Region(500, 400, 200, 200)], monitor_index=1
        )

        assert _boxes(find_one(find, pattern, options)) == [(600, 450, W, H)]

    @pytest.mark.parametrize("source", ["state_image", "pattern"])
    def test_configured_region_is_absolute_on_a_monitor_search(
        self, make_find, pattern, source
    ):
        # StateImage and Pattern regions are absolute screen coordinates
        find = make_find(FakeScreen([(-200, 550)], self.MONITORS))
        regions = SearchRegions([Region(-300, 500, 200, 200)])
        state_image = None
        if source == "state_image":
            state_image = StateImage(image=ModelImage(ICON), name="icon")
            state_image.set_search_regions(regions)
        else:
            pattern.search_regions = regions

        options = build_find_options(
            CascadeContext(None, pattern, state_image, None, monitor_index=1)
        )

        assert _boxes(find_one(find, pattern, options)) == [(600, 450, W, H)]

    def test_region_from_action_config_is_relative_to_the_monitor(
        self, make_find, pattern
    ):
        find = make_find(FakeScreen([(-200, 550)], self.MONITORS))
        search_options = SearchOptions.model_validate(
            {"searchRegions": [{"x": 500, "y": 400, "width": 200, "height": 200}]}
        )

        options = build_find_options(
            CascadeContext(search_options, pattern, None, None, monitor_index=1)
        )

        assert _boxes(find_one(find, pattern, options)) == [(600, 450, W, H)]

    def test_absolute_region_when_frame_starts_left_of_the_primary(
        self, make_find, pattern
    ):
        # Without a monitor index a region is absolute, and a match is relative
        # to the top-left of all monitors, here (-800, 0).
        find = make_find(FakeScreen([(-200, 550), (600, 550)], self.MONITORS))

        left = FindOptions(search_regions=[Region(-800, 100, 800, 700)])
        primary = FindOptions(search_regions=[REGION])

        assert _boxes(find_one(find, pattern, left)) == [(600, 550, W, H)]
        assert _boxes(find_one(find, pattern, primary)) == [(1400, 550, W, H)]

    def test_absolute_region_when_only_the_primary_is_captured(
        self, make_find, pattern
    ):
        screen = FakeScreen([(600, 550)], self.MONITORS)
        screen.config.enable_multi_monitor = False
        find = make_find(screen)

        result = find_one(find, pattern, FindOptions(search_regions=[REGION]))

        assert _boxes(result) == [(600, 550, W, H)]


class TestRegionsOnSeveralMonitors:
    """The regions of a StateImage or Pattern are absolute, so one image can have
    a region on each monitor. Those on the captured screen are searched."""

    MONITORS = TestMonitors.MONITORS
    PRIMARY = Region(0, 0, 1000, 900)
    LEFT = Region(-800, 100, 800, 700)

    @staticmethod
    def _options(pattern, regions, source="state_image", monitor_index=1):
        state_image = None
        if source == "state_image":
            state_image = StateImage(image=ModelImage(ICON), name="icon")
            state_image.set_search_regions(regions)
        else:
            pattern.search_regions = regions
        return build_find_options(
            CascadeContext(
                None, pattern, state_image, None, monitor_index=monitor_index
            )
        )

    @pytest.mark.parametrize("count", [1, 2])
    @pytest.mark.parametrize("source", ["state_image", "pattern"])
    def test_region_on_another_monitor_is_skipped(
        self, make_find, pattern, source, count
    ):
        # Icons at (600, 450) and (100, 200) on the left monitor
        screen = FakeScreen([(-200, 550)], self.MONITORS)
        screen.draw(-700, 300, OTHER_ICON)
        find = make_find(screen)
        other = Pattern.from_image(OTHER_ICON.copy(), name="other")
        patterns = [pattern, other][:count]
        options = self._options(
            pattern, SearchRegions([self.PRIMARY, self.LEFT]), source
        )

        results = asyncio.run(find.execute(patterns, options))

        expected = [[(600, 450, W, H)], [(100, 200, W, H)]]
        assert [_boxes(result) for result in results] == expected[:count]

    @pytest.mark.parametrize(
        "monitors, regions, sizes",
        [
            pytest.param(
                MONITORS,
                [Region(-100, 100, 1000, 700), LEFT],
                [(700, 800), (700, 100)],
                id="reaches over from the right",
            ),
            pytest.param(
                ((0, 0, 1000, 900), (0, 900, 1000, 900)),
                [Region(0, 0, 1000, 1000), Region(0, 900, 1000, 900)],
                [(900, 1000), (100, 1000)],
                id="reaches down from above",
            ),
            pytest.param(
                MONITORS,
                # The centre of the first is on the primary monitor
                [Region(-800, 0, 1800, 900), Region(-800, 100, 100, 100)],
                [(700, 800), (100, 100)],
                id="covers the monitor",
            ),
        ],
    )
    def test_region_that_only_reaches_onto_the_monitor_is_tried_last(
        self, make_find, pattern, monitors, regions, sizes
    ):
        # Nothing is drawn, so the cascade tries every region, in order
        backend = FixedBackend()
        find = make_find(FakeScreen([], monitors), CascadeDetector(backends=[backend]))

        find_one(find, pattern, self._options(pattern, SearchRegions(regions)))

        assert backend.sizes == sizes

    def test_region_reaching_over_is_searched_when_it_is_the_only_one(
        self, make_find, pattern
    ):
        find = make_find(FakeScreen([(-200, 550)], self.MONITORS))
        reaching = Region(-300, 500, 1000, 200)
        options = self._options(pattern, SearchRegions([reaching]))

        assert _boxes(find_one(find, pattern, options)) == [(600, 450, W, H)]

    @pytest.mark.parametrize("source", ["state_image", "pattern"])
    def test_only_missing_regions_search_the_whole_monitor(
        self, make_find, pattern, source
    ):
        find = make_find(FakeScreen([(-200, 550)], self.MONITORS))
        options = self._options(pattern, SearchRegions([None]), source)

        assert options.search_regions == []
        assert _boxes(find_one(find, pattern, options)) == [(600, 450, W, H)]

    def test_missing_regions_are_skipped(self, pattern):
        regions = SearchRegions([None, self.PRIMARY, None, self.LEFT])

        options = self._options(pattern, regions)

        assert options.search_regions == [self.PRIMARY, self.LEFT]
        assert options.search_regions_are_absolute

    def test_only_the_fixed_region_is_searched(self, make_find, pattern):
        find = make_find(FakeScreen([(-200, 550)], self.MONITORS))
        regions = SearchRegions([self.LEFT])
        regions.fixed_region = self.PRIMARY

        result = find_one(find, pattern, self._options(pattern, regions))

        assert not result.found
        assert "does not overlap the captured screen" in result.debug_data["error"]

    def test_no_region_on_the_captured_screen_is_an_error(self, make_find, pattern):
        find = make_find(FakeScreen([(-200, 550)], self.MONITORS))
        elsewhere = Region(200, 200, 100, 100)
        options = self._options(pattern, SearchRegions([self.PRIMARY, elsewhere]))

        result = find_one(find, pattern, options)

        assert not result.found
        assert result.debug_data["error"] == (
            f"Search region {self.PRIMARY} or {elsewhere} does not overlap the captured screen"
        )

    def test_primary_monitor_alone_uses_its_own_region(self, make_find, pattern):
        screen = FakeScreen([(600, 550)], self.MONITORS)
        screen.config.enable_multi_monitor = False
        find = make_find(screen)
        regions = SearchRegions([self.LEFT, self.PRIMARY])

        options = self._options(pattern, regions, monitor_index=None)

        assert _boxes(find_one(find, pattern, options)) == [(600, 550, W, H)]

    def test_explicit_and_json_regions_are_relative_to_the_monitor(self, pattern):
        pattern.search_regions = SearchRegions([self.PRIMARY, self.LEFT])
        search_options = _search_options(self.PRIMARY, REGION)
        ctx = CascadeContext(None, pattern, None, None, monitor_index=1)
        json_ctx = CascadeContext(search_options, pattern, None, None, monitor_index=1)

        explicit = build_find_options(ctx, explicit_search_region=REGION)

        assert explicit.search_regions == [REGION]
        assert not explicit.search_regions_are_absolute
        from_json = build_find_options(json_ctx)
        assert from_json.search_regions == [self.PRIMARY, REGION]
        assert not from_json.search_regions_are_absolute


class TestSeveralRegions:
    """Every region on the captured screen is searched and the matches merged."""

    FIRST = Region(50, 50, 200, 200)
    SLIVER = Region(700, 100, 8, 400)

    def test_an_image_only_in_a_later_region_is_found(self, monkeypatch, pattern):
        screen = FakeScreen([(600, 550)])
        monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *a, **k: screen)
        find = RealFindImplementation()
        pattern.search_regions = SearchRegions([self.FIRST, REGION])
        options = build_find_options(CascadeContext(None, pattern, None, None))
        absent = Pattern.from_image(OTHER_ICON.copy(), name="absent")

        [single] = asyncio.run(find.execute([pattern], options))
        batch, missed = asyncio.run(find.execute([pattern, absent], options))

        assert _boxes(single) == _boxes(batch) == [(600, 550, W, H)]
        assert not missed.found

    def test_a_state_seen_only_in_a_later_area_is_visible(self, monkeypatch):
        screen = FakeScreen([(600, 550)])
        monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *a, **k: screen)
        states = []
        for state_id, pixels in enumerate((ICON, OTHER_ICON)):
            image = StateImage(ModelImage.from_numpy(pixels), name=f"image-{state_id}")
            image.set_search_regions(SearchRegions([self.FIRST, REGION]))
            state = State(f"state-{state_id}", id=state_id)
            state.add_state_image(image)
            states.append(state)

        visibility = asyncio.run(navigation_api._search_states(states, None))

        assert visibility.found == {0}
        assert visibility.not_found == {1}

    @pytest.mark.parametrize("path", PATHS)
    @pytest.mark.parametrize("source", ["state_image", "pattern"])
    def test_each_path_finds_an_image_in_a_later_region_of_a_monitor(
        self, make_find, pattern, source, path
    ):
        # Both regions are on the left monitor, which starts at (-800, 100)
        find = make_find(FakeScreen([(-200, 550)], TestMonitors.MONITORS))
        regions = SearchRegions(
            [Region(-800, 500, 200, 200), Region(-300, 500, 200, 200)]
        )
        options = TestRegionsOnSeveralMonitors._options(pattern, regions, source)

        result = find_one(find, pattern, options, path)

        assert _boxes(result) == [(600, 450, W, H)]
        target = result.matches.to_list()[0].target
        assert (target.x, target.y) == (615, 460)
        assert "error" not in (result.debug_data or {})

    @pytest.mark.parametrize("path", PATHS)
    def test_an_image_only_in_a_later_json_region_is_found(
        self, make_find, pattern, path
    ):
        # Relative to the left monitor, so the icon is at (600, 450)
        find = make_find(FakeScreen([(-200, 550)], TestMonitors.MONITORS))
        search_options = _search_options(self.FIRST, Region(500, 400, 200, 200))
        ctx = CascadeContext(search_options, pattern, None, None, monitor_index=1)

        result = find_one(find, pattern, build_find_options(ctx), path)

        assert _boxes(result) == [(600, 450, W, H)]

    @pytest.mark.parametrize("path", PATHS)
    def test_an_image_between_the_regions_is_not_found(self, make_find, pattern, path):
        find = make_find(FakeScreen([(400, 400)]))
        options = FindOptions(search_regions=[self.FIRST, REGION])

        assert not find_one(find, pattern, options, path).found

    @pytest.mark.parametrize("path", PATHS)
    def test_an_image_in_two_overlapping_regions_is_reported_once(
        self, make_find, pattern, path
    ):
        find = make_find(FakeScreen([(100, 100), (600, 550)]))
        overlapping = Region(550, 500, 200, 200)
        options = FindOptions(
            search_regions=[REGION, overlapping, self.FIRST], find_all=True
        )

        result = find_one(find, pattern, options, path)

        assert _boxes(result) == [(100, 100, W, H), (600, 550, W, H)]

    @pytest.mark.parametrize("path", PATHS)
    @pytest.mark.parametrize("order", [1, -1])
    def test_the_best_match_of_all_regions_wins(self, make_find, pattern, order, path):
        screen = FakeScreen([(600, 550)])
        noisy = ICON.astype(int) + _noise(W, H, seed=3, high=60)
        screen.draw(100, 100, noisy.clip(0, 255).astype(np.uint8))
        find = make_find(screen)
        options = FindOptions(search_regions=[self.FIRST], similarity=0.7)
        assert _boxes(find_one(find, pattern, options, path)) == [(100, 100, W, H)]

        options.search_regions = [self.FIRST, REGION][::order]

        assert _boxes(find_one(find, pattern, options, path)) == [(600, 550, W, H)]

    def test_only_the_fixed_region_is_searched(self, make_find, pattern):
        find = make_find(FakeScreen([(600, 550)]))
        pattern.search_regions = SearchRegions([REGION])
        pattern.search_regions.fixed_region = self.FIRST
        options = build_find_options(CascadeContext(None, pattern, None, None))

        result = find_one(find, pattern, options)

        assert options.search_regions == [self.FIRST]
        assert not result.found

    @pytest.mark.parametrize("path", PATHS)
    def test_a_region_smaller_than_the_image_is_left_out(
        self, make_find, pattern, path, caplog
    ):
        find = make_find(FakeScreen([(600, 550)]))
        options = FindOptions(search_regions=[self.SLIVER, REGION])

        result = find_one(find, pattern, options, path)

        assert _boxes(result) == [(600, 550, W, H)]
        assert "error" not in (result.debug_data or {})
        assert "cannot be matched" not in caplog.text

    def test_the_cascade_tries_a_slightly_too_small_region_last_and_no_sliver(
        self, make_find, pattern
    ):
        backend = FixedBackend()
        find = make_find(FakeScreen([]), CascadeDetector(backends=[backend]))
        small = Region(700, 100, 24, 16)

        find_one(
            find, pattern, FindOptions(search_regions=[self.SLIVER, small, REGION])
        )

        assert backend.sizes == [(200, 200), (16, 24)]

    @pytest.mark.parametrize("path", PATHS)
    def test_finds_a_smaller_copy_in_a_region_smaller_than_the_image(
        self, make_find, pattern, monkeypatch, path
    ):
        monkeypatch.setattr(OpenCVMatcher, "dpi_aware_scales", lambda *_: [0.8, 1.0])
        screen = FakeScreen([])
        screen.draw(702, 102, cv2.resize(ICON, (24, 16)))
        find = make_find(screen, CascadeDetector())
        options = FindOptions(
            search_regions=[Region(700, 100, W - 2, H - 2)], scale_invariant=True
        )

        result = find_one(find, pattern, options, path)

        assert _boxes(result) == [(702, 102, 24, 16)]

    @pytest.mark.parametrize("scale_invariant", [False, True])
    @pytest.mark.parametrize(
        "scales, small, sizes",
        [
            pytest.param([0.5, 1.0], (18, 12), [(12, 18)], id="holds a smaller copy"),
            pytest.param([0.5, 1.0], (10, 10), [], id="holds no copy"),
            pytest.param([1.0], (24, 16), [], id="no smaller size is tried"),
        ],
    )
    def test_a_region_smaller_than_the_image_without_a_match_is_an_error(
        self, make_find, pattern, monkeypatch, scales, small, sizes, scale_invariant
    ):
        monkeypatch.setattr(OpenCVMatcher, "dpi_aware_scales", lambda *_: scales)
        backend = FixedBackend()
        find = make_find(FakeScreen([]), CascadeDetector(backends=[backend]))
        options = FindOptions(
            search_regions=[Region(700, 100, *small)], scale_invariant=scale_invariant
        )

        result = find_one(find, pattern, options)

        assert not result.found
        assert "larger than the search area" in result.debug_data["error"]
        assert backend.sizes == (sizes if scale_invariant else [])

    @pytest.mark.parametrize("path", PATHS)
    @pytest.mark.parametrize("scale_invariant", [True, False])
    def test_finds_a_smaller_copy_on_a_screen_smaller_than_the_image(
        self, make_find, pattern, monkeypatch, path, scale_invariant
    ):
        monkeypatch.setattr(OpenCVMatcher, "dpi_aware_scales", lambda *_: [0.8, 1.0])
        find = make_find(FakeScreen([]), CascadeDetector())
        image = np.full((H - 2, W - 2, 3), 105, np.uint8)
        image[1:17, 1:25] = cv2.resize(ICON, (24, 16))
        options = FindOptions(image=image, scale_invariant=scale_invariant)

        result = find_one(find, pattern, options, path)

        assert _boxes(result) == ([(1, 1, 24, 16)] if scale_invariant else [])
        if not scale_invariant:
            assert "larger than the search area" in result.debug_data["error"]

    def test_healing_gets_no_region_that_only_the_cascade_can_use(
        self, make_find, pattern, monkeypatch
    ):
        monkeypatch.setattr(OpenCVMatcher, "dpi_aware_scales", lambda *_: [0.5, 1.0])
        backend = FixedBackend()
        find = make_find(FakeScreen([]), CascadeDetector(backends=[backend]))
        healed: list[tuple[int, ...]] = []
        monkeypatch.setattr(
            find,
            "_try_healing",
            lambda _pattern, image, *_: healed.append(image.shape[:2]) or [],
        )
        regions = [Region(700, 100, 18, 12), Region(700, 100, 24, 16), REGION]

        find_one(
            find,
            pattern,
            FindOptions(
                search_regions=regions, scale_invariant=True, enable_healing=True
            ),
        )

        assert backend.sizes == [(200, 200), (12, 18), (16, 24)]
        assert healed == [(200, 200), (16, 24)]

    def test_healing_finds_a_smaller_copy_in_a_region_smaller_than_the_image(
        self, make_find, pattern, monkeypatch
    ):
        screen = FakeScreen([])
        screen.draw(702, 102, cv2.resize(ICON, (24, 16)))
        find = make_find(screen)
        healer = VisionHealer()
        monkeypatch.setattr("qontinui.healing.get_vision_healer", lambda: healer)
        small = Region(700, 100, W - 2, H - 2)

        result = find_one(
            find,
            pattern,
            FindOptions(
                search_regions=[small, REGION], similarity=0.99, enable_healing=True
            ),
        )

        assert _boxes(result) == [(702, 102, 24, 16)]

    @pytest.mark.parametrize("path", PATHS)
    def test_only_regions_smaller_than_the_image_is_an_error(
        self, make_find, pattern, path
    ):
        find = make_find(FakeScreen([(600, 550)]))
        options = FindOptions(search_regions=[self.SLIVER, Region(100, 100, 200, 5)])

        result = find_one(find, pattern, options, path)

        assert not result.found
        assert "larger than the search area" in result.debug_data["error"]

    def test_each_image_is_found_in_its_own_region(self, make_find, pattern):
        screen = FakeScreen([(600, 550)])
        screen.draw(100, 100, OTHER_ICON)
        find = make_find(screen)
        other = Pattern.from_image(OTHER_ICON.copy(), name="other")
        captures = []
        capture = find.screenshot_provider.capture
        find.screenshot_provider.capture = lambda **k: (
            captures.append(k) or capture(**k)
        )

        results = asyncio.run(
            find.execute(
                [pattern, other], FindOptions(search_regions=[self.FIRST, REGION])
            )
        )

        assert [_boxes(r) for r in results] == [[(600, 550, W, H)], [(100, 100, W, H)]]
        # Both were judged on the same screenshot
        assert len(captures) == 1

    @pytest.mark.parametrize("drawn, searches", [([(600, 550)], 0), ([], 2)])
    def test_cascade_runs_only_if_no_region_matched(
        self, make_find, pattern, drawn, searches
    ):
        backend = FixedBackend()
        find = make_find(FakeScreen(drawn), CascadeDetector(backends=[backend]))

        result = find_one(
            find, pattern, FindOptions(search_regions=[self.FIRST, REGION])
        )

        assert result.found == bool(drawn)
        assert len(backend.sizes) == searches

    @pytest.mark.parametrize(
        "find_all, found",
        [(False, [(60, 60, W, H)]), (True, [(60, 60, W, H), (510, 510, W, H)])],
    )
    def test_cascade_stops_at_the_first_region_it_hits_in_unless_it_finds_all(
        self, make_find, pattern, find_all, found
    ):
        backend = FixedBackend(box=(10, 10, W, H))
        find = make_find(FakeScreen([]), CascadeDetector(backends=[backend]))

        result = find_one(
            find,
            pattern,
            FindOptions(search_regions=[self.FIRST, REGION], find_all=find_all),
        )

        assert _boxes(result) == found
        assert len(backend.sizes) == len(found)

    def test_cascade_finds_the_image_in_a_later_region(self, make_find, pattern):
        screen = FakeScreen([])
        noisy = ICON.astype(int) + _noise(W, H, seed=3, high=120)
        screen.draw(600, 550, noisy.clip(0, 255).astype(np.uint8))
        find = make_find(screen, CascadeDetector(backends=[FixedBackend()]))

        result = find_one(
            find,
            pattern,
            FindOptions(search_regions=[self.FIRST, REGION], similarity=0.94),
        )

        assert _boxes(result) == [(600, 550, W, H)]

    @pytest.mark.parametrize("position, tries", [((600, 550), 2), ((100, 100), 1)])
    def test_healing_stops_at_the_first_region_it_heals_in(
        self, make_find, pattern, monkeypatch, position, tries
    ):
        screen = FakeScreen([])
        noisy = ICON.astype(int) + _noise(W, H, seed=3, high=120)
        screen.draw(*position, noisy.clip(0, 255).astype(np.uint8))
        find = make_find(screen)
        healer = VisionHealer()
        seen = []
        heal = healer.heal
        monkeypatch.setattr(healer, "heal", lambda *a: seen.append(a) or heal(*a))
        monkeypatch.setattr("qontinui.healing.get_vision_healer", lambda: healer)

        result = find_one(
            find,
            pattern,
            FindOptions(
                search_regions=[self.FIRST, REGION],
                similarity=0.99,
                enable_healing=True,
            ),
        )

        assert _boxes(result) == [(*position, W, H)]
        assert len(seen) == tries

    def test_a_cached_location_in_a_later_region_is_a_hit(
        self, make_find, pattern, action_cache
    ):
        find = make_find(FakeScreen([(600, 550)]))
        options = FindOptions(
            search_regions=[self.FIRST, REGION], use_cache=True, store_in_cache=True
        )

        first = find_one(find, pattern, options)
        find.template_matcher = None  # a second search would fail
        second = find_one(find, pattern, options)

        assert _boxes(first) == _boxes(second) == [(600, 550, W, H)]

    @pytest.mark.parametrize("found", [True, False])
    def test_one_event_with_the_best_candidates_of_all_regions(
        self, make_find, pattern, found
    ):
        find = make_find(FakeScreen([(600, 550)] if found else []))
        overlapping = Region(550, 500, 200, 200)
        options = FindOptions(
            search_regions=[self.FIRST, REGION, overlapping], collect_debug=True
        )

        with EventCollector() as collector:
            result = find_one(find, pattern, options)

        assert result.found == found
        assert len(collector.get_events(EventType.MATCH_ATTEMPTED)) == 1
        candidates = result.debug_data["top_matches"]
        scores = [c["confidence"] for c in candidates]
        places = {(c["location"]["x"], c["location"]["y"]) for c in candidates}
        assert [c["rank"] for c in candidates] == [1, 2, 3, 4, 5]
        assert scores == sorted(scores, reverse=True)
        assert len(places) == 5
        if found:
            assert candidates[0]["location"] == {"x": 600, "y": 550}
            assert result.debug_data["why_failed"] is None
        else:
            assert f"{scores[0]:.4f}" in result.debug_data["why_failed"]


class TestFallbacks:
    # Too different for template matching at these similarities, so a fallback has to answer
    @pytest.fixture
    def screen(self):
        screen = FakeScreen([])
        noisy = ICON.astype(int) + _noise(W, H, seed=3, high=120)
        self.noisy = noisy.clip(0, 255).astype(np.uint8)
        screen.draw(600, 550, self.noisy)
        return screen

    def test_cascade_sees_only_the_region(self, make_find, pattern, screen):
        backend = FixedBackend()
        find = make_find(screen, CascadeDetector(backends=[backend]))

        # A better one outside must not win
        screen.draw(100, 100, ICON)
        result = find_one(
            find, pattern, FindOptions(search_regions=[REGION], similarity=0.94)
        )

        assert backend.seen.shape[:2] == (200, 200)
        assert _boxes(result) == [(600, 550, W, H)]
        target = result.matches.to_list()[0].target
        assert (target.x, target.y) == (615, 560)

    def test_cascade_box_over_the_edge_is_dropped(self, make_find, pattern, screen):
        find = make_find(
            screen, CascadeDetector(backends=[FixedBackend((190, 50, W, H))])
        )

        options = FindOptions(search_regions=[REGION], similarity=0.94)

        assert _boxes(find_one(find, pattern, options)) == []

    def _heal(self, monkeypatch, find, pattern, healer):
        monkeypatch.setattr("qontinui.healing.get_vision_healer", lambda: healer)
        return find_one(
            find,
            pattern,
            FindOptions(
                search_regions=[REGION],
                similarity=0.99,
                enable_healing=True,
                store_in_cache=True,
            ),
        )

    def test_healed_location_is_in_screen_coordinates(
        self, make_find, pattern, screen, monkeypatch, action_cache
    ):
        find = make_find(screen)
        screen.draw(100, 100, self.noisy)

        result = self._heal(monkeypatch, find, pattern, VisionHealer())

        assert _boxes(result) == [(600, 550, W, H)]
        target = result.matches.to_list()[0].target
        assert (target.x, target.y) == (615, 560)
        entry = action_cache.try_get(
            action_cache.build_key(pattern=pattern, state_id=None, action_type=None)
        ).entry
        assert (entry.coordinates.region_x, entry.coordinates.region_y) == (600, 550)

    LEFT = Region(-800, 100, 800, 700)

    @pytest.mark.parametrize(
        ("monitors", "monitor", "region", "box", "expected"),
        [
            (None, None, REGION, (600, 550), (600, 550)),
            (None, None, REGION, (100, 50), None),
            # An accessibility box is absolute, the frame starts at (-800, 0)
            (TestMonitors.MONITORS, None, LEFT, (-200, 550), (600, 550)),
            (TestMonitors.MONITORS, None, LEFT, (600, 550), None),
            (TestMonitors.MONITORS, None, REGION, (600, 550), (1400, 550)),
            (TestMonitors.MONITORS, None, None, (600, 550), (1400, 550)),
            # On the left monitor while only the primary was captured
            (TestMonitors.MONITORS, 0, None, (-200, 550), None),
            # Relative to the left monitor, which starts at (-800, 100)
            (TestMonitors.MONITORS, 1, REGION, (-200, 650), (600, 550)),
        ],
    )
    def test_accessibility_healing_uses_absolute_coordinates(
        self, make_find, pattern, monkeypatch, monitors, monitor, region, box, expected
    ):
        class Healer:
            def heal(self, *args):
                location = ElementLocation(*box, 1.0, region=(*box, W, H))
                return HealingResult(
                    success=True,
                    strategy=HealingStrategy.UIA_SELECTOR,
                    location=location,
                )

        screen = FakeScreen([], monitors) if monitors else FakeScreen([])
        monkeypatch.setattr("qontinui.healing.get_vision_healer", Healer)

        result = find_one(
            make_find(screen),
            pattern,
            FindOptions(
                search_regions=[region] if region else [],
                monitor_index=monitor,
                enable_healing=True,
            ),
        )

        assert _boxes(result) == ([(*expected, W, H)] if expected else [])


class TestCache:
    def _options(self, region):
        return FindOptions(
            search_regions=[region] if region else [],
            use_cache=True,
            store_in_cache=True,
        )

    def test_location_found_in_region_is_a_hit_next_time(
        self, make_find, pattern, action_cache
    ):
        find = make_find(FakeScreen([(600, 550)]))

        first = find_one(find, pattern, self._options(REGION))
        find.template_matcher = None  # a second search would fail
        second = find_one(find, pattern, self._options(REGION))
        whole_screen = find_one(find, pattern, self._options(None))

        assert _boxes(first) == _boxes(second) == [(600, 550, W, H)]
        assert _boxes(whole_screen) == [(600, 550, W, H)]
        target = second.matches.to_list()[0].target
        assert (target.x, target.y) == (615, 560)

    def test_cached_location_outside_the_region_is_a_miss(
        self, make_find, pattern, action_cache
    ):
        find = make_find(FakeScreen([(100, 100)]))
        assert find_one(find, pattern, self._options(None)).found

        find.screenshot_provider.screen.draw(600, 550, ICON)
        result = find_one(find, pattern, self._options(REGION))

        assert _boxes(result) == [(600, 550, W, H)]


class TestEvent:
    def test_event_location_fits_its_screenshot(self, make_find, pattern, monkeypatch):
        find = make_find(FakeScreen([(600, 550)]))
        drawn = {}
        monkeypatch.setattr(
            find.visual_debug, "generate_debug_image", lambda **k: drawn.update(k)
        )

        with EventCollector() as collector:
            find_one(
                find, pattern, FindOptions(search_regions=[REGION], collect_debug=True)
            )
        event = collector.get_events(EventType.MATCH_ATTEMPTED)[0].data

        assert event["location"] == {"x": 600, "y": 550, "width": W, "height": H}
        assert event["screenshot_size"] == (1000, 900)
        assert event["debug"]["top_matches"][0]["location"] == {"x": 600, "y": 550}
        assert drawn["screenshot"].shape[:2] == (900, 1000)
        assert drawn["debug_data"]["top_matches"][0]["location"] == {"x": 600, "y": 550}
        assert np.array_equal(
            _decode(event["matched_region_image"]), _decode(event["template_image"])
        )


class TestFindExecutor:
    def _executor(self, screen, **kwargs):
        kwargs.setdefault("matcher", TemplateMatcher())
        return FindExecutor(PureActionsScreenshotProvider(screen), **kwargs)

    def test_searches_only_a_fixed_region(self, pattern):
        executor = self._executor(FakeScreen([(600, 550), (100, 100)]))
        regions = SearchRegions([Region(50, 50, 200, 200)])
        regions.set_fixed_region(Region(550, 500, 200, 200))

        matches = executor.execute(
            pattern, search_region=regions, similarity=0.9, find_all=True
        )

        assert [(m.region.x, m.region.y) for m in matches] == [(600, 550)]

    @pytest.mark.parametrize("static", [[], [Region(50, 50, 200, 200)]])
    def test_regions_with_an_unplaced_link_are_not_searched(self, pattern, static):
        executor = self._executor(FakeScreen([(600, 550), (100, 100)]))
        regions = SearchRegions(static)
        regions.linked_images = ["panel"]

        with pytest.raises(VisualSearchError, match="'panel'"):
            executor.execute(pattern, search_region=regions, similarity=0.9)
        with pytest.raises(VisualSearchError, match="'panel'"):
            RegionFilter(regions)

    def test_region_filter_keeps_only_matches_in_a_fixed_region(self, pattern):
        executor = self._executor(FakeScreen([(600, 550), (100, 100)]))
        matches = executor.execute(pattern, similarity=0.9, find_all=True)
        regions = SearchRegions()
        regions.set_fixed_region(Region(550, 500, 200, 200))

        kept = RegionFilter(regions).filter(list(matches))

        assert [(m.region.x, m.region.y) for m in kept] == [(600, 550)]

    def test_finds_image_inside_region_in_screen_coordinates(self, pattern):
        executor = self._executor(FakeScreen([(600, 550), (100, 100)]))

        matches = executor.execute(pattern, REGION, find_all=True)

        assert _executor_boxes(matches) == [(600, 550)]
        assert (matches[0].x, matches[0].y) == (615, 560)

    def test_cascade_sees_only_the_region(self, pattern):
        backend = FixedBackend()
        executor = self._executor(
            FakeScreen([(600, 550), (100, 100)]),
            cascade_detector=CascadeDetector(backends=[backend]),
        )

        matches = executor.execute(pattern, REGION)

        assert backend.seen.shape[:2] == (200, 200)
        assert _executor_boxes(matches) == [(600, 550)]
        assert (matches[0].x, matches[0].y) == (615, 560)

    def test_cascade_box_over_the_edge_is_dropped(self, pattern):
        executor = self._executor(
            FakeScreen([]),
            cascade_detector=CascadeDetector(backends=[FixedBackend((190, 50, W, H))]),
        )

        assert executor.execute(pattern, REGION) == []

    @pytest.mark.parametrize("on_the_pattern", [True, False])
    @pytest.mark.parametrize(
        "similarity, minimum, found",
        [(0.9, 0.5, True), (0.5, 0.9, False), (0.5, None, True), (0.9, None, False)],
    )
    def test_the_minimum_confidence_replaces_the_similarity(
        self, pattern, on_the_pattern, similarity, minimum, found
    ):
        backend = FixedBackend(box=(10, 10, W, H), confidence=0.7)
        executor = self._executor(
            FakeScreen([]), cascade_detector=CascadeDetector(backends=[backend])
        )
        settings = MatchSettings(min_confidence=minimum)
        if on_the_pattern:
            pattern.match_settings = settings
            settings = None

        matches = executor.execute(
            pattern, REGION, similarity=similarity, match_settings=settings
        )

        assert bool(matches) is found
        assert backend.sizes

    def test_every_region_is_searched_and_nothing_between_them(self, pattern):
        # The middle one is in the bounding box of the regions but in neither
        executor = self._executor(FakeScreen([(110, 110), (400, 400), (600, 550)]))
        regions = SearchRegions([Region(100, 100, 100, 100), REGION])

        matches = executor.execute(pattern, regions, find_all=True)

        assert _executor_boxes(matches) == [(110, 110), (600, 550)]
        assert len(executor.execute(pattern, regions)) == 1

    def test_region_too_small_for_the_pattern_does_not_stop_the_others(self, pattern):
        executor = self._executor(FakeScreen([(600, 550)]))
        # The second one is cut to 10 pixels by the edge of the screen
        regions = SearchRegions([Region(0, 0, 25, 10), Region(990, 0, 50, 50), REGION])

        assert _executor_boxes(executor.execute(pattern, regions)) == [(600, 550)]

    def test_match_in_two_overlapping_regions_is_returned_once(self, pattern):
        executor = self._executor(FakeScreen([(600, 550)]))
        regions = SearchRegions([REGION, Region(550, 500, 200, 200)])

        matches = executor.execute(pattern, regions, find_all=True)

        assert _executor_boxes(matches) == [(600, 550)]

    def test_element_cut_off_by_one_of_two_regions_is_returned_once(self):
        # Smooth, so that it still matches well one pixel to the side
        ramp = np.linspace(0, 255, 60) * np.linspace(0.2, 1, 40)[:, None]
        icon = np.repeat(ramp.astype(np.uint8)[:, :, None], 3, axis=2)
        screen = FakeScreen([])
        screen.draw(600, 550, icon)
        pattern = Pattern.from_image(icon.copy(), name="smooth")
        executor = self._executor(screen)
        cut_off = Region(601, 500, 200, 300)
        assert _executor_boxes(executor.execute(pattern, cut_off)) == [(601, 550)]

        matches = executor.execute(
            pattern, SearchRegions([Region(500, 500, 300, 300), cut_off]), find_all=True
        )

        assert _executor_boxes(matches) == [(600, 550)]

    def test_region_off_the_screen_finds_nothing(self, pattern):
        executor = self._executor(FakeScreen([(600, 550)]))

        assert executor.execute(pattern, Region(5000, 5000, 100, 100)) == []

    def test_cached_provider_and_frame_left_of_the_primary(self, pattern):
        screen = FakeScreen([(-200, 550)], TestMonitors.MONITORS)
        executor = FindExecutor(
            CachedScreenshotProvider(PureActionsScreenshotProvider(screen)),
            TemplateMatcher(),
        )

        matches = executor.execute(pattern, Region(-800, 100, 800, 700))

        assert _executor_boxes(matches) == [(600, 550)]

    def test_cached_matcher_ignores_a_location_outside_the_region(
        self, pattern, tmp_path
    ):
        screen = FakeScreen([(100, 100)])
        matcher = CachedTemplateMatcher(cache=ActionCache(cache_dir=tmp_path / "c"))
        executor = self._executor(screen, matcher=matcher)
        assert _executor_boxes(executor.execute(pattern)) == [(100, 100)]

        screen.draw(600, 550, ICON)

        assert _executor_boxes(executor.execute(pattern, REGION)) == [(600, 550)]
        assert _executor_boxes(executor.execute(pattern, REGION)) == [(600, 550)]
        assert matcher.get_stats()["cache_hits"] == 1
