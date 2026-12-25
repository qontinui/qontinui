"""A search region is applied to the captured frame exactly once.

The screen is a drawn frame behind a fake HAL whose capture_region really
crops, so a region that is applied twice searches the wrong pixels. No test
here touches the real screen.
"""

import base64

import cv2
import numpy as np
import pytest
from PIL import Image

from qontinui.actions.find.find_options import FindOptions
from qontinui.actions.find.find_options_builder import (
    CascadeContext,
    build_find_options,
)
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.cache import ActionCache, get_action_cache, set_action_cache
from qontinui.config.models.search import SearchOptions
from qontinui.find.backends.base import DetectionBackend, DetectionResult
from qontinui.find.backends.cascade import CascadeDetector
from qontinui.find.find_executor import FindExecutor
from qontinui.find.matchers import CachedTemplateMatcher, TemplateMatcher
from qontinui.find.screenshot import (
    CachedScreenshotProvider,
    PureActionsScreenshotProvider,
)
from qontinui.hal.config import HALConfig
from qontinui.hal.factory import HALFactory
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
from qontinui.model.state.state_image import StateImage
from qontinui.reporting.events import EventCollector, EventType

W, H = 30, 20
REGION = Region(500, 500, 200, 200)


def _noise(width, height, seed, low=0, high=256):
    """Gray noise, so that RGB and BGR are the same picture."""
    gray = np.random.default_rng(seed).integers(low, high, (height, width, 1), np.uint8)
    return np.repeat(gray, 3, axis=2)


ICON = _noise(W, H, seed=1)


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

    def __init__(self, box=None):
        self.box = box
        self.seen = None

    def find(self, needle, haystack, config):
        self.seen = np.array(haystack)
        if self.box:
            x, y, w, h = self.box
        else:
            result = cv2.matchTemplate(self.seen, ICON, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(result)
            w, h = W, H
            if score < 0.8:
                return []
        return [DetectionResult(x, y, w, h, confidence=0.95, backend_name=self.name)]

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


def _executor_boxes(matches):
    return sorted((m.region.x, m.region.y) for m in matches)


def _decode(encoded):
    data = np.frombuffer(base64.b64decode(encoded), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class TestRealFind:
    def test_finds_image_inside_region_in_screen_coordinates(self, make_find, pattern):
        find = make_find(FakeScreen([(600, 550)]))

        result = find._execute_single(pattern, FindOptions(search_region=REGION))

        assert _boxes(result) == [(600, 550, W, H)]
        target = result.matches.to_list()[0].target
        assert (target.x, target.y) == (615, 560)

    def test_same_location_with_and_without_region(self, make_find, pattern):
        find = make_find(FakeScreen([(600, 550)]))

        with_region = find._execute_single(pattern, FindOptions(search_region=REGION))
        without = find._execute_single(pattern, FindOptions())

        assert _boxes(with_region) == _boxes(without) == [(600, 550, W, H)]

    def test_find_all_returns_only_matches_inside(self, make_find, pattern):
        # The third one is half inside
        icons = [(510, 510), (660, 670), (690, 600), (100, 100)]
        find = make_find(FakeScreen(icons))

        result = find._execute_single(
            pattern, FindOptions(search_region=REGION, find_all=True)
        )

        assert _boxes(result) == [(510, 510, W, H), (660, 670, W, H)]

    @pytest.mark.parametrize("region", [(-50, -40, 100, 100), (950, 850, 100, 100)])
    def test_region_over_the_edge_stays_inside_it(self, make_find, pattern, region):
        # (60, 20) is where a region at x=-50 would reach if only x was clamped
        find = make_find(FakeScreen([(60, 20)]))
        options = FindOptions(search_region=Region(*region))

        assert _boxes(find._execute_single(pattern, options)) == []

        find.screenshot_provider.screen.draw(5, 10, ICON)
        find.screenshot_provider.screen.draw(960, 870, ICON)
        found = _boxes(find._execute_single(pattern, options))
        assert found == [(5, 10, W, H) if region[0] < 0 else (960, 870, W, H)]

    def test_region_off_the_screen_says_so(self, make_find, pattern):
        find = make_find(FakeScreen([(600, 550)]))

        result = find._execute_single(
            pattern, FindOptions(search_region=Region(5000, 5000, 100, 100))
        )

        assert not result.found
        assert "does not overlap" in result.debug_data["error"]

    @pytest.mark.parametrize(
        "variant", [{"grayscale": True}, {"color_tolerance": 25}, {"grayscale": False}]
    )
    def test_preprocessing_variants(self, make_find, pattern, variant):
        find = make_find(FakeScreen([(600, 550)]))

        result = find._execute_single(
            pattern, FindOptions(search_region=REGION, **variant)
        )

        assert _boxes(result) == [(600, 550, W, H)]


class TestMonitors:
    MONITORS = ((0, 0, 1000, 900), (-800, 100, 800, 700))

    def test_region_and_match_are_relative_to_the_monitor(self, make_find, pattern):
        # Monitor-relative (600, 450) on the left monitor
        find = make_find(FakeScreen([(-200, 550)], self.MONITORS))

        options = FindOptions(search_region=Region(500, 400, 200, 200), monitor_index=1)

        assert _boxes(find._execute_single(pattern, options)) == [(600, 450, W, H)]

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

        assert _boxes(find._execute_single(pattern, options)) == [(600, 450, W, H)]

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

        assert _boxes(find._execute_single(pattern, options)) == [(600, 450, W, H)]

    def test_absolute_region_when_frame_starts_left_of_the_primary(
        self, make_find, pattern
    ):
        # Without a monitor index a region is absolute, and a match is relative
        # to the top-left of all monitors, here (-800, 0).
        find = make_find(FakeScreen([(-200, 550), (600, 550)], self.MONITORS))

        left = FindOptions(search_region=Region(-800, 100, 800, 700))
        primary = FindOptions(search_region=REGION)

        assert _boxes(find._execute_single(pattern, left)) == [(600, 550, W, H)]
        assert _boxes(find._execute_single(pattern, primary)) == [(1400, 550, W, H)]

    def test_absolute_region_when_only_the_primary_is_captured(
        self, make_find, pattern
    ):
        screen = FakeScreen([(600, 550)], self.MONITORS)
        screen.config.enable_multi_monitor = False
        find = make_find(screen)

        result = find._execute_single(pattern, FindOptions(search_region=REGION))

        assert _boxes(result) == [(600, 550, W, H)]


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
        result = find._execute_single(
            pattern, FindOptions(search_region=REGION, similarity=0.94)
        )

        assert backend.seen.shape[:2] == (200, 200)
        assert _boxes(result) == [(600, 550, W, H)]
        target = result.matches.to_list()[0].target
        assert (target.x, target.y) == (615, 560)

    def test_cascade_box_over_the_edge_is_dropped(self, make_find, pattern, screen):
        find = make_find(
            screen, CascadeDetector(backends=[FixedBackend((190, 50, W, H))])
        )

        options = FindOptions(search_region=REGION, similarity=0.94)

        assert _boxes(find._execute_single(pattern, options)) == []

    def _heal(self, monkeypatch, find, pattern, healer):
        monkeypatch.setattr("qontinui.healing.get_vision_healer", lambda: healer)
        return find._execute_single(
            pattern,
            FindOptions(
                search_region=REGION,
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

        result = make_find(screen)._execute_single(
            pattern,
            FindOptions(
                search_region=region, monitor_index=monitor, enable_healing=True
            ),
        )

        assert _boxes(result) == ([(*expected, W, H)] if expected else [])


class TestCache:
    def _options(self, region):
        return FindOptions(search_region=region, use_cache=True, store_in_cache=True)

    def test_location_found_in_region_is_a_hit_next_time(
        self, make_find, pattern, action_cache
    ):
        find = make_find(FakeScreen([(600, 550)]))

        first = find._execute_single(pattern, self._options(REGION))
        find.template_matcher = None  # a second search would fail
        second = find._execute_single(pattern, self._options(REGION))
        whole_screen = find._execute_single(pattern, self._options(None))

        assert _boxes(first) == _boxes(second) == [(600, 550, W, H)]
        assert _boxes(whole_screen) == [(600, 550, W, H)]
        target = second.matches.to_list()[0].target
        assert (target.x, target.y) == (615, 560)

    def test_cached_location_outside_the_region_is_a_miss(
        self, make_find, pattern, action_cache
    ):
        find = make_find(FakeScreen([(100, 100)]))
        assert find._execute_single(pattern, self._options(None)).found

        find.screenshot_provider.screen.draw(600, 550, ICON)
        result = find._execute_single(pattern, self._options(REGION))

        assert _boxes(result) == [(600, 550, W, H)]


class TestEvent:
    def test_event_location_fits_its_screenshot(self, make_find, pattern, monkeypatch):
        find = make_find(FakeScreen([(600, 550)]))
        drawn = {}
        monkeypatch.setattr(
            find.visual_debug, "generate_debug_image", lambda **k: drawn.update(k)
        )

        with EventCollector() as collector:
            find._execute_single(
                pattern, FindOptions(search_region=REGION, collect_debug=True)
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
