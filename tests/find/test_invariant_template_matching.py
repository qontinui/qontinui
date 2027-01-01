"""Tests for scale/rotation-invariant template matching.

Covers:
- ColorDifferenceFilter (unit)
- OpenCVMatcher.find_template_invariant (unit)
- OpenCVMatcher.find_all_template_invariant (unit)
- OpenCVMatcher.dpi_aware_scales (unit)
- InvariantMatchBackend properties, colour and cascade integration
- Work and limit of the searches that can answer with many matches
"""

import asyncio
import contextlib
import sys
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from PIL import Image as PILImage

# ---------------------------------------------------------------------------
# Auto-mock missing external deps (same pattern as other find tests)
# ---------------------------------------------------------------------------


class _MockFinder:
    _MOCK_PREFIXES = (
        "qontinui_schemas",
        "cv2",
        "screeninfo",
        "mss",
        "pynput",
        "Xlib",
    )

    def find_module(self, fullname, path=None):
        for prefix in self._MOCK_PREFIXES:
            if fullname == prefix or fullname.startswith(prefix + "."):
                if fullname not in sys.modules:
                    return self
        return None

    def load_module(self, fullname):
        if fullname in sys.modules:
            return sys.modules[fullname]
        mod = MagicMock()
        mod.__path__ = []
        mod.__name__ = fullname
        sys.modules[fullname] = mod
        return mod


sys.meta_path.insert(0, _MockFinder())

from qontinui.actions.find.find_options import FindOptions
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.find.backends.base import DetectionBackend, DetectionResult
from qontinui.find.backends.cascade import CascadeDetector, MatchSettings
from qontinui.find.backends.edge_template_backend import EdgeTemplateMatchBackend
from qontinui.find.backends.invariant_match_backend import InvariantMatchBackend
from qontinui.find.backends.qatm_backend import QATMBackend
from qontinui.find.backends.qatm_config import QATMSettings
from qontinui.find.backends.qatm_matcher import QATMMatcher
from qontinui.find.backends.scale_adaptive_backend import ENV_FLAG, ScaleAdaptiveBackend
from qontinui.find.match_list import MatchList
from qontinui.hal.factory import HALFactory
from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher
from qontinui.model.element import Pattern

from .._work_counter import count_calls
from .test_search_region_applied_once import FakeScreen
from .test_template_matcher_find_all import CALLS_PER_MATCH, _half_and_half, _stripes

# ===========================================================================
# Fixtures
# ===========================================================================

_rng = np.random.RandomState(42)


def _make_textured_patch(
    w: int, h: int, base_color: tuple[int, int, int]
) -> np.ndarray:
    """Textured BGR patch — TM_CCOEFF_NORMED needs variance to work."""
    patch = np.empty((h, w, 3), dtype=np.uint8)
    for c in range(3):
        patch[:, :, c] = np.clip(
            base_color[c] + _rng.randint(-20, 20, (h, w)),
            0,
            255,
        ).astype(np.uint8)
    return patch


def _make_checkerboard(w: int, h: int, cell: int = 5) -> np.ndarray:
    """Create a distinctive checkerboard (RGB, not BGR)."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            if (i // cell + j // cell) % 2 == 0:
                img[i, j] = [255, 50, 50]
            else:
                img[i, j] = [50, 50, 255]
    return img


def _place(image: np.ndarray, x: int, y: int, patch: np.ndarray) -> None:
    h, w = patch.shape[:2]
    image[y : y + h, x : x + w] = patch


# ===========================================================================
# ColorDifferenceFilter
# ===========================================================================


class TestColorDifferenceFilter:
    def test_passes_matching_color(self):
        from qontinui.find.utils.color_filter import ColorDifferenceFilter

        cf = ColorDifferenceFilter(reference_color=(100, 100, 100), tolerance=10.0)
        # BGR region with mean close to (100, 100, 100) RGB
        region = np.full((10, 10, 3), [100, 100, 100], dtype=np.uint8)
        assert cf.passes(region)

    def test_rejects_distant_color(self):
        from qontinui.find.utils.color_filter import ColorDifferenceFilter

        cf = ColorDifferenceFilter(reference_color=(255, 0, 0), tolerance=30.0)
        # Gray region — far from red
        region = np.full((10, 10, 3), [128, 128, 128], dtype=np.uint8)
        assert not cf.passes(region)

    def test_empty_region_passes_with_zero_reference(self):
        from qontinui.find.utils.color_filter import ColorDifferenceFilter

        cf = ColorDifferenceFilter(reference_color=(0, 0, 0), tolerance=1.0)
        region = np.empty((0, 0, 3), dtype=np.uint8)
        # Empty region mean is (0,0,0) which matches reference
        assert cf.passes(region)

    def test_filter_results_keeps_matching(self):
        from qontinui.find.utils.color_filter import ColorDifferenceFilter

        cf = ColorDifferenceFilter(reference_color=(255, 0, 0), tolerance=30.0)

        # BGR haystack: red region at (0,0,10,10) and gray at (20,0,10,10)
        haystack = np.full((20, 40, 3), [128, 128, 128], dtype=np.uint8)
        haystack[0:10, 0:10] = [0, 0, 255]  # BGR red

        # Two fake results
        class FakeResult:
            def __init__(self, x, y, w, h):
                self.x, self.y, self.width, self.height = x, y, w, h

        r1 = FakeResult(0, 0, 10, 10)  # red region — should pass
        r2 = FakeResult(20, 0, 10, 10)  # gray region — should be filtered

        kept = cf.filter_results([r1, r2], haystack)
        assert len(kept) == 1
        assert kept[0] is r1

    def test_color_distance_calculation(self):
        from qontinui.find.utils.color_filter import ColorDifferenceFilter

        cf = ColorDifferenceFilter(reference_color=(0, 0, 0), tolerance=10.0)
        dist = cf.color_distance((3.0, 4.0, 0.0))
        assert abs(dist - 5.0) < 0.01  # 3-4-5 triangle

    def test_tolerance_boundary(self):
        from qontinui.find.utils.color_filter import ColorDifferenceFilter

        # Exactly at tolerance boundary
        cf = ColorDifferenceFilter(reference_color=(100, 100, 100), tolerance=0.0)
        region = np.full((5, 5, 3), [100, 100, 100], dtype=np.uint8)
        assert cf.passes(region)  # distance == 0 <= tolerance 0

        region_off = np.full((5, 5, 3), [101, 100, 100], dtype=np.uint8)
        assert not cf.passes(region_off)  # distance > 0


# ===========================================================================
# DPI-Aware Scales
# ===========================================================================


class TestDPIAwareScales:
    def test_100_percent_returns_only_native(self):
        from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher

        scales = OpenCVMatcher.dpi_aware_scales(1.0)
        assert scales == [1.0]

    def test_150_percent_returns_three_scales(self):
        from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher

        scales = OpenCVMatcher.dpi_aware_scales(1.5)
        assert 1.0 in scales
        assert 1.5 in scales
        assert 0.667 in scales
        assert len(scales) == 3

    def test_125_percent(self):
        from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher

        scales = OpenCVMatcher.dpi_aware_scales(1.25)
        assert 1.0 in scales
        assert 1.25 in scales
        assert 0.8 in scales

    def test_200_percent(self):
        from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher

        scales = OpenCVMatcher.dpi_aware_scales(2.0)
        assert 1.0 in scales
        assert 2.0 in scales
        assert 0.5 in scales

    def test_scales_are_sorted(self):
        from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher

        scales = OpenCVMatcher.dpi_aware_scales(1.75)
        assert scales == sorted(scales)


# ===========================================================================
# find_template_invariant (single best match)
# ===========================================================================


class TestFindTemplateInvariant:
    def _get_matcher(self):
        from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher

        return OpenCVMatcher()

    def test_finds_exact_match_at_native_scale(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 150, (200, 300, 3), dtype=np.uint8)
        patch = _make_checkerboard(30, 30)
        _place(haystack, 100, 80, patch)

        result = matcher.find_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(patch),
            scales=[1.0],
            confidence=0.8,
        )
        assert result is not None
        assert abs(result.x - 100) < 3
        assert abs(result.y - 80) < 3
        assert result.confidence > 0.9

    def test_finds_scaled_match(self):
        from PIL import Image

        matcher = self._get_matcher()

        # Haystack has a 60x60 checkerboard (2x scale)
        haystack = np.random.randint(50, 150, (300, 400, 3), dtype=np.uint8)
        big_patch = _make_checkerboard(60, 60, cell=10)
        _place(haystack, 100, 80, big_patch)

        # Needle is 30x30 (1x)
        needle = _make_checkerboard(30, 30, cell=5)

        result = matcher.find_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(needle),
            scales=[2.0],
            confidence=0.8,
        )
        assert result is not None
        assert abs(result.x - 100) < 5
        assert abs(result.y - 80) < 5
        assert result.width == 60
        assert result.height == 60

    def test_returns_none_below_threshold(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 150, (200, 300, 3), dtype=np.uint8)
        needle = _make_checkerboard(30, 30)

        result = matcher.find_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(needle),
            scales=[1.0],
            confidence=0.99,
        )
        # Random background, no placed pattern — should not match at 0.99
        assert result is None

    def test_skips_too_small_scaled_needle(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 150, (200, 300, 3), dtype=np.uint8)
        needle = _make_checkerboard(15, 15)

        # Scale 0.5 would make 7x7 — below 10x10 minimum
        result = matcher.find_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(needle),
            scales=[0.5],
            confidence=0.5,
        )
        assert result is None

    def test_skips_needle_larger_than_haystack(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 150, (50, 50, 3), dtype=np.uint8)
        needle = _make_checkerboard(30, 30)

        # Scale 2.0 makes 60x60, larger than 50x50 haystack
        result = matcher.find_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(needle),
            scales=[2.0],
            confidence=0.5,
        )
        assert result is None

    def test_early_exit_at_high_confidence(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 150, (200, 300, 3), dtype=np.uint8)
        patch = _make_checkerboard(30, 30)
        _place(haystack, 50, 50, patch)

        # Should early-exit on first scale (1.0) since perfect match
        result = matcher.find_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(patch),
            scales=[1.0, 1.25, 1.5, 2.0],
            confidence=0.8,
        )
        assert result is not None
        assert result.confidence >= 0.95

    def test_with_rotation(self):
        from PIL import Image

        matcher = self._get_matcher()
        # Place a horizontal bar, search for it with 0 and 90 degree rotation
        haystack = np.full((200, 200, 3), 128, dtype=np.uint8)
        # Two tones: a single-colour bar cannot be located
        bar = np.full((10, 50, 3), 255, dtype=np.uint8)
        bar[:, :25] = 0
        _place(haystack, 75, 95, bar)

        result = matcher.find_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(bar),
            scales=[1.0],
            rotations=[0.0],
            confidence=0.8,
        )
        assert result is not None
        assert (result.x, result.y) == (75, 95)

    def test_default_scales_used_when_none(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 150, (200, 300, 3), dtype=np.uint8)
        needle = _make_checkerboard(30, 30)

        # Should not crash with default scales
        result = matcher.find_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(needle),
            confidence=0.99,
        )
        # No placed pattern — may or may not match, just shouldn't crash
        assert result is None or result.confidence >= 0.99


# ===========================================================================
# find_all_template_invariant (multiple matches)
# ===========================================================================


class TestFindAllTemplateInvariant:
    def _get_matcher(self):
        from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher

        return OpenCVMatcher()

    def test_finds_multiple_matches(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 100, (400, 600, 3), dtype=np.uint8)
        patch = _make_checkerboard(30, 30)
        _place(haystack, 50, 50, patch)
        _place(haystack, 300, 200, patch)

        matches = matcher.find_all_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(patch),
            scales=[1.0],
            confidence=0.8,
        )
        assert len(matches) >= 2

    def test_limit_restricts_count(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 100, (400, 600, 3), dtype=np.uint8)
        patch = _make_checkerboard(30, 30)
        _place(haystack, 50, 50, patch)
        _place(haystack, 300, 200, patch)
        _place(haystack, 150, 300, patch)

        matches = matcher.find_all_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(patch),
            scales=[1.0],
            confidence=0.8,
            limit=2,
        )
        assert len(matches) <= 2

    def test_returns_empty_when_no_match(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 150, (200, 300, 3), dtype=np.uint8)
        needle = _make_checkerboard(30, 30)

        matches = matcher.find_all_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(needle),
            scales=[1.0],
            confidence=0.99,
        )
        assert matches == []

    def test_finds_at_different_scales(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 100, (400, 600, 3), dtype=np.uint8)
        # Place at 1x scale
        patch_1x = _make_checkerboard(30, 30, cell=5)
        _place(haystack, 50, 50, patch_1x)
        # Place at 2x scale
        patch_2x = _make_checkerboard(60, 60, cell=10)
        _place(haystack, 300, 200, patch_2x)

        needle = _make_checkerboard(30, 30, cell=5)
        matches = matcher.find_all_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(needle),
            scales=[1.0, 2.0],
            confidence=0.8,
        )
        # Should find both — one at 1x and one at 2x
        assert len(matches) >= 2

    def test_nms_deduplicates_overlapping(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 100, (200, 300, 3), dtype=np.uint8)
        patch = _make_checkerboard(30, 30)
        _place(haystack, 100, 80, patch)

        # Search at multiple similar scales — should deduplicate
        matches = matcher.find_all_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(patch),
            scales=[1.0, 1.05],
            confidence=0.8,
        )
        # NMS should keep only one match for the same location
        assert len(matches) == 1

    def test_sorted_by_confidence_descending(self):
        from PIL import Image

        matcher = self._get_matcher()
        haystack = np.random.randint(50, 100, (400, 600, 3), dtype=np.uint8)
        patch = _make_checkerboard(30, 30)
        _place(haystack, 50, 50, patch)
        _place(haystack, 300, 200, patch)

        matches = matcher.find_all_template_invariant(
            Image.fromarray(haystack),
            Image.fromarray(patch),
            scales=[1.0],
            confidence=0.8,
        )
        for i in range(len(matches) - 1):
            assert matches[i].confidence >= matches[i + 1].confidence

    @pytest.mark.parametrize("shown", [True, False])
    def test_keeps_only_score_maps_with_a_match(self, monkeypatch, shown: bool):
        # One of them takes 32 MB on a 3840x2160 screen
        matcher = self._get_matcher()
        kept = []
        monkeypatch.setattr(matcher, "_best_matches", lambda maps, *_: kept.extend(maps) or [])
        haystack = np.random.default_rng(1).integers(50, 100, (400, 600, 3), np.uint8)
        patch = _make_checkerboard(30, 30)
        if shown:
            _place(haystack, 50, 50, patch)

        matcher.find_all_template_invariant(
            PILImage.fromarray(haystack),
            PILImage.fromarray(patch),
            scales=[1.0, 1.5, 2.0],
            confidence=0.95,
        )

        assert [(m.width, m.height) for m in kept] == ([(30, 30)] if shown else [])


# ===========================================================================
# InvariantMatchBackend judges in colour
# ===========================================================================

GREEN = (70, 150, 40)
RED = (50, 40, 200)
YELLOW = (30, 200, 230)
DARK = (60, 60, 60)
WHITE = (255, 255, 255)


def _button(face: tuple[int, int, int], label: str, border=DARK) -> np.ndarray:
    """A 180x56 BGR button with a border, on a light background."""
    pixels = np.full((56, 180, 3), 240, np.uint8)
    cv2.rectangle(pixels, (4, 4), (175, 51), face, -1)
    cv2.rectangle(pixels, (4, 4), (175, 51), border, 2)
    (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    corner = ((180 - width) // 2, (56 + height) // 2)
    cv2.putText(pixels, label, corner, cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    return pixels


def _grainy() -> np.ndarray:
    """A 180x56 image of two light rectangles, faint compared with its grain."""
    gray = np.full((56, 180, 1), 190)
    gray[14:42, 20:100] = gray[8:48, 130:160] = 215
    gray += np.random.default_rng(1).integers(-30, 31, gray.shape)
    return np.repeat(gray.astype(np.uint8), 3, axis=2)


def _light_screen(**placed: tuple[int, int, np.ndarray]) -> np.ndarray:
    screen = np.full((400, 700, 3), 240, np.uint8)
    for x, y, pixels in placed.values():
        screen[y : y + pixels.shape[0], x : x + pixels.shape[1]] = pixels
    return screen


def _pattern(pixels: np.ndarray) -> Pattern:
    mask = np.ones(pixels.shape[:2], dtype=np.float32)
    return Pattern(id="searched", name="searched", pixel_data=pixels, mask=mask)


def _best_score(screen: np.ndarray, image: np.ndarray) -> float:
    return float(cv2.matchTemplate(screen, image, cv2.TM_CCOEFF_NORMED).max())


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class TestInvariantMatchBackendColour:
    def test_a_button_of_another_colour_is_not_returned(self):
        save, other = _button(GREEN, "Save"), _button(RED, "Print")
        # Save is on the screen too, but looks different while it is disabled
        disabled = _button((235, 235, 235), "Save", border=(225, 225, 225))
        screen = _light_screen(save=(50, 50, disabled), other=(400, 250, other))
        only_other = _light_screen(other=(400, 250, other))
        assert _best_score(_gray(only_other), _gray(save)) >= 0.7
        assert _best_score(screen, save) < 0.7

        for find_all in (False, True):
            results = InvariantMatchBackend().find(
                _pattern(save),
                screen,
                {"min_confidence": 0.7, "find_all": find_all, "invariant_scales": [1.0]},
            )

            assert results == []

    @pytest.mark.parametrize("find_all", [False, True])
    @pytest.mark.parametrize("scale", [1.25, 1.5])
    def test_the_same_button_at_another_size_is_found(self, scale, find_all):
        save = _button(GREEN, "Save")
        larger = cv2.resize(save, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        screen = _light_screen(save=(300, 200, larger), other=(20, 20, _button(RED, "Print")))

        results = InvariantMatchBackend().find(
            _pattern(save),
            screen,
            {
                "min_confidence": 0.8,
                "find_all": find_all,
                "invariant_scales": [1.0, 1.25, 1.5],
            },
        )

        assert [(r.width, r.height) for r in results] == [(int(180 * scale), int(56 * scale))]
        assert abs(results[0].x - 300) <= 1 and abs(results[0].y - 200) <= 1

    def test_a_grey_image_on_a_grey_screen_is_found(self):
        save = _button(GREEN, "Save")
        screen = _light_screen(save=(300, 200, save))

        results = InvariantMatchBackend().find(
            _pattern(_gray(save)), _gray(screen), {"min_confidence": 0.9}
        )

        assert [(r.x, r.y) for r in results] == [(300, 200)]

    @pytest.mark.parametrize("with_alpha", ["image", "screen", "both"])
    def test_an_alpha_channel_does_not_swap_the_colours(self, with_alpha):
        image = np.random.default_rng(3).integers(0, 256, (30, 40, 3), np.uint8)
        screen = _light_screen(image=(300, 200, image))
        if with_alpha != "screen":
            image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        if with_alpha != "image":
            screen = cv2.cvtColor(screen, cv2.COLOR_BGR2BGRA)

        results = InvariantMatchBackend().find(
            _pattern(image), screen, {"min_confidence": 0.95, "invariant_scales": [1.0]}
        )

        assert [(r.x, r.y) for r in results] == [(300, 200)]


# ===========================================================================
# Searches that can answer with many matches
# ===========================================================================


def _invariant(image, screen):
    config = {"min_confidence": 0.7, "find_all": True, "invariant_scales": [1.0, 1.25]}
    return InvariantMatchBackend().find(_pattern(image), screen, config)


def _edge(image, screen):
    return EdgeTemplateMatchBackend().find(_pattern(image), screen, {"min_confidence": 0.7})


def _qatm(image, screen):
    """QATM with scores of the pixels, in cells of 4x4, instead of a model's."""
    scores = cv2.matchTemplate(screen, image, cv2.TM_CCOEFF_NORMED)[::4, ::4]
    matcher = QATMMatcher(QATMSettings())
    matcher._ensure_model = lambda: None
    matcher._extract_features = lambda _: None
    cells = (screen.shape[0] // 4 - scores.shape[0] + 1, screen.shape[1] // 4 - scores.shape[1] + 1)
    matcher._compute_qatm_score = lambda *_: (scores, *cells)
    backend = QATMBackend()
    backend._matcher = matcher
    return backend.find(_pattern(image), screen, {"min_confidence": 0.7, "find_all": True})


class _PixelFeatures:
    """Stands in for the model: the features of an image are its own pixels."""

    lock = contextlib.nullcontext()

    def extract(self, image):
        import torch

        return torch.from_numpy(image[::4, ::4].copy()).permute(2, 0, 1)[None].float() - 127.5

    def touch(self):
        pass

    def should_unload(self):
        return False


def _scale_adaptive(image, screen):
    pytest.importorskip("torch")
    backend = ScaleAdaptiveBackend(scales=(1.0, 1.25))
    backend._extractor = _PixelFeatures()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(ENV_FLAG, "1")
        config = {"min_confidence": 0.9, "find_all": True}
        return backend.find(_pattern(image), screen, config)


def _hal(image, screen):
    return OpenCVMatcher().find_all_patterns(
        PILImage.fromarray(screen), PILImage.fromarray(image), confidence=0.7
    )


SEARCHES = [_invariant, _edge, _qatm, _scale_adaptive, _hal]


def _cut_short(results) -> bool:
    if isinstance(results, MatchList):
        return results.limit_reached
    flags = {r.metadata.get("limit_reached", False) for r in results}
    assert len(flags) == 1
    return flags.pop()


def _grid(rows: int) -> tuple[np.ndarray, np.ndarray]:
    """A 16x16 icon, and a screen with rows of 50 copies of it."""
    icon = np.full((16, 16, 3), 255, np.uint8)
    icon[4:12, 4:12] = 0
    screen = np.full((24 * 24, 50 * 24, 3), 255, np.uint8)
    for y in range(rows):
        for x in range(50):
            screen[y * 24 + 4 : y * 24 + 20, x * 24 + 4 : x * 24 + 20] = icon
    return icon, screen


class TestManyMatches:
    @pytest.mark.parametrize("search", SEARCHES)
    def test_a_striped_screen_takes_bounded_work(self, search):
        image, screen = _half_and_half().pixel_data, _stripes(15)
        search(image, screen[:200, :300])  # Imports and caches, which are not counted

        with count_calls() as calls:
            results = search(image, screen)

        assert len(results) >= 15
        assert calls.number < CALLS_PER_MATCH * len(results)

    @pytest.mark.parametrize("search", SEARCHES)
    @pytest.mark.parametrize(("rows", "cut_short"), [(20, False), (24, True)])
    def test_says_when_there_are_more_than_the_limit(self, search, rows, cut_short):
        results = search(*_grid(rows))

        assert len(results) == 1000
        assert _cut_short(results) == cut_short

    def test_hal_limit_returns_the_best_matches(self):
        image = _button(GREEN, "Save")
        darker = (image * 0.8).astype(np.uint8)
        screen = _light_screen(a=(20, 20, darker), b=(300, 200, image))
        haystack, needle = PILImage.fromarray(screen), PILImage.fromarray(image)
        matcher = OpenCVMatcher()

        for best, both in [
            (
                matcher.find_all_patterns(haystack, needle, confidence=0.7, limit=1),
                matcher.find_all_patterns(haystack, needle, confidence=0.7, limit=2),
            ),
            (
                matcher.find_all_template_invariant(haystack, needle, confidence=0.7, limit=1),
                matcher.find_all_template_invariant(haystack, needle, confidence=0.7, limit=2),
            ),
        ]:
            assert [(m.x, m.y) for m in best] == [(300, 200)]
            assert best.limit_reached
            assert len(both) == 2 and not both.limit_reached

    def test_hal_returns_at_most_a_thousand_whatever_the_limit(self):
        icon, screen = _grid(24)
        haystack, needle = PILImage.fromarray(screen), PILImage.fromarray(icon)

        for search in (OpenCVMatcher().find_all_patterns, OpenCVMatcher().find_all_template_invariant):
            matches = search(haystack, needle, confidence=0.7, limit=5000)
            assert len(matches) == 1000 and matches.limit_reached

    def test_hal_says_that_nothing_is_missing_for_an_image_it_cannot_search(self):
        flat = PILImage.new("RGB", (20, 20), "white")
        matches = OpenCVMatcher().find_all_patterns(PILImage.new("RGB", (90, 90)), flat)

        assert matches == [] and not matches.limit_reached

    @pytest.mark.parametrize(("across", "count"), [(20, 1), (21, 2)])
    def test_hal_keeps_one_of_two_matches_that_overlap_by_half(self, monkeypatch, across, count):
        # Two boxes of 60x20 that are 20 apart share half of the area they cover
        scores = np.zeros((81, 241), np.float32)
        scores[30, 50], scores[30, 50 + across] = 0.95, 0.9
        monkeypatch.setattr(cv2, "matchTemplate", lambda *_: scores)
        # Without edges, so that there is no content to compare
        fade = np.repeat(np.linspace(50, 200, 300).astype(np.uint8)[None, :, None], 3, 2)
        shown = np.repeat(fade, 100, 0)
        haystack, needle = PILImage.fromarray(shown), PILImage.fromarray(shown[:20, :60])

        assert len(OpenCVMatcher().find_all_patterns(haystack, needle, confidence=0.8)) == count

    @pytest.mark.parametrize(("cells_apart", "count"), [(1, 1), (2, 2)])
    def test_qatm_positions_and_overlaps(self, cells_apart, count):
        # A cell is 10 pixels wide and 4 high. Two boxes of 60x20 that are 20
        # pixels apart share half of the area they cover, which is still allowed.
        scores = np.zeros((21, 25), np.float32)
        scores[7, 5], scores[7, 5 + cells_apart] = 0.95, 0.9
        matcher = QATMMatcher(QATMSettings())
        matcher._ensure_model = lambda: None
        matcher._extract_features = lambda _: None
        matcher._compute_qatm_score = lambda *_: (scores, 5, 6)
        screen, image = np.zeros((100, 300, 3), np.uint8), np.zeros((20, 60, 3), np.uint8)

        matches = matcher.find(image, screen, min_confidence=0.8, find_all=True)

        expected = [(50, 28), (50 + 10 * cells_apart, 28)]
        assert [(m.x, m.y) for m in matches] == expected[:count]

    @pytest.mark.parametrize("cut_short", [False, True])
    def test_says_when_the_colour_filter_may_have_missed_some(self, caplog, cut_short):
        icon, screen = _grid(24 if cut_short else 2)
        config = {"min_confidence": 0.7, "find_all": True, "invariant_scales": [1.0]}
        config |= {"color_reference": RED, "color_tolerance": 5.0}

        assert InvariantMatchBackend().find(_pattern(icon), screen, config) == []

        assert ("more matches than were checked" in caplog.text) == cut_short


# ===========================================================================
# A FIND action that only the size-tolerant search can answer
# ===========================================================================


@pytest.fixture
def find_on(monkeypatch):
    """Find an image on a BGR screen where the exact search finds nothing."""
    cascade = CascadeDetector(backends=[InvariantMatchBackend()])
    monkeypatch.setattr(OpenCVMatcher, "dpi_aware_scales", lambda *_: [1.0, 1.5])
    monkeypatch.setattr(RealFindImplementation, "_create_cascade_detector", lambda *_: cascade)
    monkeypatch.setattr(RealFindImplementation, "_match_crops", lambda *_: ([], None))

    def search(screen: np.ndarray, image: np.ndarray, **options):
        shown = FakeScreen([])
        shown.desktop[:] = 240
        shown.draw(0, 0, screen[:, :, ::-1])  # FakeScreen holds RGB
        monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *_, **__: shown)
        (result,) = asyncio.run(
            RealFindImplementation()._execute_singles(
                [(_pattern(image), FindOptions(**options))], max_concurrent=1
            )
        )
        return result

    return search


class TestSizeTolerantFindAction:
    def test_does_not_act_on_a_button_of_another_colour(self, find_on):
        screen = _light_screen(other=(400, 250, _button(RED, "Print")))

        result = find_on(screen, _button(GREEN, "Save"), similarity=0.7)

        assert not result.found

    def test_edges_are_compared_with_edges(self, find_on):
        # Edges are one pixel wide at every size, so they only match at the same one
        save = _button(GREEN, "Save")
        screen = _light_screen(save=(300, 200, save))

        result = find_on(screen, save, similarity=0.7, edge_detection=True)

        (match,) = result.matches.to_list()
        assert (match.target.region.x, match.target.region.y) == (300, 200)

    @pytest.mark.parametrize(
        ("image", "options"),
        [
            (_button(YELLOW, "Save"), {"grayscale": True}),
            (_grainy(), {"color_tolerance": 250}),
        ],
        ids=["grayscale", "color_tolerance"],
    )
    def test_a_larger_button_with_preprocessing(self, find_on, image, options):
        larger = cv2.resize(image, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
        screen = _light_screen(save=(300, 200, larger))

        # The image has to be preprocessed too: in colour it scores 0.71 on the grey
        # screen, and with its grain 0.85 on the blurred one
        result = find_on(screen, image, similarity=0.9, **options)

        (match,) = result.matches.to_list()
        region = match.target.region
        assert (region.width, region.height) == (270, 84)
        assert abs(region.x - 300) <= 2 and abs(region.y - 200) <= 2

    def test_says_that_there_are_more_matches(self, find_on):
        # Small copies, so that 1200 of them fit on the screen
        icon = np.full((10, 10, 3), 255, np.uint8)
        icon[3:7, 3:7] = 0
        screen = np.full((30 * 16, 40 * 16, 3), 255, np.uint8)
        for y in range(30):
            for x in range(40):
                screen[y * 16 + 3 : y * 16 + 13, x * 16 + 3 : x * 16 + 13] = icon

        result = find_on(screen, icon, similarity=0.9, find_all=True)

        assert (len(result.matches.to_list()), result.limit_reached) == (1000, True)


# ===========================================================================
# InvariantMatchBackend properties
# ===========================================================================


class TestInvariantMatchBackendProperties:
    def test_instantiation_and_properties(self):
        from qontinui.find.backends.invariant_match_backend import InvariantMatchBackend

        b = InvariantMatchBackend()
        assert b.name == "invariant_template"
        assert b.estimated_cost_ms() == 120.0
        assert b.supports("template")
        assert not b.supports("text")
        assert not b.supports("accessibility_id")


# ===========================================================================
# Cascade integration
# ===========================================================================


class TestCascadeInvariantIntegration:
    def test_invariant_in_default_backends(self):
        cd = CascadeDetector()
        names = [b.name for b in cd.backends]
        assert "invariant_template" in names

    def test_invariant_ordered_after_feature(self):
        cd = CascadeDetector()
        costs = {b.name: b.estimated_cost_ms() for b in cd.backends}
        assert costs.get("invariant_template", 0) > costs.get("feature", 0)
        assert costs.get("invariant_template", 0) > costs.get("template", 0)

    def test_invariant_ordered_before_omniparser(self):
        cd = CascadeDetector()
        costs = {b.name: b.estimated_cost_ms() for b in cd.backends}
        if "omniparser" in costs:
            assert costs["invariant_template"] < costs["omniparser"]

    def test_preferred_backend_forces_invariant(self):
        """MatchSettings(preferred_backend='invariant_template') puts it first."""

        class StubBackend(DetectionBackend):
            def __init__(self, backend_name, cost, results=None):
                self._name = backend_name
                self._cost = cost
                self._results = results or []
                self.find_called = False

            def find(self, needle, haystack, config):
                self.find_called = True
                return list(self._results)

            def supports(self, needle_type):
                return needle_type == "template"

            def estimated_cost_ms(self):
                return self._cost

            @property
            def name(self):
                return self._name

        cheap = StubBackend(
            "cheap",
            10.0,
            [DetectionResult(0, 0, 10, 10, 0.95, "cheap")],
        )
        invariant = StubBackend(
            "invariant_template",
            120.0,
            [DetectionResult(0, 0, 10, 10, 0.99, "invariant_template")],
        )

        cd = CascadeDetector(backends=[cheap, invariant])

        # Without preferred_backend, cheap wins (cost-ordered)
        results = cd.find("needle", "haystack", {"needle_type": "template"})
        assert results[0].backend_name == "cheap"
        assert cheap.find_called
        assert not invariant.find_called

        # Reset
        cheap.find_called = False

        # With preferred_backend, invariant goes first
        ms = MatchSettings(preferred_backend="invariant_template")
        results = cd.find(
            "needle", "haystack", {"needle_type": "template", "match_settings": ms}
        )
        assert results[0].backend_name == "invariant_template"
        assert invariant.find_called
