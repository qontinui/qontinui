"""Other image search paths must not find images that are not there.

Frames are generated. A single-colour image scores 1.0 at every position, and
OpenCV swaps an image that is larger than the screen in both directions.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image
from qontinui_schemas.testing.assertions import AssertionStatus

from qontinui.cache.action_cache import ActionCache
from qontinui.find.backends.cascade import CascadeDetector
from qontinui.find.backends.omniparser_backend import OmniParserBackend
from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher
from qontinui.healing.vision_healer import VisionHealer
from qontinui.model.element import Pattern
from qontinui.perception.matching import ElementMatcher
from qontinui.validation.visual_validator import VisualValidator
from qontinui.vision.verification.assertions.count import CountAssertion
from qontinui.vision.verification.assertions.state import StateAssertion
from qontinui.vision.verification.assertions.visibility import VisibilityAssertion
from qontinui.vision.verification.config import get_default_config
from qontinui.vision.verification.detection.template import TemplateEngine
from qontinui.vision.verification.dsl import ElementsVerifier, ElementVerifier
from qontinui.vision.verification.errors import UnsearchableTemplateError
from qontinui.vision.verification.expect import VisionExpect
from qontinui.vision.verification.locators.image import ImageLocator


@pytest.fixture(autouse=True)
def _write_diffs_to_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Failed screenshot assertions save a diff under the current directory."""
    monkeypatch.chdir(tmp_path)


def _noise(height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (height, width, 3), dtype=np.uint8)


SCREEN = _noise(120, 160)
FLAT = np.full((20, 20, 3), 200, dtype=np.uint8)
# Contains the whole screen, so a swapped match scores 1.0
OVERSIZED = np.pad(SCREEN, ((30, 30), (20, 20), (0, 0)))
UNMATCHABLE = pytest.mark.parametrize(
    "needle", [FLAT, OVERSIZED], ids=["single_colour", "oversized"]
)


@UNMATCHABLE
def test_hal_matcher_finds_nothing(needle: np.ndarray) -> None:
    matcher = OpenCVMatcher()
    screen, image = Image.fromarray(SCREEN), Image.fromarray(needle)

    assert matcher.find_pattern(screen, image) is None
    assert matcher.find_all_patterns(screen, image) == []
    assert matcher.find_template_multiscale(screen, image) is None
    assert matcher.find_template_invariant(screen, image) is None
    assert matcher.find_all_template_invariant(screen, image) == []


def test_hal_matcher_still_finds_a_textured_image() -> None:
    crop = Image.fromarray(SCREEN[40:70, 50:90])

    match = OpenCVMatcher().find_pattern(Image.fromarray(SCREEN), crop)

    assert match is not None
    assert (match.x, match.y) == (50, 40)


def test_cascade_fallback_does_not_find_a_single_colour_image() -> None:
    pattern = Pattern(
        id="flat",
        name="flat",
        pixel_data=FLAT,
        mask=np.ones(FLAT.shape[:2], dtype=np.float32),
    )

    assert CascadeDetector().find(pattern, Image.fromarray(SCREEN), {}) == []


@UNMATCHABLE
def test_healer_visual_search_finds_nothing(needle: np.ndarray) -> None:
    assert VisionHealer()._try_visual_search(SCREEN, needle, None) is None


@UNMATCHABLE
def test_validator_finds_nothing(needle: np.ndarray) -> None:
    assert VisualValidator()._find_pattern(SCREEN, needle, 0.8) is None


@UNMATCHABLE
def test_verification_engine_finds_nothing(needle: np.ndarray) -> None:
    assert TemplateEngine()._find_single_scale(SCREEN, needle, 0.8) == []


@UNMATCHABLE
def test_image_locator_finds_nothing(needle: np.ndarray) -> None:
    locator = ImageLocator("unused.png")

    with pytest.raises(UnsearchableTemplateError):
        locator._find_single_scale(SCREEN, needle, 0.8, 5)


@UNMATCHABLE
def test_element_matcher_finds_nothing(needle: np.ndarray) -> None:
    assert ElementMatcher().match_template(needle, SCREEN, method="ccoeff") == []


def test_hidden_assertion_does_not_pass_for_an_unsearchable_template(
    tmp_path,
) -> None:
    path = tmp_path / "flat.png"
    Image.fromarray(FLAT).save(path)

    result = asyncio.run(
        VisibilityAssertion(ImageLocator(path)).to_be_hidden(SCREEN, timeout_ms=0)
    )

    assert result.status == AssertionStatus.ERROR


@pytest.mark.parametrize(
    "method, args",
    [
        ("to_have_count", (0,)),
        ("to_have_count_at_least", (0,)),
        ("to_have_count_at_most", (1,)),
        ("to_have_count_between", (0, 1)),
    ],
)
def test_count_assertions_say_why_an_unsearchable_template_has_no_count(
    tmp_path, method: str, args: tuple[int, ...]
) -> None:
    path = tmp_path / "flat.png"
    Image.fromarray(FLAT).save(path)
    assertion = CountAssertion(ImageLocator(path))

    result = asyncio.run(getattr(assertion, method)(*args, SCREEN, timeout_ms=0))

    assert result.status == AssertionStatus.ERROR
    assert "single colour" in result.error_message


class _DslVerifier:
    """The parts of Verifier that the element verifiers use."""

    _config = None
    _environment = None

    async def _get_screenshot(self):
        return SCREEN

    def _resolve_target(self, target):
        return ImageLocator(target)


@pytest.mark.parametrize("needle", [FLAT, OVERSIZED], ids=["flat", "oversized"])
def test_dsl_does_not_call_an_unsearchable_element_hidden(
    tmp_path, needle: np.ndarray
) -> None:
    path = tmp_path / "needle.png"
    Image.fromarray(needle).save(path)

    element = ElementVerifier(_DslVerifier(), path).with_timeout(0).soft()

    assert not asyncio.run(element.is_hidden()).passed


@pytest.mark.parametrize(
    "locator_args",
    [{}, {"multi_scale": True, "scale_range": (0.5, 0.5), "scale_steps": 1}],
    ids=["oversized", "every-scale-flat"],
)
def test_hidden_assertion_errors_when_nothing_could_be_searched(
    tmp_path, locator_args: dict
) -> None:
    needle = OVERSIZED if not locator_args else _checkerboard(20)
    path = tmp_path / "needle.png"
    Image.fromarray(needle).save(path)

    result = asyncio.run(
        VisibilityAssertion(ImageLocator(path, **locator_args)).to_be_hidden(
            SCREEN, timeout_ms=0
        )
    )

    assert result.status == AssertionStatus.ERROR


@pytest.mark.parametrize("negated", [False, True], ids=["plain", "negated"])
def test_soft_expect_reports_an_error_instead_of_raising(
    tmp_path, negated: bool
) -> None:
    path = tmp_path / "big.png"
    Image.fromarray(OVERSIZED).save(path)
    expectation = _expect(path).soft()
    if negated:
        expectation = expectation.not_()

    assert asyncio.run(expectation.to_be_visible()).status == AssertionStatus.ERROR


def test_hard_expect_raises_for_an_unsearchable_template(tmp_path) -> None:
    path = tmp_path / "big.png"
    Image.fromarray(OVERSIZED).save(path)

    with pytest.raises(UnsearchableTemplateError):
        asyncio.run(_expect(path).to_be_visible())


def _expect(path) -> VisionExpect:
    async def screenshot(force: bool = False) -> np.ndarray:
        return SCREEN

    config = get_default_config().model_copy(deep=True)
    config.wait.default_timeout = 0
    expectation = VisionExpect(ImageLocator(path), config)
    expectation._get_screenshot = screenshot
    return expectation


def test_state_assertion_reports_an_unsearchable_template(tmp_path) -> None:
    path = tmp_path / "big.png"
    Image.fromarray(OVERSIZED).save(path)

    result = asyncio.run(StateAssertion(ImageLocator(path)).to_be_enabled(SCREEN))

    assert result.status == AssertionStatus.ERROR


@pytest.mark.parametrize("method", ["to_be_hidden", "to_have_count_at_least"])
def test_assertions_keep_polling_until_the_frame_can_be_searched(
    tmp_path, method: str
) -> None:
    crop = SCREEN[40:70, 50:90]
    path = tmp_path / "needle.png"
    Image.fromarray(crop[..., ::-1]).save(path)  # frames are BGR

    async def full_frame() -> np.ndarray:
        return SCREEN

    small = SCREEN[:10, :10]
    if method == "to_be_hidden":
        assertion = VisibilityAssertion(ImageLocator(path))
        # The search of the full frame must start before the deadline
        call = assertion.to_be_hidden(small, full_frame, timeout_ms=2000)
        expected = AssertionStatus.FAILED  # it is on the full frame
    else:
        call = CountAssertion(ImageLocator(path)).to_have_count_at_least(
            1, small, full_frame, timeout_ms=5000
        )
        expected = AssertionStatus.PASSED

    assert asyncio.run(call).status == expected


def test_hidden_assertion_errors_when_the_template_cannot_be_loaded(
    tmp_path,
) -> None:
    locator = ImageLocator(tmp_path / "missing.png")

    result = asyncio.run(
        VisibilityAssertion(locator).to_be_hidden(SCREEN, timeout_ms=0)
    )

    assert result.status == AssertionStatus.ERROR


def test_one_flat_scale_does_not_stop_the_search(tmp_path) -> None:
    needle = _checkerboard(20)
    screen = np.full((100, 100, 3), 128, dtype=np.uint8)
    screen[30:50, 40:60] = needle
    path = tmp_path / "needle.png"
    Image.fromarray(needle).save(path)
    locator = ImageLocator(
        path, multi_scale=True, scale_range=(0.5, 1.0), scale_steps=2
    )

    matches = asyncio.run(locator.find_all(screen))

    assert [(m.bounds.x, m.bounds.y) for m in matches] == [(40, 30)]


def test_negated_has_text_does_not_pass_for_an_unsearchable_template(
    tmp_path,
) -> None:
    path = tmp_path / "flat.png"
    Image.fromarray(FLAT).save(path)
    element = ElementVerifier(_DslVerifier(), path).with_timeout(0).soft()

    result = asyncio.run(element.not_().has_text("Error"))

    assert not result.passed
    assert "single colour" in result.message


@pytest.mark.parametrize(
    "method, args",
    [("have_count", (0,)), ("are_aligned", ()), ("have_consistent_spacing", ())],
)
def test_soft_elements_verifier_fails_without_raising(
    tmp_path, method: str, args: tuple[int, ...]
) -> None:
    path = tmp_path / "flat.png"
    Image.fromarray(FLAT).save(path)
    elements = ElementsVerifier(_DslVerifier(), [path]).soft()

    result = asyncio.run(getattr(elements, method)(*args))

    assert not result.passed
    assert "single colour" in result.message


def _cache_accepts(cached: np.ndarray, screen: np.ndarray) -> bool:
    height, width = cached.shape[:2]
    entry = SimpleNamespace(
        coordinates=SimpleNamespace(
            region_x=0, region_y=0, region_width=width, region_height=height
        )
    )
    valid, _ = ActionCache(enabled=False)._validate_entry(
        entry, screen, SimpleNamespace(mask=None, pixel_data=cached)
    )
    return valid


def test_cache_rejects_a_single_colour_template_that_differs_in_one_channel() -> None:
    cached = np.full((10, 10, 3), 200, dtype=np.uint8)
    screen = cached.copy()
    screen[:2, :, 0] = 0  # a fifth of the pixels, one channel only

    assert not _cache_accepts(cached, screen)


def test_cache_rejects_a_single_colour_grayscale_template_of_another_shade() -> None:
    assert not _cache_accepts(
        np.full((10, 10), 200, dtype=np.uint8), np.full((10, 10), 90, dtype=np.uint8)
    )


def _checkerboard(size: int) -> np.ndarray:
    """One-pixel checkerboard: textured, but one colour once shrunk."""
    cells = (np.indices((size, size)).sum(axis=0) % 2 * 255).astype(np.uint8)
    return np.dstack([cells] * 3)


def test_coarse_pass_falls_back_when_shrinking_flattens_the_template() -> None:
    screen = np.full((200, 200, 3), 128, dtype=np.uint8)
    needle = _checkerboard(32)
    screen[60:92, 40:72] = needle

    matches = TemplateEngine()._find_coarse_to_fine(screen, needle, 0.9)

    assert [(m.bounds.x, m.bounds.y) for m in matches] == [(40, 60)]


def test_healer_skips_scales_that_flatten_the_pattern(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cv2, "resize", lambda _image, size: FLAT)

    # The pattern is not on the screen, and every scaled copy is flat
    assert VisionHealer()._try_visual_search(SCREEN, _checkerboard(20), None) is None


def test_healer_tries_smaller_scales_for_an_oversized_pattern() -> None:
    # Smooth shapes, so that a rescaled copy still correlates
    screen = np.asarray(Image.fromarray(_noise(8, 8)).resize((100, 100)))
    pattern = np.asarray(Image.fromarray(screen).resize((110, 110)))

    found = VisionHealer()._try_visual_search(screen, pattern, None)

    assert found is not None


@pytest.mark.parametrize(
    ("screen", "expected"),
    [(SCREEN, False), (np.full((120, 160, 3), 200, dtype=np.uint8), True)],
    ids=["something_else", "same_colour"],
)
def test_cache_validates_a_single_colour_template_by_its_pixels(
    screen: np.ndarray, expected: bool
) -> None:
    entry = SimpleNamespace(
        coordinates=SimpleNamespace(
            region_x=0, region_y=0, region_width=20, region_height=20
        )
    )
    cache = ActionCache(enabled=False)

    valid, _ = cache._validate_entry(entry, screen, SimpleNamespace(mask=None, pixel_data=FLAT))

    assert valid is expected


def test_cache_pixel_comparison_counts_grayscale_pixels() -> None:
    entry = SimpleNamespace(
        coordinates=SimpleNamespace(
            region_x=0, region_y=0, region_width=20, region_height=20
        )
    )
    screen = np.full((40, 40), 200, dtype=np.uint8)
    screen[:, 0] = 0  # one column in twenty differs

    valid, _ = ActionCache(enabled=False)._validate_entry(
        entry, screen, SimpleNamespace(mask=None, pixel_data=FLAT[:, :, 0])
    )

    assert valid


def test_omniparser_filter_drops_a_single_colour_needle() -> None:
    element = SimpleNamespace(
        bounding_box=SimpleNamespace(x=10, y=10, width=30, height=30),
        confidence=1.0,
        label="button",
        element_type="button",
        metadata={},
    )

    assert OmniParserBackend()._match_by_template(FLAT, SCREEN, [element], {}) == []
