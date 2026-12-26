"""Analysis paths must not treat a single-colour image as matching anything.

Correlation scores such an image 1.0 at every position.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import qontinui.vision.verification as verification
from qontinui.discovery.click_analysis.co_occurrence_analyzer import (
    CoOccurrenceAnalyzer,
)
from qontinui.discovery.pixel_analysis.position_classifier import PositionClassifier
from qontinui.discovery.state_analysis.image_extractor import StateImageExtractor
from qontinui.discovery.state_construction.state_builder import StateBuilder
from qontinui.extraction.web.element_comparator import TemplateMatchComparator
from qontinui.state_management.builders.state_machine_builder import (
    ImageMatchingStateMachineBuilder,
    TrackedImage,
)
from qontinui.vision.verification.assertions.text import TextAssertion


@pytest.fixture(autouse=True)
def _write_diffs_to_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Failed screenshot assertions save a diff under the current directory."""
    monkeypatch.chdir(tmp_path)


def _noise(height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (height, width, 3), dtype=np.uint8)


SCREEN = _noise(120, 160)
FLAT = np.full((20, 20, 3), 200, dtype=np.uint8)


def _fingerprint(element_id: str) -> SimpleNamespace:
    return SimpleNamespace(element_id=element_id, quick_match=lambda other: True)


def test_comparator_does_not_match_a_blank_element_with_another() -> None:
    result = TemplateMatchComparator().compare(
        _fingerprint("a"), _fingerprint("b"), FLAT, SCREEN[:20, :20]
    )

    assert not result.is_match


def test_comparator_matches_two_blank_elements_of_the_same_colour() -> None:
    result = TemplateMatchComparator().compare(
        _fingerprint("a"), _fingerprint("b"), FLAT, FLAT.copy()
    )

    assert result.is_match


def test_comparator_does_not_match_a_blank_element_with_a_labelled_one() -> None:
    blank = np.full((40, 120, 3), 255, dtype=np.uint8)
    labelled = blank.copy()
    labelled[16:24, 40:80] = 0

    result = TemplateMatchComparator().compare(
        _fingerprint("a"), _fingerprint("b"), blank, labelled
    )

    assert not result.is_match


@pytest.mark.parametrize(
    "other, merged",
    [(SCREEN[:20, :21], False), (np.full((20, 21, 3), 200, dtype=np.uint8), True)],
    ids=["textured", "wider_blank"],
)
def test_builder_merges_a_blank_image_only_with_a_blank_one(
    other: np.ndarray, merged: bool
) -> None:
    builder = ImageMatchingStateMachineBuilder(screenshots_dir=Path("."))
    builder.tracked_images = [
        TrackedImage(
            id=name,
            name=name,
            source_bbox={"x": 0, "y": 0, "w": image.shape[1], "h": image.shape[0]},
            source_screenshot_id=name,
            image_data=image,
        )
        for name, image in (("flat", FLAT), ("other", other))
    ]

    builder.deduplicate_tracked_images()

    assert len(builder.tracked_images) == (1 if merged else 2)


def test_blank_image_is_not_claimed_to_be_in_a_fixed_position() -> None:
    assert not PositionClassifier().is_position_fixed(FLAT, [SCREEN])
    assert PositionClassifier().classify_position_type(FLAT, [SCREEN]) == "unknown"


def test_regions_of_different_sizes_are_not_consistent() -> None:
    blank = np.full_like(SCREEN, 200)

    score = StateBuilder()._check_region_consistency(
        [blank, blank[:10]], (0, 0, 20, 20)
    )

    assert score == 0.0


def test_position_classifier_finds_no_occurrence_of_a_blank_image() -> None:
    assert PositionClassifier().find_occurrences(FLAT, [SCREEN]) == []


def test_image_extractor_finds_no_occurrence_of_a_blank_image() -> None:
    state_image = SimpleNamespace(image=FLAT, similarity_threshold=0.8)
    frame = SimpleNamespace(image=SCREEN, frame_index=0)

    assert StateImageExtractor()._find_occurrences(state_image, [frame]) == []


def test_co_occurrence_does_not_report_a_blank_template_as_present() -> None:
    present = CoOccurrenceAnalyzer()._detect_templates_in_frame(
        SCREEN[:, :, 0], {"flat": FLAT[:, :, 0]}
    )

    assert present == set()


def test_blank_region_is_not_consistent_with_a_textured_one() -> None:
    blank = np.full_like(SCREEN, 200)

    score = StateBuilder()._check_region_consistency([blank, SCREEN], (0, 0, 20, 20))

    assert score < 0.5


def test_has_text_does_not_read_the_screen_for_a_missing_element() -> None:
    class MissingElement:
        async def find(self, screenshot):
            return None

    assertion = TextAssertion(locator=MissingElement())

    async def read_whole_screen(screenshot, region=None):
        return "Submit", []

    assertion._extract_text = read_whole_screen

    result = asyncio.run(assertion.to_have_text("Submit", SCREEN, timeout_ms=0))

    assert result.status.value == "failed"
    assert result.error_message == "Element not found"


def test_unsearchable_error_is_exported() -> None:
    assert "UnsearchableTemplateError" in verification.__all__
    assert issubclass(verification.UnsearchableTemplateError, verification.VisionError)


BLANK = np.full((40, 40, 3), 200, dtype=np.uint8)
# One stray pixel: not a single colour, but the same blank to the eye
NEARLY_BLANK = BLANK.copy()
NEARLY_BLANK[0, 0] = 180
BOTH_ORDERS = pytest.mark.parametrize(
    "first, second",
    [(BLANK, NEARLY_BLANK), (NEARLY_BLANK, BLANK)],
    ids=["blank_first", "nearly_blank_first"],
)


@BOTH_ORDERS
def test_comparator_matches_blank_and_nearly_blank_in_either_order(
    first: np.ndarray, second: np.ndarray
) -> None:
    result = TemplateMatchComparator().compare(
        _fingerprint("a"), _fingerprint("b"), first, second
    )

    assert result.is_match


@BOTH_ORDERS
def test_builder_merges_blank_and_nearly_blank_in_either_order(
    first: np.ndarray, second: np.ndarray
) -> None:
    builder = ImageMatchingStateMachineBuilder(screenshots_dir=Path("."))
    builder.tracked_images = [
        TrackedImage(
            id=name,
            name=name,
            source_bbox={"x": 0, "y": 0, "w": 40, "h": 40},
            source_screenshot_id=name,
            image_data=image,
        )
        for name, image in (("first", first), ("second", second))
    ]

    builder.deduplicate_tracked_images()

    assert len(builder.tracked_images) == 1


@BOTH_ORDERS
def test_region_consistency_does_not_depend_on_which_frame_is_blank(
    first: np.ndarray, second: np.ndarray
) -> None:
    score = StateBuilder()._check_region_consistency([first, second], (0, 0, 40, 40))

    assert score > 0.99


@pytest.mark.parametrize("small_first", [True, False], ids=["small_first", "big_first"])
def test_builder_merges_a_nearly_blank_image_into_a_larger_blank_one(
    small_first: bool,
) -> None:
    images = [NEARLY_BLANK, np.full((60, 60, 3), 200, dtype=np.uint8)]
    if not small_first:
        images.reverse()
    builder = ImageMatchingStateMachineBuilder(screenshots_dir=Path("."))
    builder.tracked_images = [
        TrackedImage(
            id=str(index),
            name=str(index),
            source_bbox={"x": 0, "y": 0, "w": image.shape[1], "h": image.shape[0]},
            source_screenshot_id=str(index),
            image_data=image,
        )
        for index, image in enumerate(images)
    ]

    builder.deduplicate_tracked_images()

    assert len(builder.tracked_images) == 1


def test_image_of_one_grey_shade_is_not_claimed_to_be_in_a_fixed_position() -> None:
    """Two colours of equal brightness, which grayscale matching cannot tell apart."""
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[:, :5] = (100, 0, 0)
    image[:, 5:] = (0, 19, 0)

    assert not PositionClassifier().is_position_fixed(image, [SCREEN])
    assert PositionClassifier().classify_position_type(image, [SCREEN]) == "unknown"
