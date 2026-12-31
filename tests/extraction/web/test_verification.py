"""An extracted element is verified if its picture is found at its place on the page."""

import numpy as np
import pytest

from qontinui.extraction.web.verification import (
    ClickableVerifier,
    ExtractedClickable,
    VerificationResult,
)

W, H = 60, 24


def _noise(width: int, height: int, seed: int, low: int = 0, high: int = 256) -> np.ndarray:
    return np.random.default_rng(seed).integers(low, high, (height, width, 3), np.uint8)


# In colour, so that a page in another channel order would not match
ELEMENT = _noise(W, H, seed=1)


def _page(*places: tuple[int, int], size: tuple[int, int] = (400, 300)) -> np.ndarray:
    page = _noise(*size, seed=2, low=100, high=110)
    for x, y in places:
        page[y : y + H, x : x + W] = ELEMENT
    return page


def _clickable(element: np.ndarray, page: np.ndarray | None, x: int = 100, y: int = 80):
    """An element that the page says is at (x, y)."""
    height, width = element.shape[:2]
    return ExtractedClickable(
        element_id="save",
        selector="#save",
        tag_name="button",
        bounding_box={"x": x, "y": y, "width": width, "height": height},
        screenshot=element,
        page_screenshot_before=page,
        # What an earlier check left
        is_verified=True,
        match_confidence=0.5,
        match_location=(1, 1),
    )


def _checked(clickable: ExtractedClickable) -> tuple:
    return clickable.is_verified, clickable.match_confidence, clickable.match_location


def _verify(clickable: ExtractedClickable) -> VerificationResult:
    return ClickableVerifier().verify_clickable(clickable)


@pytest.mark.parametrize("off", [0, 10])
def test_an_element_at_its_place_is_verified(off: int) -> None:
    clickable = _clickable(ELEMENT, _page((100 + off, 80)))

    result = _verify(clickable)

    assert result.is_verified
    assert result.match_confidence > 0.99
    assert result.match_location == (100 + off, 80)
    assert result.expected_location == (100, 80)
    assert result.location_error == off
    assert result.error_message is None
    assert clickable.is_verified
    assert clickable.match_confidence == result.match_confidence
    assert clickable.match_location == (100 + off, 80)


def test_an_element_in_another_place_is_not_verified() -> None:
    clickable = _clickable(ELEMENT, _page((250, 80)))

    result = _verify(clickable)

    assert not result.is_verified
    assert not clickable.is_verified
    assert result.match_location == (250, 80)
    assert result.location_error == 150
    assert result.error_message == "Location error: 150.0px"


def test_a_missing_element_is_not_found() -> None:
    clickable = _clickable(ELEMENT, _page())

    result = _verify(clickable)

    assert (result.is_verified, result.match_confidence) == (False, 0.0)
    assert result.match_location is None
    assert result.error_message == "Pattern not found in page screenshot"
    assert _checked(clickable) == (False, 0.0, None)


@pytest.mark.parametrize(
    "element, page",
    [
        pytest.param(ELEMENT, ELEMENT[:20, :50], id="larger than its page"),
        pytest.param(ELEMENT, None, id="no page"),
        pytest.param(np.full((H, W, 3), 105, np.uint8), _page((100, 80)), id="a single colour"),
    ],
)
def test_an_element_that_cannot_be_searched_is_not_verified(
    element: np.ndarray, page: np.ndarray | None
) -> None:
    clickable = _clickable(element, page)

    result = _verify(clickable)

    assert (result.is_verified, result.match_confidence) == (False, 0.0)
    assert result.match_location is None
    assert result.error_message
    assert _checked(clickable) == (False, 0.0, None)
