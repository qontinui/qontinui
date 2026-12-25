"""TemplateMatcher must not report a match OpenCV invented.

OpenCV scores a single-colour template 1.0 at every position, and swaps the
template and the image when the template is the larger one.
"""

import numpy as np
import pytest

from qontinui.exceptions import ImageProcessingError
from qontinui.find.matchers.batch_template_matcher import BatchTemplateMatcher
from qontinui.find.matchers.template_matcher import TemplateMatcher
from qontinui.model.element import Pattern

RED = (0, 0, 255)


def _screen() -> np.ndarray:
    return np.random.RandomState(7).randint(0, 256, (200, 300, 3), dtype=np.uint8)


def _pattern(pixels: np.ndarray, name: str, mask: np.ndarray | None = None) -> Pattern:
    if mask is None:
        mask = np.ones(pixels.shape[:2], dtype=np.float32)
    return Pattern(id=name, name=name, pixel_data=pixels, mask=mask)


def _flat(height: int = 20, width: int = 40) -> np.ndarray:
    return np.full((height, width, 3), RED, dtype=np.uint8)


@pytest.mark.parametrize("find_all", [False, True])
def test_single_colour_pattern_is_an_error_not_a_match(find_all: bool) -> None:
    with pytest.raises(ImageProcessingError, match="single colour"):
        TemplateMatcher().find_matches(_screen(), _pattern(_flat(), "flat"), find_all=find_all)


@pytest.mark.parametrize("region", [(10, 10, 20, 10), (10, 10, 20, 100)])
def test_pattern_larger_than_search_region_is_an_error(
    region: tuple[int, int, int, int],
) -> None:
    pattern = _pattern(_screen()[100:120, 100:140].copy(), "big")
    with pytest.raises(ImageProcessingError, match="larger than the search area"):
        TemplateMatcher().find_matches(_screen(), pattern, search_region=region)


def test_pattern_exactly_the_size_of_the_region_is_found() -> None:
    pattern = _pattern(_screen()[100:120, 60:100].copy(), "exact")
    matches = TemplateMatcher().find_matches(_screen(), pattern, search_region=(60, 100, 40, 20))
    assert [(m.region.x, m.region.y) for m in matches if m.region] == [(60, 100)]


def test_masked_single_colour_pattern_is_still_matched() -> None:
    screen = _screen()
    screen[50:70, 80:120] = RED
    mask = np.ones((20, 40), dtype=np.float32)
    mask[0, 0] = 0.0
    matches = TemplateMatcher().find_matches(screen, _pattern(_flat(), "masked", mask))
    assert [(m.region.x, m.region.y) for m in matches if m.region] == [(80, 50)]


def test_debug_locations_include_the_search_region_offset() -> None:
    pattern = _pattern(_screen()[100:120, 60:100].copy(), "offset")
    _, debug = TemplateMatcher().find_matches_with_debug(
        _screen(), pattern, search_region=(50, 90, 100, 60), collect_debug=True
    )
    assert debug is not None
    assert debug["top_matches"][0]["location"] == {"x": 60, "y": 100}


def test_single_colour_pattern_is_found_by_a_method_that_can_score_it() -> None:
    screen = _screen()
    screen[50:70, 80:120] = RED
    matches = TemplateMatcher(method="TM_CCORR_NORMED").find_matches(
        screen, _pattern(_flat(), "flat"), similarity=0.99
    )
    assert [(m.region.x, m.region.y) for m in matches if m.region] == [(80, 50)]


def test_mask_that_hides_every_pixel_is_an_error() -> None:
    pattern = _pattern(_flat(), "hidden", np.zeros((20, 40), dtype=np.float32))
    with pytest.raises(ImageProcessingError, match="hides every pixel"):
        TemplateMatcher().find_matches(_screen(), pattern)


def _batch(
    patterns: list[Pattern],
    multiscale: bool,
    region: tuple[int, int, int, int] | None = None,
    scales: tuple[float, ...] = (1.0,),
) -> dict[str, list[tuple[int, int]]]:
    pytest.importorskip("MTM")
    matcher = BatchTemplateMatcher()
    if multiscale:
        results = matcher.find_all_patterns_multiscale(
            _screen(), patterns, search_region=region, scales=list(scales)
        )
    else:
        results = matcher.find_all_patterns(_screen(), patterns, search_region=region)
    return {
        name: [(m.region.x, m.region.y) for m in matches if m.region]
        for name, matches in results.items()
    }


@pytest.mark.parametrize("multiscale", [False, True])
def test_batch_does_not_find_a_single_colour_pattern(multiscale: bool) -> None:
    # A region of exactly the pattern's size is where MTM keeps the false hit.
    found = _batch([_pattern(_flat(), "flat")], multiscale, region=(10, 10, 40, 20))
    assert found == {"flat": []}


def test_batch_does_not_find_a_texture_that_shrinks_to_one_colour() -> None:
    board = (np.indices((40, 80)).sum(axis=0) % 2 * 255).astype(np.uint8)
    pattern = _pattern(np.repeat(board[:, :, None], 3, axis=2), "board")
    found = _batch([pattern], True, region=(10, 10, 40, 20), scales=(0.5,))
    assert found == {"board": []}


@pytest.mark.parametrize("multiscale", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_batch_leaves_out_an_oversized_pattern_and_finds_the_rest(
    multiscale: bool, masked: bool
) -> None:
    huge = np.tile(_screen(), (2, 2, 1))
    mask = np.ones(huge.shape[:2], dtype=np.float32)
    if masked:
        mask[0, 0] = 0.0
    real = _pattern(_screen()[100:120, 60:100].copy(), "real")
    found = _batch([_pattern(huge, "huge", mask), real], multiscale)
    assert found == {"huge": [], "real": [(60, 100)]}


@pytest.mark.parametrize("multiscale", [False, True])
def test_batch_leaves_out_a_hidden_pattern_and_finds_the_rest(multiscale: bool) -> None:
    hidden = _pattern(_flat(), "hidden", np.zeros((20, 40), dtype=np.float32))
    real = _pattern(_screen()[100:120, 60:100].copy(), "real")
    assert _batch([hidden, real], multiscale) == {"hidden": [], "real": [(60, 100)]}
