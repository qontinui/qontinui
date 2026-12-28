"""The shared overlap removal gives what each search gave before it was shared.

Most searches used to build an object for each position above the threshold and
to compare it with the matches kept so far. That is kept here as the reference.
"""

import numpy as np
import pytest

from qontinui.util.common.best_positions import (
    ScoreMap,
    centres_within_half,
    find_best_positions,
    iou_above,
)

THRESHOLD = 0.6
SIZES = [(12, 8), (15, 10), (9, 6)]


def _iou(a, b) -> float:
    shared_width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    shared_height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if shared_width <= 0 or shared_height <= 0:
        return 0.0
    shared = shared_width * shared_height
    return shared / (a[2] * a[3] + b[2] * b[3] - shared)


def _centres_near(a, b) -> bool:
    across = abs((a[0] + a[2] // 2) - (b[0] + b[2] // 2))
    down = abs((a[1] + a[3] // 2) - (b[1] + b[3] // 2))
    return across < b[2] // 2 and down < b[3] // 2


def _every_position(maps, overlap):
    """The previous algorithm: all positions above the threshold, then overlaps."""
    found = []
    for index, m in enumerate(maps):
        for row, column in np.argwhere(m.scores >= THRESHOLD):
            score = float(m.scores[row, column])
            if not np.isfinite(score):
                continue
            x = int(column if m.lefts is None else m.lefts[column])
            y = int(row if m.tops is None else m.tops[row])
            found.append(((x, y, m.width, m.height), index, score))
    kept = []
    for candidate in sorted(found, key=lambda f: f[2], reverse=True):
        if not any(overlap(candidate[0], other[0]) for other in kept):
            kept.append(candidate)
    return [(index, box[0], box[1], score) for box, index, score in kept]


def _random_map(rng, size, cell=None) -> ScoreMap:
    rows, columns = (45, 60) if cell is None else (14, 18)
    # Few different scores, so that many are equal
    scores = (rng.integers(0, 14, (rows, columns)) / 20).astype(np.float32)
    # A plain edge: the best score in a whole column
    scores[:, rng.integers(0, columns)] = 1.0
    scores[tuple(rng.integers(0, rows, 3)), tuple(rng.integers(0, columns, 3))] = (
        np.nan,
        np.inf,
        -np.inf,
    )
    if cell is None:
        return ScoreMap(scores, *size)
    return ScoreMap(
        scores,
        *size,
        lefts=(np.arange(columns) * cell).astype(int),
        tops=(np.arange(rows) * cell).astype(int),
    )


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize(
    ("rule", "reference", "sizes", "cell"),
    [
        pytest.param(
            iou_above(0.5, or_equal=True), lambda a, b: _iou(a, b) >= 0.5, SIZES, None, id="hal"
        ),
        pytest.param(iou_above(0.3), lambda a, b: _iou(a, b) > 0.3, SIZES[:1], None, id="template"),
        pytest.param(iou_above(0.0), lambda a, b: _iou(a, b) > 0.0, SIZES, None, id="no-overlap"),
        pytest.param(centres_within_half, _centres_near, SIZES[:1], None, id="edge"),
        pytest.param(iou_above(0.5), lambda a, b: _iou(a, b) > 0.5, SIZES[:1], 3.7, id="qatm"),
        pytest.param(
            iou_above(0.5), lambda a, b: _iou(a, b) > 0.5, SIZES, 2.3, id="scale-adaptive"
        ),
    ],
)
def test_same_matches_as_comparing_every_position(seed, rule, reference, sizes, cell) -> None:
    rng = np.random.default_rng(seed)
    maps = [_random_map(rng, size, cell) for size in sizes]
    expected = _every_position(maps, reference)

    positions, limit_reached = find_best_positions(maps, THRESHOLD, rule)

    assert [tuple(p) for p in positions] == expected
    assert 1 < len(expected) < 1000 and not limit_reached


def test_exactly_at_the_iou_threshold() -> None:
    # 12 wide and 4 apart: 8 of 16 columns are shared
    scores = np.zeros((1, 5))
    scores[0, [0, 4]] = 1.0
    maps = [ScoreMap(scores, 12, 8)]

    above, _ = find_best_positions(maps, 0.5, iou_above(0.5))
    at_or_above, _ = find_best_positions(maps, 0.5, iou_above(0.5, or_equal=True))

    assert (len(above), len(at_or_above)) == (2, 1)


def test_equal_scores_keep_the_order_of_the_maps() -> None:
    maps = [ScoreMap(np.ones((1, 1)), 10, 10), ScoreMap(np.ones((1, 1)), 12, 12)]

    positions, _ = find_best_positions(maps, 0.5, iou_above(0.5))

    assert [p.map_index for p in positions] == [0]


def test_a_better_match_on_a_later_map_rules_out_one_on_an_earlier() -> None:
    maps = [ScoreMap(np.full((1, 1), 0.8), 10, 10), ScoreMap(np.full((1, 1), 0.9), 12, 12)]

    positions, _ = find_best_positions(maps, 0.5, iou_above(0.5))

    assert [(p.map_index, p.score) for p in positions] == [(1, 0.9)]


@pytest.mark.parametrize("scores", [np.zeros((4, 5)), np.full((4, 5), np.nan), np.zeros((0, 5))])
def test_nothing_above_the_threshold(scores) -> None:
    assert find_best_positions([ScoreMap(scores, 2, 2)], 0.5, iou_above(0.5)) == ([], False)


def test_no_maps() -> None:
    assert find_best_positions([], 0.5, iou_above(0.5)) == ([], False)


@pytest.mark.parametrize(("limit", "expected"), [(2, (2, True)), (3, (3, False)), (4, (3, False))])
def test_limit_reached_only_if_there_are_more(limit, expected) -> None:
    scores = np.zeros((1, 50))
    scores[0, [0, 20, 40]] = [0.7, 0.9, 0.8]

    positions, limit_reached = find_best_positions(
        [ScoreMap(scores, 5, 5)], 0.5, iou_above(0.5), limit
    )

    assert (len(positions), limit_reached) == expected
    assert [p.left for p in positions] == [20, 40, 0][: expected[0]]
