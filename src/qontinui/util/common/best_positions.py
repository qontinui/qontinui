"""Picks the best matches that do not overlap from the score maps of a search.

Shared by the searches that look for a caller's image on the screen. A plain
edge that is repeated over the screen scores above the threshold at hundreds of
thousands of positions, so none of this may do work in Python for each of them.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

# Most matches one search for all of them returns, best first. A search that
# leaves any out says so with limit_reached.
MAX_MATCHES = 1000

# How many positions are compared with the matches found so far in one step
POSITIONS_PER_STEP = 4096

# Decides which boxes overlap a match too much. Gets the distances in pixels from
# the left of the match to the left of the boxes, the same from top to top, and
# (width, height) of the match and of the boxes. Returns a boolean array with a
# row for each vertical distance and a column for each horizontal one.
OverlapRule = Callable[
    [np.ndarray, np.ndarray, tuple[int, int], tuple[int, int]], np.ndarray
]


@dataclass(frozen=True)
class ScoreMap:
    """How well an image of one size matches at each position.

    Attributes:
        scores: Scores by row and column, higher is better
        width: Width in pixels of a match on this map
        height: Height in pixels of a match on this map
        lefts: Left edge in pixels of a match in each column, ascending. None if
            a column is a pixel.
        tops: Top edge in pixels of a match in each row, ascending. None if a row
            is a pixel.
    """

    scores: np.ndarray
    width: int
    height: int
    lefts: np.ndarray | None = None
    tops: np.ndarray | None = None


class BestPosition(NamedTuple):
    """A match that does not overlap a better one."""

    map_index: int
    left: int
    top: int
    score: float


def iou_above(threshold: float, or_equal: bool = False) -> OverlapRule:
    """Two boxes overlap if their intersection over union is above the threshold.

    Args:
        threshold: Largest intersection over union of two boxes that are both kept
        or_equal: Whether boxes exactly at the threshold overlap too
    """

    def rule(
        across: np.ndarray, down: np.ndarray, kept: tuple[int, int], other: tuple[int, int]
    ) -> np.ndarray:
        shared_width = np.minimum(across + other[0], kept[0]) - np.maximum(across, 0)
        shared_height = np.minimum(down + other[1], kept[1]) - np.maximum(down, 0)
        shared = np.outer(shared_height.clip(0), shared_width.clip(0))
        iou = shared / (kept[0] * kept[1] + other[0] * other[1] - shared)
        overlapping: np.ndarray = iou >= threshold if or_equal else iou > threshold
        return overlapping

    return rule


def centres_within_half(
    across: np.ndarray, down: np.ndarray, kept: tuple[int, int], other: tuple[int, int]
) -> np.ndarray:
    """Two boxes overlap if their centres are less than half a match apart each way."""
    near_across = np.abs(across + other[0] // 2 - kept[0] // 2) < kept[0] // 2
    near_down = np.abs(down + other[1] // 2 - kept[1] // 2) < kept[1] // 2
    overlapping: np.ndarray = np.logical_and.outer(near_down, near_across)
    return overlapping


def find_best_positions(
    maps: Sequence[ScoreMap],
    threshold: float,
    overlaps: OverlapRule,
    limit: int = MAX_MATCHES,
    accepts: Callable[[BestPosition], bool] | None = None,
) -> tuple[list[BestPosition], bool]:
    """Find the positions at or above the threshold that do not overlap a better one.

    Takes the best position of all maps, rules out every position that overlaps
    it, on every map, takes the best of the rest, and so on. Removing overlaps on
    each map first and between the maps afterwards would give other matches.

    Args:
        maps: Score maps of one search, such as one for each size of the image
        threshold: Minimum score. NaN and infinite scores are no matches.
        overlaps: Which boxes overlap a match too much. Boxes that share no pixel
            with it are never ruled out.
        limit: Most positions to return
        accepts: Whether a position is a match, asked for the best ones first and for
            MAX_MATCHES at most. One that is not rules out what overlaps it on its own
            map only, as the image can be there in another size.

    Returns:
        Tuple of (positions, limit_reached):
        - positions: By descending score. Equal scores keep the order of the maps,
          and on a map the order from top left to bottom right.
        - limit_reached: True if there are more than the ones returned, or than
          accepts was asked for
    """
    edges = [
        (
            np.arange(m.scores.shape[1]) if m.lefts is None else m.lefts,
            np.arange(m.scores.shape[0]) if m.tops is None else m.tops,
        )
        for m in maps
    ]
    # The positions of all maps are numbered through, map by map and row by row
    starts = np.cumsum([0] + [m.scores.size for m in maps])
    ruled_out = np.zeros(starts[-1], dtype=bool)
    # Views, so that marking a position on one of them rules it out
    ruled_out_maps = [
        ruled_out[start : start + m.scores.size].reshape(m.scores.shape)
        for start, m in zip(starts[:-1], maps, strict=True)
    ]

    found = [
        np.flatnonzero(np.isfinite(m.scores) & (m.scores >= threshold)) for m in maps
    ]
    if not any(len(indices) for indices in found):
        return [], False
    scores = np.concatenate(
        [m.scores.ravel()[indices] for m, indices in zip(maps, found, strict=True)]
    )
    candidates = np.concatenate(
        [start + indices for start, indices in zip(starts[:-1], found, strict=True)]
    )[np.argsort(-scores, kind="stable")]

    positions: list[BestPosition] = []
    refused = 0
    for first in range(0, len(candidates), POSITIONS_PER_STEP):
        step = candidates[first : first + POSITIONS_PER_STEP]
        while True:
            step = step[~ruled_out[step]]
            if len(step) == 0:
                break
            if len(positions) >= limit or (accepts and len(positions) + refused >= MAX_MATCHES):
                return positions, True
            best, step = int(step[0]), step[1:]
            index = int(np.searchsorted(starts, best, side="right")) - 1
            kept = maps[index]
            row, column = divmod(best - int(starts[index]), kept.scores.shape[1])
            left, top = int(edges[index][0][column]), int(edges[index][1][row])
            position = BestPosition(index, left, top, float(kept.scores[row, column]))
            accepted = accepts is None or accepts(position)
            if accepted:
                positions.append(position)
            else:
                refused += 1
            for i, (m, (lefts, tops), marks) in enumerate(
                zip(maps, edges, ruled_out_maps, strict=True)
            ):
                if not accepted and i != index:
                    continue
                # The boxes that share a pixel with the match
                x1, x2 = np.searchsorted(lefts, (left - m.width + 1, left + kept.width))
                y1, y2 = np.searchsorted(tops, (top - m.height + 1, top + kept.height))
                marks[y1:y2, x1:x2] |= overlaps(
                    lefts[x1:x2] - left,
                    tops[y1:y2] - top,
                    (kept.width, kept.height),
                    (m.width, m.height),
                )
    return positions, False
