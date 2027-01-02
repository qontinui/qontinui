"""Checks that a match shows the content of the searched image, not only its frame.

Shared by the searches that look for a caller's image on the screen. Most pixels of a
button are its face and its border, which it shares with the other buttons of a
toolbar, so the score of the whole image is high for all of them. Here each match is
compared once more inside the frame, part by part, and every part has to agree.

In an image of a whole dialog or panel, a part often changes: a value, a selected line, an
icon. The mouse pointer can also be on it. The pixel searches let a small share of the
parts of a high image differ. That can be several values in a wide dialog, one word of the
question a dialog asks ("Turn the backup on?" and "off?"), or a label on or near a large
picture with few clear edges. Where that matters, search for the text or the button alone.

A low image looks like a button or a row of a list, and all its parts have to agree. So a
strip or a dialog of two or three lines is often not found when a value in it changes or
something covers a part of it. Neither are some pictures with few clear edges.

That refuses most other labels, but not all: some differ only in a small or similar
character ("Item 3" and "Item 8"), and some short ones look alike ("On" and "Off"). Text
that differs from its background by less than about 40 grey levels is not compared, or
only where noise gives it edges.
"""

import logging
from collections.abc import Iterator, Sequence
from copy import copy
from functools import cached_property
from itertools import product

import cv2
import numpy as np

from .best_positions import (
    MAX_MATCHES,
    BestPosition,
    OverlapRule,
    ScoreMap,
    centres_within_half,
    find_best_positions,
)

logger = logging.getLogger(__name__)

# Canny thresholds of the edges that are compared
CANNY_LOW = 50
CANNY_HIGH = 150

# A match of a pixel search is accepted if every part of its content that is not flat
# correlates this well, or if its edges agree. Inverted counts as equal, as for a button
# that turns dark. The measurements are in coord finding 663d7538
_MIN_PIXEL_CORRELATION = 0.8
# Standard deviation of the grey levels below which a part is flat. Such a part shows a
# faint gradient or noise, which says nothing
_MIN_CONTRAST = 16
# Fewer pixels than this say nothing either
_MIN_PART_PIXELS = 16

# An image with no content at the limits above is compared at limits this much lower, for
# the label of a disabled button. Lower ones refuse right matches, as they see the noise
_FAINT = 0.5

# The last share of the parts of an image may differ, unless it shows a button, a row of a
# list or a card with a large icon. Those have fewer lines of text than this, and without
# the largest picture their content is lower than this many parts. An image that is nearly
# all one picture is none of them
_LINES_OF_A_PANEL = 4
_ROWS_OF_A_PANEL = 5
_PICTURE_SHARE = 0.95
_MAX_CHANGED_SHARE = 0.15

# A contour is a frame if it spans this share of the width and height of the image,
# or of the frame around it
_FRAME_SPAN = 0.6
# The edges agree if they correlate this well in every part. The measurements are in
# plan 2026-12-28-the-edge-image-search-returns-another-button-of-the-same-shape
_MIN_PART_SCORE = 0.5
# Fewer edge pixels than this say nothing
MIN_EDGE_PIXELS = 8
# Lower pieces than this are dots or strokes, not words
_MIN_WORD_HEIGHT = 8
# The edges of a neighbour or of the frame can lie this close to the image's border
_BORDER = 3
# Where the content may lie beside the place of a match, nearest first
_OFFSETS = sorted(product((-1, 0, 1), repeat=2), key=lambda d: abs(d[0]) + abs(d[1]))


def blur(gray: np.ndarray) -> np.ndarray:
    """What cv2.GaussianBlur(gray, (5, 5), 0) computes.

    That function gives other pixels from one call to the next for an image of up to
    about 40 rows, when OpenCV 4.13 runs on many threads. A button would then be
    found in one search and not in the next.
    """
    kernel = np.array([1, 4, 6, 4, 1], np.float32)
    summed = cv2.sepFilter2D(gray, cv2.CV_32F, kernel, kernel)
    return cv2.convertScaleAbs(summed, alpha=1 / 256, beta=1 / 1024)  # beta rounds halves up


def frames_of(edges: np.ndarray, width: int, height: int) -> list[np.ndarray]:
    """The outermost contours that are frames of something this large."""
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boxes = [cv2.boundingRect(contour) for contour in contours]
    return [
        contour
        for contour, (_, _, w, h) in zip(contours, boxes, strict=True)
        if w >= _FRAME_SPAN * width and h >= _FRAME_SPAN * height
    ]


def frame_size(frames: list[np.ndarray]) -> tuple[int, int]:
    """Width of the widest and height of the highest frame."""
    boxes = [cv2.boundingRect(frame) for frame in frames]
    return max(w for _, _, w, _ in boxes), max(h for _, _, _, h in boxes)


def _without_frame(edges: np.ndarray) -> tuple[np.ndarray, bool]:
    """The edges of the content, without those of the frame around it.

    A thick border has an outer and an inner contour, so the outermost contour is
    taken away until it is no frame, or until almost nothing would be left. Then that
    contour is the content, and the second value says that it is empty inside.
    """
    height, width = edges.shape
    while True:
        frames = frames_of(edges, width, height)
        if not frames:
            return edges, False
        # Drawing with thickness 3 would leave out the corners of the line
        line = cv2.drawContours(np.zeros_like(edges), frames, -1, 255)
        inside = edges.copy()
        inside[cv2.dilate(line, np.ones((3, 3), np.uint8)) > 0] = 0
        if np.count_nonzero(inside) < MIN_EDGE_PIXELS:
            return edges, True
        width, height = frame_size(frames)
        edges = inside


def _without_corners(edges: np.ndarray) -> np.ndarray:
    """The edges without the arcs of a rounded frame in the corners of the image.

    In an image cut out right at the frame only its corners give edges, so there is no
    contour that _without_frame could take away.
    """
    height, width = edges.shape
    reach = min(height, width) // 3
    _, labels, stats, _ = cv2.connectedComponentsWithStats(edges)
    x, y, w, h = stats[:, :4].T
    beside = (x < _BORDER) | (x + w > width - _BORDER)
    above = (y < _BORDER) | (y + h > height - _BORDER)
    arcs = beside & above & (w <= reach) & (h <= reach)
    arcs[0] = False  # the background
    inside = np.where(arcs[labels], 0, edges).astype(np.uint8)
    return inside if np.count_nonzero(inside) >= MIN_EDGE_PIXELS else edges


def _extent(mask: np.ndarray, by: int = 0) -> tuple[int, int, int, int]:
    """First row, last row + 1, first column, last column + 1 of the set pixels."""
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return (
        max(0, int(rows[0]) - by),
        min(mask.shape[0], int(rows[-1]) + 1 + by),
        max(0, int(columns[0]) - by),
        min(mask.shape[1], int(columns[-1]) + 1 + by),
    )


def _cuts(points: tuple[int, ...], side: int) -> list[int]:
    """Where the parts start: at the points, and between them in steps of about side."""
    cuts: list[int] = []
    for a, b in zip(points, points[1:], strict=False):
        if a < b:
            parts = max(1, round((b - a) / side))
            cuts += [a + (b - a) * i // parts for i in range(parts)]
    return cuts


def _join(edges: np.ndarray, gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Number of the piece at each pixel, and the boxes of the pieces.

    Edges with fewer than gap pixels between them are in one piece. Box 0 is the background.
    """
    joined = cv2.dilate(edges, np.ones((gap, gap), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    return labels, stats[:, :4]


def _measure_pieces(content: np.ndarray) -> tuple[int, bool]:
    """What the words, icons and pictures of the content are like.

    Returns:
        Tuple of (height of the parts to compare, whether there is more content than in a
        button, a row of a list or a card)
    """
    labels, boxes = _join(content, 5)  # letters to words, dots to an i
    _, tops, widths, heights = boxes.T
    widths, heights = widths - 4, heights - 4
    high_enough = heights >= _MIN_WORD_HEIGHT
    high_enough[0] = False
    lowest = int(min(heights[high_enough], default=content.shape[0]))

    # The parts are a little higher than the lowest word. With the height of an icon or
    # of two lines, what agrees would hide a word that does not
    side = lowest + 4

    # An icon, or a piece of a picture, is higher than a word or about as wide as high
    words = high_enough & (heights <= 1.6 * lowest) & (widths >= 1.5 * heights)
    lines, end = 0, -1
    for top, height in sorted(zip(tops[words], heights[words], strict=True)):
        lines += int(top >= end)
        end = max(end, top + height)
    if lines >= _LINES_OF_A_PANEL:
        return side, True

    top, bottom, left, right = _extent(content > 0, by=2)
    if bottom - top < _ROWS_OF_A_PANEL * side:
        return side, False
    words[0] = True
    _, pictures = _join(np.where(words[labels], 0, content).astype(np.uint8), 9)
    x, y, w, h = max(pictures[1:].tolist(), key=lambda box: box[2] * box[3], default=(0,) * 4)
    if w * h >= _PICTURE_SHARE * (bottom - top) * (right - left):
        return side, True
    beside = content.copy()
    beside[y : y + h, x : x + w] = 0
    if not beside.any():
        return side, False
    top, bottom, _, _ = _extent(beside > 0, by=2)
    return side, bottom - top >= _ROWS_OF_A_PANEL * side


def _agree(parts: np.ndarray, may_differ: float) -> bool:
    """Whether at most this share of the parts is False."""
    return bool(np.count_nonzero(~parts) <= may_differ * len(parts))


def windows_at(
    screen: np.ndarray, shape: tuple[int, ...], top: int, left: int
) -> Iterator[np.ndarray]:
    """What the screen shows at a place and one pixel beside it, as far as it is on the screen."""
    height, width = shape
    for dy, dx in _OFFSETS:
        y, x = top + dy, left + dx
        if y >= 0 and x >= 0 and y + height <= screen.shape[0] and x + width <= screen.shape[1]:
            yield screen[y : y + height, x : x + width]


class Content:
    """What is inside the frame of an image, compared part by part."""

    def __init__(self, edges: np.ndarray, hidden: np.ndarray | None = None) -> None:
        """Find the content.

        Args:
            edges: Edge map of the image, with at least MIN_EDGE_PIXELS edge pixels
            hidden: Where nothing is compared, with no edge pixels there
        """
        height, width = edges.shape
        content, self.empty = _without_frame(edges)
        content = _without_corners(content)
        frame = (edges > 0) & (content == 0)
        top, bottom, left, right = _extent(content > 0, by=2)

        # Text that only the screen has counts too, so all inside the frame is compared
        inside = np.zeros(edges.shape, bool)
        y1, y2, x1, x2 = _extent(frame) if frame.any() else (0, height, 0, width)
        inside[
            max(y1, _BORDER) : min(y2, height - _BORDER),
            max(x1, _BORDER) : min(x2, width - _BORDER),
        ] = True
        inside[cv2.dilate(frame.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = False
        inside[top:bottom, left:right] = True
        if hidden is not None:
            inside &= ~hidden
        self.inside = inside

        # The frame of an empty field or an unchecked box agrees so well that it would hide
        # what the screen shows inside it
        self._blank = np.zeros(edges.shape, bool)
        if self.empty:
            self._blank[top:bottom, left:right] = True
            self._blank[cv2.dilate(edges, np.ones((7, 7), np.uint8)) > 0] = False
            self._blank &= inside

        # The parts are narrower than high, because the O could hide that "On" is not "Off"
        side, self._is_panel = _measure_pieces(content)
        side = min(side, bottom - top, right - left)
        self.rows = _cuts((0, top, bottom, height), side)
        self._columns = _cuts((0, left, right, width), max(_MIN_WORD_HEIGHT, side * 3 // 4))
        self._edges = (edges > 0) & inside
        self._size = self._count(np.ones(edges.shape, bool))
        self._expected = self._count(self._edges)

    def _count(self, mask: np.ndarray) -> np.ndarray:
        """Number of set pixels in each part."""
        by_row = np.add.reduceat(mask, self.rows, axis=0, dtype=np.int32)
        return np.add.reduceat(by_row, self._columns, axis=1).astype(np.float64)

    def sums(self, values: np.ndarray) -> np.ndarray:
        """Sum of the values inside the frame in each part."""
        by_row = np.add.reduceat(values * self.inside, self.rows, axis=0)
        parts: np.ndarray = np.add.reduceat(by_row, self._columns, axis=1)
        return parts

    @property
    def changeable_share(self) -> float:
        """Share of the parts that may differ, as what a panel shows changes."""
        return _MAX_CHANGED_SHARE if self._is_panel else 0.0

    def is_at(self, edges: np.ndarray, top: int, left: int, may_differ: float = 0.0) -> bool:
        """Whether the content is at this place of the screen, or one pixel beside it.

        The frame decides the place of a match, and the label can lie one pixel off:
        in a pressed button, or where the screen rounds the centre differently.

        Args:
            edges: Edge map of the screen
            top: Row of the image on the screen
            left: Column of the image on the screen
            may_differ: Share of the parts that need not agree
        """
        for seen in windows_at(edges, self._edges.shape, top, left):
            if np.count_nonzero(seen[self._blank]) >= MIN_EDGE_PIXELS:
                continue
            if _agree(self._part_scores(seen) >= _MIN_PART_SCORE, may_differ):
                return True
        return False

    def _part_scores(self, edges: np.ndarray) -> np.ndarray:
        """Correlation of the edges in each part that has some."""
        seen = (edges > 0) & self.inside
        n, a, b = self._size, self._expected, self._count(seen)
        both = self._count(seen & self._edges)
        # What cv2.TM_CCOEFF_NORMED computes, for pixels that are 0 or 1
        spread = np.sqrt((a - a * a / n) * (b - b * b / n))
        score = np.divide(both - a * b / n, spread, out=np.zeros_like(n), where=spread > 0)
        score[(both == a) & (both == b)] = 1.0  # also where a part is all edges
        counts = (a >= MIN_EDGE_PIXELS) | (b >= MIN_EDGE_PIXELS)
        scores: np.ndarray = score[counts]
        return scores


def _to_gray(image: np.ndarray) -> np.ndarray:
    """The image in 8-bit grey."""
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 3:
        if image.shape[2] == 1:
            return image[:, :, 0]
        return cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    return image


def _is_edge_map(gray: np.ndarray) -> bool:
    """Whether the image has only black and white pixels, as FindOptions.edge_detection makes."""
    return bool(np.all((gray == 0) | (gray == 255)))


def _edges_of(gray: np.ndarray, limits: float) -> np.ndarray:
    return cv2.Canny(blur(gray), CANNY_LOW * limits, CANNY_HIGH * limits)


class _Screen:
    """The searched area. Its edges are only computed if a match needs them."""

    def __init__(self, image: np.ndarray) -> None:
        self._image = image
        self._edges: dict[float, np.ndarray] = {}

    @cached_property
    def gray(self) -> np.ndarray:
        return _to_gray(self._image)

    def edges(self, limits: float) -> np.ndarray:
        """The edges at this share of the normal limits."""
        if limits not in self._edges:
            self._edges[limits] = _edges_of(self.gray, limits)
        return self._edges[limits]

    @cached_property
    def is_edge_map(self) -> bool:
        return _is_edge_map(self.gray)


class _SearchedImage:
    """An image that is searched for, in the size and colours that are compared."""

    def __init__(self, image: np.ndarray, mask: np.ndarray | None, screen: _Screen) -> None:
        self._screen = screen
        gray = _to_gray(image)
        # The edges of edges would be double lines
        self._edges_only = _is_edge_map(gray) and screen.is_edge_map
        hidden = None
        if mask is not None:
            # What is hidden shows in the edges of the pixels near it
            hides = (mask < mask.max() / 2).astype(np.uint8)
            hidden = cv2.dilate(hides, np.ones((7, 7), np.uint8)) > 0
        self._limits = 1.0
        self._content = self._content_of(
            gray.copy() if self._edges_only else _edges_of(gray, 1.0), hidden
        )
        if not self._edges_only and (self._content is None or self._content.empty):
            faint = self._content_of(_edges_of(gray, _FAINT), hidden)
            if faint is not None and not faint.empty:
                self._content, self._limits = faint, _FAINT
        if self._content is None:
            return
        self._pixels = gray.astype(np.float64)
        self._size = self._content.sums(np.ones_like(self._pixels))
        self._mean, self._spread = self._mean_and_spread(self._content, self._pixels)

    @staticmethod
    def _content_of(edges: np.ndarray, hidden: np.ndarray | None) -> Content | None:
        """The content that these edges show, or None if there are almost none."""
        if hidden is not None:
            edges[hidden] = 0
        return Content(edges, hidden) if np.count_nonzero(edges) >= MIN_EDGE_PIXELS else None

    def _mean_and_spread(
        self, content: Content, pixels: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of each part."""
        size = np.maximum(self._size, 1)
        mean = content.sums(pixels) / size
        variance = content.sums(pixels * pixels) / size - mean * mean
        return mean, np.sqrt(variance.clip(0))

    def is_at(self, top: int, left: int) -> bool:
        """Whether the content is at this place. True if the image has none to compare."""
        content = self._content
        if content is None:
            return True
        may_differ = content.changeable_share
        if self._edges_only:
            return content.is_at(self._screen.gray, top, left, may_differ)
        return self._pixels_agree(content, self._screen.gray, top, left, may_differ) or (
            content.is_at(self._screen.edges(self._limits), top, left, may_differ)
        )

    def _pixels_agree(
        self, content: Content, gray: np.ndarray, top: int, left: int, may_differ: float
    ) -> bool:
        height, width = self._pixels.shape
        seen = gray[top : top + height, left : left + width].astype(np.float64)
        mean, spread = self._mean_and_spread(content, seen)
        together = content.sums(self._pixels * seen) / np.maximum(self._size, 1)
        scale = self._spread * spread
        correlation = np.divide(
            np.abs(together - self._mean * mean),
            scale,
            out=np.zeros_like(scale),
            where=scale > 1e-9,
        )
        counts = np.maximum(self._spread, spread) >= _MIN_CONTRAST * self._limits
        counts &= self._size >= _MIN_PART_PIXELS
        return _agree(correlation[counts] >= _MIN_PIXEL_CORRELATION, may_differ)


class ContentCheck:
    """Refuses the matches of one pixel search that show other content than the image.

    An image with almost no edges has no content to compare, and none of its matches is
    refused. Something drawn over the button on the screen, such as a mouse pointer, can
    refuse the right match.
    """

    def __init__(self, screen: np.ndarray) -> None:
        """Start a search.

        Args:
            screen: The searched area, BGR or grey, as it is compared
        """
        self._screen = _Screen(screen)
        self._start()

    def again(self) -> "ContentCheck":
        """A new search of the same area, which does not compute its edges again."""
        check = copy(self)
        check._start()
        return check

    def _start(self) -> None:
        self._images: list[tuple[np.ndarray, np.ndarray | None]] = []
        self._contents: dict[int, _SearchedImage] = {}
        self._answers: dict[tuple[int, int, int], bool] = {}
        self.refused: list[BestPosition] = []

    def add_image(self, image: np.ndarray, mask: np.ndarray | None = None) -> int:
        """Add an image of the search.

        Args:
            image: The image as it is compared, so scaled or rotated
            mask: 0 where a pixel of the image is hidden, or None if none is

        Returns:
            Its map_index in the positions given to accepts
        """
        self._images.append((image, mask))
        return len(self._images) - 1

    def accepts(self, position: BestPosition) -> bool:
        """Whether the screen shows the content of the image at this position."""
        index, left, top, _ = position
        key = (index, left, top)
        if key not in self._answers:
            if index not in self._contents:
                self._contents[index] = _SearchedImage(*self._images[index], self._screen)
            self._answers[key] = self._contents[index].is_at(top, left)
            if not self._answers[key]:
                self.refused.append(position)
        return self._answers[key]

    def find(
        self,
        maps: Sequence[ScoreMap],
        threshold: float,
        overlaps: OverlapRule,
        limit: int = MAX_MATCHES,
    ) -> tuple[list[BestPosition], bool]:
        """What find_best_positions returns, without the matches that are refused.

        The maps are those of the images that were added, in the same order.
        """
        positions, limit_reached = find_best_positions(
            maps, threshold, overlaps, limit, self.accepts
        )
        self._log(limit_reached and len(positions) < limit)
        return positions, limit_reached

    def find_best(
        self,
        scores: np.ndarray,
        image: np.ndarray,
        threshold: float,
        mask: np.ndarray | None = None,
    ) -> BestPosition | None:
        """The best match of one image at or above the threshold that is not refused.

        Args:
            scores: How well the image matches by row and column, higher is better
            image: The image as it is compared, so scaled or rotated
            threshold: Minimum score
            mask: 0 where a pixel of the image is hidden, or None if none is
        """
        index = self.add_image(image, mask)
        # Most searches end here, and sorting the scores of a whole screen takes longer
        _, score, _, (left, top) = cv2.minMaxLoc(scores)
        if not score >= threshold:
            return None
        best = BestPosition(index, left, top, float(score))
        if self.accepts(best):
            return best

        height, width = image.shape[:2]
        positions, limit_reached = find_best_positions(
            [ScoreMap(scores, width, height)],
            threshold,
            centres_within_half,
            1,
            lambda position: self.accepts(position._replace(map_index=index)),
        )
        self._log(limit_reached and not positions)
        return positions[0]._replace(map_index=index) if positions else None

    def _log(self, gave_up: bool) -> None:
        if self.refused:
            logger.debug("%d matches show other content than the image", len(self.refused))
        if gave_up:
            logger.warning(
                "The search stopped with more matches to check, after %d that show other "
                "content than the image",
                len(self.refused),
            )
