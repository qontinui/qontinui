"""Edge-aware template matching detection backend.

Converts both needle and haystack to Canny edge maps before running
cv2.matchTemplate. This makes matching invariant to color/theme changes
(dark/light mode, hover states, disabled opacity) while preserving
structural shape.

The outline of a button is mostly its frame, which it shares with the other
buttons of a toolbar. So each match is compared once more inside the frame,
part by part, and the worst part counts. A small box and a short label have too few
edges for that, so what is inside is also compared by its grey values, in a way that
allows for other colours. Together that refuses most other labels and boxes in another
state, but not all: some labels differ only in a small or similar character ("Item 3"
and "Item 8", sometimes "Text" and "Test"), labels beside an icon with colours of its
own are compared less closely, a small box with a thick border hides its tick, and a
large dot can look like the face of its radio button. Short words in narrow or bold
fonts, such as "On" and "Off", can look alike too. The state of a box counts only if the
box fills most of the image: not with a wide margin or with its label beside it.

Slots into the cascade between raw template matching (~20ms) and
feature matching (~100ms) at ~40ms estimated cost.
"""

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from typing import Any

import cv2
import numpy as np

from ...util.common.best_positions import ScoreMap, centres_within_half, find_best_positions
from .base import DetectionBackend, DetectionResult

logger = logging.getLogger(__name__)

# Default Canny thresholds (matching EdgeDetector defaults)
_DEFAULT_CANNY_LOW = 50
_DEFAULT_CANNY_HIGH = 150

# A contour is a frame if it spans this share of the width and height of the image,
# or of the frame around it
_FRAME_SPAN = 0.6
# A match is refused if any part of its content agrees less than this. The measurements
# are in plan 2026-12-28-the-edge-image-search-returns-another-button-of-the-same-shape
_MIN_PART_SCORE = 0.5
# Fewer edge pixels than this say nothing
_MIN_EDGE_PIXELS = 8
# Lower pieces than this are dots or strokes, not words
_MIN_WORD_HEIGHT = 8
# The edges of a neighbour or of the frame can lie this close to the image's border
_BORDER = 3
# Where the content may lie beside the place of a match, nearest first
_OFFSETS = sorted(product((-1, 0, 1), repeat=2), key=lambda d: abs(d[0]) + abs(d[1]))

# How the grey values inside the frame are compared. The measurements are in plan
# 2026-12-30-the-edge-image-search-tells-small-box-states-and-short-labels-apart
#
# The border of a box looks different in each theme, and this share of the box from its
# edge on leaves it out
_BORDER_SHARE = 0.24
# A dot can fill all that is left. Then it differs from what is around it, at this depth
_AROUND = (0.15, 0.2)
# by more than the second value (in grey levels), and an empty box by less than the first
_CONTRASTS = (4, 20)
# The values of the image must explain this share of the variance on the screen, or the
# reverse
_MIN_EXPLAINED = 0.6
# In a label, each piece about as wide as a letter must correlate this much
_MIN_LETTER_SCORE = 0.65
_LETTER_WIDTH = 7
# A piece that varies less than this share of the whole label is a gap between words
_GAP_SHARE = 0.3
# A narrower middle is that of a box, not a label
_MIN_LABEL_WIDTH = 12
# Text can start at a fraction of a pixel, so it is compared half a pixel beside its
# place too
_SHIFTS = (0.0, 0.5, -0.5)
# A Gaussian of half a pixel
_SOFTEN = np.array([0.1065, 0.7870, 0.1065])
# Values this close are the same colour, and fewer pixels than this do not count
_SAME_COLOUR = 14
_FEW_PIXELS = 4
# The smoothed edges of letters make up at most this share of the plain pixels
_MAX_BLEND_SHARE = 0.2
# Pixels that vary less than this (standard deviation) show nothing
_FLAT = 2.0
# Nor do two that vary less than this share of the whole image, apart from an even slope:
# that is the rim of the frame, or of a dot that fills the middle
_FAINT_SHARE = 0.1


def _to_gray(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3 and image.shape[2] >= 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image if len(image.shape) == 2 else image[:, :, 0]  # the second is transparency


def _blur(gray: np.ndarray) -> np.ndarray:
    """What cv2.GaussianBlur(gray, (5, 5), 0) computes.

    That function gives other pixels from one call to the next for an image of up to
    about 40 rows, when OpenCV 4.13 runs on many threads. A button would then be
    found in one search and not in the next.
    """
    kernel = np.array([1, 4, 6, 4, 1], np.float32)
    summed = cv2.sepFilter2D(gray, cv2.CV_32F, kernel, kernel)
    return cv2.convertScaleAbs(summed, alpha=1 / 256, beta=1 / 1024)  # beta rounds halves up


def _frames(edges: np.ndarray, width: int, height: int) -> list[np.ndarray]:
    """The outermost contours that are frames of something this large."""
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boxes = [cv2.boundingRect(contour) for contour in contours]
    return [
        contour
        for contour, (_, _, w, h) in zip(contours, boxes, strict=True)
        if w >= _FRAME_SPAN * width and h >= _FRAME_SPAN * height
    ]


def _size_of(frames: list[np.ndarray]) -> tuple[int, int]:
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
        frames = _frames(edges, width, height)
        if not frames:
            return edges, False
        # Drawing with thickness 3 would leave out the corners of the line
        line = cv2.drawContours(np.zeros_like(edges), frames, -1, 255)
        inside = edges.copy()
        inside[cv2.dilate(line, np.ones((3, 3), np.uint8)) > 0] = 0
        if np.count_nonzero(inside) < _MIN_EDGE_PIXELS:
            return edges, True
        width, height = _size_of(frames)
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
    return inside if np.count_nonzero(inside) >= _MIN_EDGE_PIXELS else edges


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


def _depths(edges: np.ndarray) -> tuple[np.ndarray, bool]:
    """How far inside the outermost frame each pixel is, as a share of the frame's shorter side.

    If there is no frame, or only pieces of one, the image itself is the frame, and the
    second value is False.
    """
    height, width = edges.shape
    filled = np.zeros((height + 2, width + 2), np.uint8)  # outside the image is outside
    if frames := _frames(edges, width, height):
        # A frame with a gap has a contour that encloses only its own line
        hulls = [cv2.convexHull(frame) for frame in frames]
        cv2.drawContours(filled, hulls, -1, 1, cv2.FILLED, offset=(1, 1))
        depths = cv2.distanceTransform(filled, cv2.DIST_L2, 5)[1:-1, 1:-1] / min(_size_of(frames))
        if (depths > _BORDER_SHARE).any():
            return depths, True
    filled[1:-1, 1:-1] = 1
    return cv2.distanceTransform(filled, cv2.DIST_L2, 5)[1:-1, 1:-1] / min(width, height), False


def _slopes(where: np.ndarray) -> np.ndarray:
    """What changes evenly from one side of these pixels to another, as orthogonal rows."""
    places = np.argwhere(where).astype(np.float64)
    places -= places.mean(axis=0)
    sizes, directions = np.linalg.eigh(places.T @ places)
    runs = sizes > 1e-6  # not along a side that is one pixel long
    return np.asarray((places @ directions[:, runs] / np.sqrt(sizes[runs])).T)


def _has_two_colours(pixels: np.ndarray, where: np.ndarray, has_frame: bool) -> bool:
    """Whether there is only something of one colour, such as text, on a plain face.

    The smoothed edges of letters have other colours. But each channel of those lies
    between the two colours, and no two by two pixels are the same.
    """
    pixels = pixels.reshape(*pixels.shape[:2], -1)
    block = np.ones((2, 2), np.uint8)
    spread = [
        cv2.dilate(channel, block, anchor=(0, 0)) - cv2.erode(channel, block, anchor=(0, 0))
        for channel in cv2.split(pixels)
    ]
    plain = pixels[(np.max(spread, axis=0) <= 6) & where].astype(np.int16)
    if len(plain) < _FEW_PIXELS:
        return False
    face = np.median(plain, axis=0)
    beside = pixels[where] - face
    mark = beside[np.abs(beside).max(axis=1).argmax()]  # what differs most from the face
    low, high = np.minimum(mark, 0) - _SAME_COLOUR, np.maximum(mark, 0) + _SAME_COLOUR
    if np.count_nonzero(((beside < low) | (beside > high)).any(axis=1)) >= _FEW_PIXELS:
        return False
    others = plain[np.abs(plain - face).max(axis=1) > _SAME_COLOUR]
    # Those of a smoothed edge are mixed from the two
    share = np.clip(((others - face) @ mark) / max(float(mark @ mark), 1.0), 0, 1)
    mixed = face + share[:, None] * mark
    if np.count_nonzero(np.abs(others - mixed).max(axis=1) > _SAME_COLOUR) >= _FEW_PIXELS:
        return False
    # The third colour can lie between the other two, as a blue face does between white and black
    third = np.abs(others - face - mark).max(axis=1) > _SAME_COLOUR
    # Without a frame the image can be a small box on a large background
    most = _MAX_BLEND_SHARE * len(plain) if has_frame else 0
    return bool(np.count_nonzero(third) <= most)


def _moved(gray: np.ndarray, shift: float) -> np.ndarray:
    """The image moved to the right by up to half a pixel."""
    if shift == 0:
        return gray
    # sepFilter2D weighs the pixel on the left with the first value
    kernel = np.array([max(shift, 0), 1 - abs(shift), max(-shift, 0)])
    return cv2.sepFilter2D(gray, cv2.CV_64F, kernel, np.ones(1), borderType=cv2.BORDER_REPLICATE)


def _lowest_height(content: np.ndarray) -> int:
    """Height of the lowest word or icon, or of the whole image if there is none."""
    joined = cv2.dilate(content, np.ones((5, 5), np.uint8))  # letters to words, dots to an i
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    heights = stats[1:, cv2.CC_STAT_HEIGHT] - 4
    return int(min(heights[heights >= _MIN_WORD_HEIGHT], default=content.shape[0]))


def _windows(
    screen: np.ndarray, shape: tuple[int, ...], top: int, left: int
) -> Iterator[np.ndarray]:
    """What the screen shows at a place and one pixel beside it, as far as it is on the screen."""
    height, width = shape
    for dy, dx in _OFFSETS:
        y, x = top + dy, left + dx
        if y >= 0 and x >= 0 and y + height <= screen.shape[0] and x + width <= screen.shape[1]:
            yield screen[y : y + height, x : x + width]


class _Content:
    """What is inside the frame of an image, compared part by part."""

    def __init__(self, edges: np.ndarray) -> None:
        height, width = edges.shape
        content, empty = _without_frame(edges)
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
        self._inside = inside

        # The frame of an empty field or an unchecked box agrees so well that it would hide
        # what the screen shows inside it
        self._blank = np.zeros(edges.shape, bool)
        if empty:
            self._blank[top:bottom, left:right] = True
            self._blank[cv2.dilate(edges, np.ones((7, 7), np.uint8)) > 0] = False

        # The parts are a little higher than the lowest word. With the height of an icon or
        # of two lines, what agrees would hide a word that does not. They are narrower than
        # high, because the O could hide that "On" is not "Off"
        side = min(_lowest_height(content) + 4, bottom - top, right - left)
        self.rows = _cuts((0, top, bottom, height), side)
        self._columns = _cuts((0, left, right, width), max(_MIN_WORD_HEIGHT, side * 3 // 4))
        self._edges = (edges > 0) & inside
        self._size = self._count(np.ones(edges.shape, bool))
        self._expected = self._count(self._edges)

    def _count(self, mask: np.ndarray) -> np.ndarray:
        """Number of set pixels in each part."""
        by_row = np.add.reduceat(mask, self.rows, axis=0, dtype=np.int32)
        return np.add.reduceat(by_row, self._columns, axis=1).astype(np.float64)

    def is_at(self, edges: np.ndarray, top: int, left: int) -> bool:
        """Whether the content is at this place of the screen, or one pixel beside it.

        The frame decides the place of a match, and the label can lie one pixel off:
        in a pressed button, or where the screen rounds the centre differently.
        """
        return any(
            self._worst_part(seen) >= _MIN_PART_SCORE
            for seen in _windows(edges, self._edges.shape, top, left)
        )

    def _worst_part(self, edges: np.ndarray) -> float:
        """Correlation of the edges in the part where it is lowest."""
        if np.count_nonzero(edges[self._blank]) >= _MIN_EDGE_PIXELS:
            return 0.0
        seen = (edges > 0) & self._inside
        n, a, b = self._size, self._expected, self._count(seen)
        both = self._count(seen & self._edges)
        # What cv2.TM_CCOEFF_NORMED computes, for pixels that are 0 or 1
        spread = np.sqrt((a - a * a / n) * (b - b * b / n))
        score = np.divide(both - a * b / n, spread, out=np.zeros_like(n), where=spread > 0)
        score[(both == a) & (both == b)] = 1.0  # also where a part is all edges
        counts = (a >= _MIN_EDGE_PIXELS) | (b >= _MIN_EDGE_PIXELS)
        return float(score[counts].min()) if counts.any() else 1.0


@dataclass
class _Measured:
    """Grey values, and how much they vary (standard deviation)."""

    gray: np.ndarray
    inside: np.ndarray  # those in the middle
    mean: float  # of those in the middle, as is the spread
    spread: float
    # The softened values in the middle, and their sum and variance in each piece,
    # once they are needed
    letters: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def _explained(a: np.ndarray, b: _Measured) -> float:
    """The share of the variance of b that a function of the values of a explains."""
    low, high, _, _ = cv2.minMaxLoc(a)
    index = ((a - low) * (7.999 / (high - low))).astype(np.intp)
    count, total = np.bincount(index), np.bincount(index, b.inside - b.mean)
    between = (total * total / np.maximum(count, 1)).sum()
    return float(between / (len(a) * b.spread**2))


class _Shades:
    """The grey values well inside the frame of an image, whatever its colours are.

    In another theme each grey value becomes another one, but the same one everywhere.
    Edges say less: a tick has few in a small box, and "On" and "Off" have similar ones.
    """

    def __init__(self, pixels: np.ndarray, edges: np.ndarray, rows: list[int]) -> None:
        depths, self._has_frame = _depths(edges)
        self._where = depths > _BORDER_SHARE
        # Without a frame the border can lie at any depth
        self._around = (depths > _AROUND[0]) & (depths <= _AROUND[1]) & self._has_frame
        self._mask = self._where.astype(np.uint8)
        self._size = int(np.count_nonzero(self._where))
        self._rows = rows
        self._slopes = _slopes(self._where)
        width = int(np.count_nonzero(self._where.any(axis=0)))
        height = int(np.count_nonzero(self._where.any(axis=1)))
        self._is_label = width >= _MIN_LABEL_WIDTH and _has_two_colours(
            pixels, self._where, self._has_frame
        )
        # A wide frame can hold an icon beside a label. Without a frame, a border and what is
        # outside of it are in the middle too
        self._can_be_mixed = not self._has_frame or width >= 2 * height
        # Pieces that are as wide as a letter and a row high
        sizes = self._pieces(self._where.astype(np.float64))
        self._counts = sizes >= 12
        self._sizes = sizes[self._counts]
        gray = _to_gray(pixels)
        self._expected = [self._measured(_moved(gray, -shift / 2)) for shift in _SHIFTS]
        self._expected_pattern, self._is_faint = self._pattern(self._expected[0])
        self._expected_contrast = self._contrast(self._expected[0])

    def are_at(self, screen: np.ndarray, top: int, left: int) -> bool:
        """Whether the screen has them at this place, or up to a pixel and a half beside it."""
        height, width = self._where.shape
        here = screen[top : top + height, left : left + width]
        shade = self._measured(_to_gray(here))
        pattern, is_faint = self._pattern(shade)
        if self._is_faint and is_faint:
            low, high = sorted((self._expected_contrast, self._contrast(shade)))
            return low >= _CONTRASTS[0] or high <= _CONTRASTS[1]
        # If one of them is empty, the frame could look like a mark a pixel beside the place
        if min(self._expected_pattern, pattern) < _FLAT / 2:
            return self._are_in(here)
        if any(self._are_in(seen) for seen in _windows(screen, self._where.shape, top, left)):
            return True
        # The grey values of many colours do not follow each other from one theme to another
        return self._can_be_mixed and not _has_two_colours(here, self._where, self._has_frame)

    def _are_in(self, pixels: np.ndarray) -> bool:
        gray = _to_gray(pixels)
        has_other_letters = False
        # Both are moved by half of the shift, so that it blurs both alike
        for expected, shift in zip(self._expected, _SHIFTS, strict=True):
            seen = self._measured(_moved(gray, shift / 2))
            if not self._agree(expected, seen):
                continue
            if not self._is_label or self._worst_letter(expected, seen) >= _MIN_LETTER_SCORE:
                return True
            has_other_letters = True
        # Letters cannot be told from an icon that keeps its colours in every theme
        return has_other_letters and not _has_two_colours(pixels, self._where, self._has_frame)

    def _measured(self, gray: np.ndarray) -> _Measured:
        inside = gray[self._where]
        mean, spread = cv2.meanStdDev(inside)
        return _Measured(gray, inside, float(mean[0, 0]), float(spread[0, 0]))

    def _pattern(self, shade: _Measured) -> tuple[float, bool]:
        """How much they vary apart from an even slope, and whether that is almost nothing.

        A face can be a little darker at the bottom, and flat in another theme.
        """
        slope = np.einsum("ij,j", self._slopes, shade.inside - shade.mean)
        even = float(np.einsum("i,i", slope, slope)) / self._size
        pattern = max(0.0, shade.spread**2 - even) ** 0.5
        _, whole = cv2.meanStdDev(shade.gray)
        return pattern, pattern < max(_FLAT, _FAINT_SHARE * float(whole[0, 0]))

    def _contrast(self, shade: _Measured) -> float:
        """How much the middle differs from what is around it."""
        if not self._around.any():
            return 0.0
        return abs(float(cv2.mean(shade.gray, self._around.view(np.uint8))[0]) - shade.mean)

    def _agree(self, expected: _Measured, seen: _Measured) -> bool:
        if min(expected.spread, seen.spread) < _FLAT:
            return False
        return (
            _explained(expected.inside, seen) >= _MIN_EXPLAINED
            or _explained(seen.inside, expected) >= _MIN_EXPLAINED
        )

    def _pieces(self, values: np.ndarray) -> np.ndarray:
        """Sums over the pieces, which overlap."""
        by_row = np.add.reduceat(values, self._rows, axis=0)
        sums = np.zeros((by_row.shape[0], by_row.shape[1] + 1))
        np.cumsum(by_row, axis=1, out=sums[:, 1:])
        return sums[:, _LETTER_WIDTH:] - sums[:, :-_LETTER_WIDTH]

    def _letters(self, shade: _Measured) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if shade.letters is not None:
            return shade.letters
        # Letters are drawn a little differently at each fraction of a pixel
        soft = cv2.sepFilter2D(shade.gray, cv2.CV_64F, _SOFTEN, _SOFTEN)
        values = (soft - shade.mean) * self._mask
        sums = self._pieces(values)[self._counts]
        squares = self._pieces(values * values)[self._counts]
        variance = squares / self._sizes - (sums / self._sizes) ** 2
        shade.letters = values, sums, variance
        return shade.letters

    def _worst_letter(self, expected: _Measured, seen: _Measured) -> float:
        """Lowest correlation of the pieces."""
        a, sum_a, var_a = self._letters(expected)
        b, sum_b, var_b = self._letters(seen)
        shows = (var_a >= max(_FLAT, _GAP_SHARE * expected.spread) ** 2) | (
            var_b >= max(_FLAT, _GAP_SHARE * seen.spread) ** 2
        )
        if not shows.any():
            return 1.0
        both = self._pieces(a * b)[self._counts] / self._sizes
        both -= sum_a * sum_b / self._sizes**2
        # Its sign says only whether one of them is light on dark
        return float((np.abs(both) / np.sqrt(np.maximum(var_a * var_b, 1)))[shows].min())


class EdgeTemplateMatchBackend(DetectionBackend):
    """Detection backend using edge-map template matching.

    Extracts Canny edges from both needle and haystack, then runs
    ``cv2.matchTemplate`` on the edge maps. More robust to theme
    and color changes than pixel-based template matching.

    ``min_confidence`` applies to the whole image, frame included. A match must also
    have the content of the image inside the frame, whatever ``min_confidence`` is;
    the confidence of a result does not say how well that agreed. Something drawn
    over the button on the screen, such as a mouse pointer, can refuse it too. So can
    strong noise in an empty box, an icon that has the colour of the button in only one
    of the two themes, and a changed neighbour in the image's margin: cut the image out
    close to the button.

    Args:
        canny_low: Canny edge detection low threshold.
        canny_high: Canny edge detection high threshold.
        min_confidence: Default minimum confidence threshold.
    """

    def __init__(
        self,
        canny_low: int = _DEFAULT_CANNY_LOW,
        canny_high: int = _DEFAULT_CANNY_HIGH,
        min_confidence: float = 0.7,
        enabled: bool = True,
    ) -> None:
        self._canny_low = canny_low
        self._canny_high = canny_high
        self._min_confidence = min_confidence
        self._enabled = enabled

    def is_available(self) -> bool:
        """Disabled when ``edge_template_enabled`` config is False."""
        return self._enabled

    def _to_edges(self, image: np.ndarray) -> np.ndarray:
        """Convert image to Canny edge map.

        Args:
            image: BGR or grayscale numpy array.

        Returns:
            Single-channel edge map (uint8).
        """
        gray = _to_gray(image)
        if gray.dtype != np.uint8:
            raise TypeError(f"EdgeTemplateMatchBackend cannot search {gray.dtype} pixels")

        blurred = _blur(gray)
        return cv2.Canny(blurred, self._canny_low, self._canny_high)

    def _extract_image(self, obj: Any) -> np.ndarray | None:
        """Extract a numpy array from a Pattern, PIL Image, or raw ndarray."""
        if isinstance(obj, np.ndarray):
            return obj

        # Handle Pattern objects (pixel_data attribute)
        if hasattr(obj, "pixel_data") and obj.pixel_data is not None:
            data = obj.pixel_data
            if isinstance(data, np.ndarray):
                return data

        # Handle PIL Images
        try:
            from PIL import Image as PILImage

            if isinstance(obj, PILImage.Image):
                arr = np.array(obj)
                if len(arr.shape) == 3 and arr.shape[2] >= 3:
                    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                return arr
        except ImportError:
            pass

        return None

    def find(
        self, needle: Any, haystack: Any, config: dict[str, Any]
    ) -> list[DetectionResult]:
        """Find needle in haystack using edge-map template matching.

        Args:
            needle: Pattern object, numpy array, or PIL Image of the template.
            haystack: Screenshot as numpy array or PIL Image.
            config: Keys used: ``min_confidence``, ``search_region``.

        Returns:
            List of DetectionResult sorted by confidence.
        """
        needle_img = self._extract_image(needle)
        haystack_img = self._extract_image(haystack)

        if haystack_img is None:
            raise TypeError(
                f"EdgeTemplateMatchBackend cannot search a {type(haystack).__name__}"
            )
        if needle_img is None:
            return []

        min_confidence = config.get("min_confidence", self._min_confidence)
        search_region = config.get("search_region")

        # Crop to search region if specified
        offset_x, offset_y = 0, 0
        if search_region is not None:
            rx, ry, rw, rh = search_region
            haystack_img = haystack_img[ry : ry + rh, rx : rx + rw]
            offset_x, offset_y = rx, ry

        # Convert to edge maps
        needle_edges = self._to_edges(needle_img)
        haystack_edges = self._to_edges(haystack_img)

        th, tw = needle_edges.shape[:2]

        # Template must fit in search area
        if th > haystack_edges.shape[0] or tw > haystack_edges.shape[1]:
            return []

        # Minimum edge density check — skip if template has no meaningful edges
        edge_density = np.count_nonzero(needle_edges) / max(needle_edges.size, 1)
        if edge_density < 0.01:
            logger.debug(
                "EdgeTemplateMatchBackend: template has too few edges (%.3f), skipping",
                edge_density,
            )
            return []

        # Run template matching on edge maps
        result = cv2.matchTemplate(haystack_edges, needle_edges, cv2.TM_CCOEFF_NORMED)

        positions, limit_reached = find_best_positions(
            [ScoreMap(result, tw, th)], min_confidence, centres_within_half
        )
        if not positions:
            return []

        content = _Content(needle_edges)
        shades = _Shades(needle_img, needle_edges, content.rows)
        matches = [
            p
            for p in positions
            if content.is_at(haystack_edges, p.top, p.left)
            and shades.are_at(haystack_img, p.top, p.left)
        ]
        if len(matches) < len(positions):
            logger.debug(
                "EdgeTemplateMatchBackend: %d of %d matches have other content than the image",
                len(positions) - len(matches),
                len(positions),
            )
        metadata: dict[str, Any] = {"matching_mode": "edge"}
        if limit_reached:
            metadata["limit_reached"] = True
            if not matches:
                logger.warning(
                    "EdgeTemplateMatchBackend: more matches than were checked, "
                    "and none has the content of the image"
                )

        return [
            DetectionResult(
                x=p.left + offset_x,
                y=p.top + offset_y,
                width=tw,
                height=th,
                confidence=p.score,
                backend_name=self.name,
                metadata=dict(metadata),
            )
            for p in matches
        ]

    def supports(self, needle_type: str) -> bool:
        return needle_type == "template"

    def estimated_cost_ms(self) -> float:
        return 40.0

    @property
    def name(self) -> str:
        return "edge_template"
