"""Edge-aware template matching detection backend.

Converts both needle and haystack to Canny edge maps before running
cv2.matchTemplate. This makes matching invariant to color/theme changes
(dark/light mode, hover states, disabled opacity) while preserving
structural shape.

The outline of a button is mostly its frame, which it shares with the other
buttons of a toolbar. So each match is compared once more inside the frame,
part by part, and the worst part counts. That refuses most other labels, but not
all: some differ only in a small or similar character ("Item 3" and "Item 8"), some
short ones look alike in some fonts ("On" and "Off", "Edit" and "Exit"), and faint
text has no edges. In the same way it refuses most, but not all, boxes that are
checked instead of unchecked; small and round ones are the hardest.

Slots into the cascade between raw template matching (~20ms) and
feature matching (~100ms) at ~40ms estimated cost.
"""

import logging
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


def _blur(gray: np.ndarray) -> np.ndarray:
    """What cv2.GaussianBlur(gray, (5, 5), 0) computes.

    That function gives other pixels from one call to the next for an image of up to
    about 40 rows, when OpenCV 4.13 runs on many threads. A button would then be
    found in one search and not in the next.
    """
    kernel = np.array([1, 4, 6, 4, 1], np.float32)
    summed = cv2.sepFilter2D(gray, cv2.CV_32F, kernel, kernel)
    return cv2.convertScaleAbs(summed, alpha=1 / 256, beta=1 / 1024)  # beta rounds halves up


def _without_frame(edges: np.ndarray) -> tuple[np.ndarray, bool]:
    """The edges of the content, without those of the frame around it.

    A thick border has an outer and an inner contour, so the outermost contour is
    taken away until it is no frame, or until almost nothing would be left. Then that
    contour is the content, and the second value says that it is empty inside.
    """
    height, width = edges.shape
    while True:
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        frames, sizes = [], []
        for contour in contours:
            _, _, w, h = cv2.boundingRect(contour)
            if w >= _FRAME_SPAN * width and h >= _FRAME_SPAN * height:
                frames.append(contour)
                sizes.append((w, h))
        if not frames:
            return edges, False
        # Drawing with thickness 3 would leave out the corners of the line
        line = cv2.drawContours(np.zeros_like(edges), frames, -1, 255)
        inside = edges.copy()
        inside[cv2.dilate(line, np.ones((3, 3), np.uint8)) > 0] = 0
        if np.count_nonzero(inside) < _MIN_EDGE_PIXELS:
            return edges, True
        width, height = max(w for w, _ in sizes), max(h for _, h in sizes)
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


def _lowest_height(content: np.ndarray) -> int:
    """Height of the lowest word or icon, or of the whole image if there is none."""
    joined = cv2.dilate(content, np.ones((5, 5), np.uint8))  # letters to words, dots to an i
    _, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    heights = stats[1:, cv2.CC_STAT_HEIGHT] - 4
    return int(min(heights[heights >= _MIN_WORD_HEIGHT], default=content.shape[0]))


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
        self._rows = _cuts((0, top, bottom, height), side)
        self._columns = _cuts((0, left, right, width), max(_MIN_WORD_HEIGHT, side * 3 // 4))
        self._edges = (edges > 0) & inside
        self._size = self._count(np.ones(edges.shape, bool))
        self._expected = self._count(self._edges)

    def _count(self, mask: np.ndarray) -> np.ndarray:
        """Number of set pixels in each part."""
        by_row = np.add.reduceat(mask, self._rows, axis=0, dtype=np.int32)
        return np.add.reduceat(by_row, self._columns, axis=1).astype(np.float64)

    def is_at(self, edges: np.ndarray, top: int, left: int) -> bool:
        """Whether the content is at this place of the screen, or one pixel beside it.

        The frame decides the place of a match, and the label can lie one pixel off:
        in a pressed button, or where the screen rounds the centre differently.
        """
        height, width = self._edges.shape
        for dy, dx in _OFFSETS:
            y, x = top + dy, left + dx
            if y < 0 or x < 0 or y + height > edges.shape[0] or x + width > edges.shape[1]:
                continue
            if self._worst_part(edges[y : y + height, x : x + width]) >= _MIN_PART_SCORE:
                return True
        return False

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


class EdgeTemplateMatchBackend(DetectionBackend):
    """Detection backend using edge-map template matching.

    Extracts Canny edges from both needle and haystack, then runs
    ``cv2.matchTemplate`` on the edge maps. More robust to theme
    and color changes than pixel-based template matching.

    ``min_confidence`` applies to the whole image, frame included. A match must also
    have the content of the image inside the frame, whatever ``min_confidence`` is;
    the confidence of a result does not say how well that agreed. Something drawn
    over the button on the screen, such as a mouse pointer, can refuse it too. So can
    a changed neighbour in the image's margin: cut the image out close to the button.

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
        if len(image.shape) == 3 and image.shape[2] >= 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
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
        matches = [p for p in positions if content.is_at(haystack_edges, p.top, p.left)]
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
