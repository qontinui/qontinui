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
from typing import Any

import cv2
import numpy as np

from ...util.common.best_positions import ScoreMap, centres_within_half, find_best_positions
from ...util.common.content_check import CANNY_HIGH, CANNY_LOW, Content, blur
from .base import DetectionBackend, DetectionResult

logger = logging.getLogger(__name__)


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
        canny_low: int = CANNY_LOW,
        canny_high: int = CANNY_HIGH,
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

        blurred = blur(gray)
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

        content = Content(needle_edges)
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
