"""OpenCV template matching implementation.

Provides template-based image matching using various OpenCV algorithms.
Supports both masked and unmasked template matching with automatic
method selection based on mask presence.
"""

import logging
import math
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from ...exceptions import ImageProcessingError
from ...model.element import Location, Pattern, Region
from ...model.match import Match as MatchObject
from ...util.common.best_positions import (
    MAX_MATCHES,
    BestPosition,
    ScoreMap,
    iou_above,
)
from ...util.common.content_check import ContentCheck
from ...util.common.template_checks import active_mask, is_unscorable
from ..match import Match
from ..match_list import MatchList
from .image_matcher import ImageMatcher

logger = logging.getLogger(__name__)


class TemplateMatcher(ImageMatcher):
    """OpenCV template matching implementation.

    Uses OpenCV's matchTemplate function with support for:
    - Multiple matching methods (TM_CCOEFF_NORMED, TM_SQDIFF, etc.)
    - Masked template matching (transparent regions)
    - Multi-scale matching (optional)
    - Non-maximum suppression for multiple matches

    Attributes:
        method: OpenCV matching method name (e.g., "TM_CCOEFF_NORMED")
        nms_overlap_threshold: IoU threshold for non-maximum suppression (0.0-1.0)
    """

    # Available OpenCV template matching methods
    METHODS = {
        "TM_CCOEFF": cv2.TM_CCOEFF,
        "TM_CCOEFF_NORMED": cv2.TM_CCOEFF_NORMED,
        "TM_CCORR": cv2.TM_CCORR,
        "TM_CCORR_NORMED": cv2.TM_CCORR_NORMED,
        "TM_SQDIFF": cv2.TM_SQDIFF,
        "TM_SQDIFF_NORMED": cv2.TM_SQDIFF_NORMED,
    }

    def __init__(
        self,
        method: str = "TM_CCOEFF_NORMED",
        nms_overlap_threshold: float = 0.3,
    ) -> None:
        """Initialize template matcher.

        Args:
            method: OpenCV matching method name. Default is TM_CCOEFF_NORMED (best quality).
                   For masked matching, TM_SQDIFF will be used automatically.
            nms_overlap_threshold: Overlap threshold for non-maximum suppression.
                                  Higher values keep more overlapping matches.
                                  Range: 0.0 (no overlap) to 1.0 (full overlap).

        Raises:
            ValueError: If method name is not recognized
        """
        if method not in self.METHODS:
            raise ValueError(
                f"Unknown method: {method}. Available: {list(self.METHODS.keys())}"
            )
        self.method = method
        self.nms_overlap_threshold = nms_overlap_threshold

    def find_matches(
        self,
        screenshot: Any,
        pattern: Pattern,
        find_all: bool = False,
        similarity: float = 0.8,
        search_region: tuple[int, int, int, int] | None = None,
    ) -> MatchList[Match]:
        """Find template matches using OpenCV matchTemplate.

        Automatically selects the best matching method:
        - Masked templates: Uses TM_SQDIFF (only non-normalized method that works)
        - Unmasked templates: Uses configured method (default TM_CCOEFF_NORMED)

        A match must also show the content of the image inside its frame, whatever the
        similarity is; see ContentCheck. A button whose label changes, such as one with
        a counter or a date, is not found with an image of its old label.

        Args:
            screenshot: Screenshot image (PIL Image, numpy array, or OpenCV mat)
            pattern: Pattern to search for with pixel data and optional mask
            find_all: If True, find all matches above threshold with NMS
            similarity: Minimum similarity threshold (0.0 to 1.0)
            search_region: Optional region to search in as (x, y, width, height)

        Returns:
            List of Match objects sorted by similarity (highest first). It is a
            MatchList: its limit_reached is True if find_all stopped at
            MAX_MATCHES and there are more.

        Raises:
            ImageProcessingError: If image conversion or matching fails
        """
        matches, _ = self.find_matches_with_debug(
            screenshot=screenshot,
            pattern=pattern,
            find_all=find_all,
            similarity=similarity,
            search_region=search_region,
            collect_debug=False,
        )
        return matches

    def find_matches_with_debug(
        self,
        screenshot: Any,
        pattern: Pattern,
        find_all: bool = False,
        similarity: float = 0.8,
        search_region: tuple[int, int, int, int] | None = None,
        collect_debug: bool = False,
    ) -> tuple[MatchList[Match], dict[str, Any] | None]:
        """Find template matches with optional debug data collection.

        Automatically selects the best matching method:
        - Masked templates: Uses TM_SQDIFF (only non-normalized method that works)
        - Unmasked templates: Uses configured method (default TM_CCOEFF_NORMED)

        Args:
            screenshot: Screenshot image (PIL Image, numpy array, or OpenCV mat)
            pattern: Pattern to search for with pixel data and optional mask
            find_all: If True, find all matches above threshold with NMS
            similarity: Minimum similarity threshold (0.0 to 1.0)
            search_region: Optional region to search in as (x, y, width, height)
            collect_debug: If True, collect and return debug data

        Returns:
            Tuple of (matches, debug_data):
            - matches: List of Match objects sorted by similarity (highest first),
              a MatchList with limit_reached as in find_matches
            - debug_data: Debug information dict or None if collect_debug=False

        Raises:
            ImageProcessingError: If image conversion or matching fails
        """
        try:
            # Convert screenshot to OpenCV format
            screenshot_bgr = self._convert_to_opencv(screenshot)

            # Extract template and mask from pattern
            template_bgr, mask = self._extract_template_and_mask(pattern)

            # Apply search region if specified
            search_img, offset_x, offset_y = self._apply_search_region(
                screenshot_bgr, search_region
            )

            self._check_matchable(search_img, template_bgr, mask, pattern)

            # Perform template matching
            result = self._match_template(search_img, template_bgr, mask)

            # Determine which method was used
            has_mask = mask is not None
            method_used = cv2.TM_SQDIFF if has_mask else self.METHODS[self.method]

            # Extract matches from result
            check = ContentCheck(search_img)
            matches = self._extract_matches(
                result=result,
                template=template_bgr,
                mask=mask,
                pattern=pattern,
                offset=(offset_x, offset_y),
                find_all=find_all,
                similarity=similarity,
                check=check,
            )

            # Collect debug data if requested
            debug_data = None
            if collect_debug:
                debug_data = self._collect_debug_data(
                    result=result,
                    threshold=similarity,
                    method=method_used,
                    template_shape=template_bgr.shape,
                    has_mask=has_mask,
                    offset=(offset_x, offset_y),
                    top_n=5,
                    refused=check.refused,
                    found=bool(matches),
                )

            return matches, debug_data

        except cv2.error as e:
            raise ImageProcessingError(f"OpenCV error during matching: {e}") from e
        except (ValueError, TypeError) as e:
            raise ImageProcessingError(f"Image format error: {e}") from e

    def _convert_to_opencv(self, image: Any) -> np.ndarray:
        """Convert various image formats to OpenCV BGR format.

        Args:
            image: PIL Image, numpy array, or object with get_mat_bgr() method

        Returns:
            OpenCV BGR image as numpy array

        Raises:
            ImageProcessingError: If conversion fails or format is unsupported
        """
        # Already OpenCV format with get_mat_bgr method
        if hasattr(image, "get_mat_bgr"):
            result = image.get_mat_bgr()
            if result is None:
                raise ImageProcessingError("get_mat_bgr() returned None")
            return result  # type: ignore[no-any-return]

        # Already numpy array
        if isinstance(image, np.ndarray):
            # Ensure it's BGR (remove alpha channel if present)
            if len(image.shape) == 3 and image.shape[2] == 4:
                return image[:, :, :3]
            return image

        # Try PIL Image conversion
        try:
            from PIL import Image as PILImage

            if isinstance(image, PILImage.Image):
                # Convert PIL Image to numpy array (RGB)
                rgb_array = np.array(image)
                # Convert RGB to BGR for OpenCV
                return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        except ImportError as e:
            raise ImageProcessingError("PIL not available for image conversion") from e
        except (ValueError, TypeError) as e:
            raise ImageProcessingError(f"Failed to convert PIL Image: {e}") from e

        raise ImageProcessingError(
            f"Unsupported image type: {type(image)}. "
            "Expected PIL Image, numpy array, or object with get_mat_bgr()"
        )

    def _extract_template_and_mask(
        self, pattern: Pattern
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Extract template image and mask from pattern.

        Args:
            pattern: Pattern object with pixel_data and optional mask

        Returns:
            Tuple of (template_bgr, mask) where:
            - template_bgr is BGR image without alpha channel
            - mask is uint8 mask (0-255) or None if no mask is active

        Raises:
            ImageProcessingError: If pattern has no pixel data
        """
        if pattern.pixel_data is None:
            raise ImageProcessingError("Pattern has no pixel data")

        template = pattern.pixel_data

        # Priority: pattern mask > alpha channel > None
        mask = active_mask(template, pattern.mask)

        # Prepare template (remove alpha channel if present)
        if len(template.shape) == 3 and template.shape[2] == 4:
            template_bgr = template[:, :, :3]
        else:
            template_bgr = template

        return template_bgr, mask

    def _apply_search_region(
        self,
        screenshot: np.ndarray,
        search_region: tuple[int, int, int, int] | None,
    ) -> tuple[np.ndarray, int, int]:
        """Apply search region to screenshot if specified.

        Args:
            screenshot: Full screenshot image
            search_region: Optional (x, y, width, height) tuple

        Returns:
            Tuple of (cropped_image, offset_x, offset_y)
            If no region specified, returns full image with (0, 0) offset
        """
        if search_region is None:
            return screenshot, 0, 0

        x, y, width, height = search_region

        # Ensure region is within bounds
        x = max(0, min(x, screenshot.shape[1]))
        y = max(0, min(y, screenshot.shape[0]))
        width = min(width, screenshot.shape[1] - x)
        height = min(height, screenshot.shape[0] - y)

        # Crop image to region
        cropped = screenshot[y : y + height, x : x + width]

        return cropped, x, y

    def _check_matchable(
        self,
        search_img: np.ndarray,
        template: np.ndarray,
        mask: np.ndarray | None,
        pattern: Pattern,
    ) -> None:
        """Refuse inputs for which OpenCV reports a match that is not there.

        Raises:
            ImageProcessingError: If the template does not fit inside the search
                area (OpenCV swaps the two when the template is larger in both
                directions), if the mask hides every pixel, or if an unmasked
                template is a single colour the configured method cannot score.
        """
        template_height, template_width = template.shape[:2]
        search_height, search_width = search_img.shape[:2]
        if template_height > search_height or template_width > search_width:
            raise ImageProcessingError(
                f"Pattern '{pattern.name}' ({template_width}x{template_height}) is "
                f"larger than the search area ({search_width}x{search_height})"
            )
        if mask is not None and not mask.any():
            raise ImageProcessingError(
                f"The mask of pattern '{pattern.name}' hides every pixel"
            )
        if mask is None and is_unscorable(template, self.METHODS[self.method]):
            raise ImageProcessingError(
                f"Pattern '{pattern.name}' is a single colour, so {self.method} cannot locate it"
            )

    def _match_template(
        self,
        search_img: np.ndarray,
        template: np.ndarray,
        mask: np.ndarray | None,
    ) -> np.ndarray:
        """Perform OpenCV template matching.

        Automatically selects matching method based on mask presence:
        - With mask: Uses TM_SQDIFF (only non-normalized method that works reliably)
        - Without mask: Uses configured method (default TM_CCOEFF_NORMED)

        Args:
            search_img: Image to search in (BGR, no alpha)
            template: Template image (BGR, no alpha)
            mask: Optional mask (uint8, 0-255)

        Returns:
            Match result array where higher values indicate better matches
            (normalized to 0-1 range where 1.0 is perfect match)

        Raises:
            cv2.error: If OpenCV matching fails
        """
        if mask is not None:
            # Use squared difference for masked matching (only reliable method)
            # NOTE: Normalized methods (TM_*_NORMED) produce NaN with masks in OpenCV 4.x
            result = cv2.matchTemplate(search_img, template, cv2.TM_SQDIFF, mask=mask)

            # Convert TM_SQDIFF to similarity (lower diff = higher similarity)
            # Normalize: similarity = 1 / (1 + sqdiff / max_possible_diff)
            # This maps: sqdiff=0 -> 1.0, sqdiff=infinity -> 0.0
            max_diff = 255.0 * 255.0 * template.shape[0] * template.shape[1] * 3
            result = 1.0 / (1.0 + result / max_diff)
        else:
            # Use configured method for unmasked matching (default TM_CCOEFF_NORMED)
            method_flag = self.METHODS[self.method]
            result = cv2.matchTemplate(search_img, template, method_flag)

            # Normalize result to 0-1 range if using non-normalized method
            if not self.method.endswith("_NORMED"):
                min_val, max_val = result.min(), result.max()
                if max_val > min_val:
                    result = (result - min_val) / (max_val - min_val)

        return result

    def _extract_matches(
        self,
        result: np.ndarray,
        template: np.ndarray,
        mask: np.ndarray | None,
        pattern: Pattern,
        offset: tuple[int, int],
        find_all: bool,
        similarity: float,
        check: ContentCheck,
    ) -> MatchList[Match]:
        """Extract match objects from OpenCV result array.

        Args:
            result: OpenCV matchTemplate result array (0-1 range, higher is better)
            template: Template image that was matched
            mask: Mask of the template, if any
            pattern: Original pattern object
            offset: (x, y) offset to add to match coordinates
            find_all: If True, find all matches above threshold
            similarity: Minimum similarity threshold
            check: Refuses the matches with other content than the template

        Returns:
            List of Match objects sorted by similarity (highest first), with
            limit_reached set if there are more than MAX_MATCHES
        """
        template_height, template_width = template.shape[:2]
        offset_x, offset_y = offset

        positions: list[BestPosition]
        limit_reached = False
        if find_all:
            check.add_image(template, mask)
            positions, limit_reached = self._find_positions(
                result, similarity, template_width, template_height, check
            )
            if len(positions) >= MAX_MATCHES and limit_reached:
                logger.warning(
                    "Pattern '%s' has more than %d matches at similarity %s; "
                    "only the best ones are returned",
                    pattern.name,
                    MAX_MATCHES,
                    similarity,
                )
        else:
            best = check.find_best(result, template, similarity, mask)
            positions = [best] if best else []

        matches_list: list[Match] = []
        for position in positions:
            x = position.left + offset_x
            y = position.top + offset_y
            match_obj = MatchObject(
                target=Location(
                    x=x + template_width // 2,
                    y=y + template_height // 2,
                    region=Region(x, y, template_width, template_height),
                ),
                score=position.score,
                name=pattern.name,
            )
            matches_list.append(Match(match_obj))

        # Final filter to ensure all matches meet threshold, best first
        matches_list = [m for m in matches_list if m.similarity >= similarity]
        matches_list.sort(key=lambda m: m.similarity, reverse=True)

        return MatchList(matches_list, limit_reached)

    def _find_positions(
        self,
        result: np.ndarray,
        similarity: float,
        template_width: int,
        template_height: int,
        check: ContentCheck,
    ) -> tuple[list[BestPosition], bool]:
        """Find the matching positions that do not overlap a better one.

        Two matches overlap if their intersection over union is above
        nms_overlap_threshold.

        Args:
            result: Score map (0-1 range, higher is better)
            similarity: Minimum similarity threshold
            template_width: Width of the template
            template_height: Height of the template
            check: The check of this search, with the template added

        Returns:
            Tuple of (positions, limit_reached):
            - positions: By descending score. Equal scores keep
              their order from top left to bottom right.
            - limit_reached: True if there are more than the MAX_MATCHES returned
        """
        return check.find(
            [ScoreMap(result, template_width, template_height)],
            similarity,
            iou_above(self.nms_overlap_threshold),
            MAX_MATCHES,
        )

    def _collect_debug_data(
        self,
        result: np.ndarray,
        threshold: float,
        method: int,
        template_shape: tuple,
        has_mask: bool,
        offset: tuple[int, int] = (0, 0),
        top_n: int = 5,
        refused: Sequence[BestPosition] = (),
        found: bool = False,
    ) -> dict[str, Any]:
        """Collect debug data including top N matches.

        Args:
            result: OpenCV matchTemplate result array (0-1 range, higher is better)
            threshold: Similarity threshold used for matching
            method: OpenCV matching method (e.g., cv2.TM_CCOEFF_NORMED)
            template_shape: Shape of template (height, width, channels)
            has_mask: Whether a mask was used for matching
            offset: (x, y) of the search region, added to every location
            top_n: Number of top matches to collect (default 5)
            refused: Matches that were refused for their content
            found: Whether the search has a match

        Returns:
            Dictionary containing debug data with structure:
            {
                "threshold": float,
                "top_matches": [{"confidence": float, "location": {"x": int, "y": int}, "rank": int,
                    "refused": True (only if a match here was refused for its content)}, ...],
                "match_method": str,
                "template_size": {"width": int, "height": int},
                "has_mask": bool,
                "why_failed": str | None
            }
        """
        template_height, template_width = template_shape[:2]

        # Determine method name
        method_name = "UNKNOWN"
        for name, value in self.METHODS.items():
            if value == method:
                method_name = name
                break
        if has_mask:
            method_name = "TM_SQDIFF (masked)"

        # Flatten the result array and get indices sorted by confidence (descending)
        flat_result = result.flatten()
        # Get indices of top N values
        top_indices = np.argpartition(flat_result, -min(top_n, len(flat_result)))[
            -top_n:
        ]
        # Sort these indices by their actual values (descending)
        top_indices = top_indices[np.argsort(-flat_result[top_indices])]

        # Convert flat indices to 2D coordinates and collect match info
        top_matches = []
        for rank, flat_idx in enumerate(top_indices, start=1):
            # Convert flat index to 2D coordinates
            y_coord = int(flat_idx // result.shape[1])
            x_coord = int(flat_idx % result.shape[1])
            confidence = float(result[y_coord, x_coord])

            # Only include finite confidence values
            if math.isfinite(confidence):
                top_match: dict[str, Any] = {
                    "confidence": confidence,
                    "location": {
                        "x": x_coord + offset[0],
                        "y": y_coord + offset[1],
                    },
                    "rank": rank,
                }
                # The best scores lie around the best matches
                if confidence >= threshold and any(
                    abs(p.left - x_coord) < template_width // 2
                    and abs(p.top - y_coord) < template_height // 2
                    for p in refused
                ):
                    top_match["refused"] = True
                top_matches.append(top_match)

        # Determine why matching failed
        why_failed = None
        if top_matches and top_matches[0]["confidence"] < threshold:
            best_confidence = top_matches[0]["confidence"]
            gap = threshold - best_confidence
            why_failed = f"Best match confidence {best_confidence:.4f} is below threshold {threshold:.4f} (gap: {gap:.4f})"
        elif refused and not found:
            best = refused[0]
            why_failed = (
                f"{len(refused)} matches at or above threshold {threshold:.4f} show other "
                f"content than the image, the best one with confidence {best.score:.4f} "
                f"at ({best.left + offset[0]}, {best.top + offset[1]})"
            )

        return {
            "threshold": threshold,
            "top_matches": top_matches,
            "match_method": method_name,
            "template_size": {"width": template_width, "height": template_height},
            "has_mask": has_mask,
            "why_failed": why_failed,
        }
