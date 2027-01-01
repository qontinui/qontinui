"""Batch multi-template matching using Multi-Template-Matching library.

Matches multiple templates against a single screenshot in one pass,
with cross-template Non-Maximum Suppression (NMS) to deduplicate
overlapping detections from different templates.

This is more efficient than sequential single-template matching when
searching for multiple patterns: one screenshot capture, one NMS pass,
and parallelized template search via MTM's ThreadPoolExecutor.

Multi-scale support: ``find_all_patterns_multiscale`` generates scaled
variants of each template and feeds them to MTM in a single batch,
then deduplicates cross-scale results via IoU-based NMS.
"""

import logging
from typing import Any, cast

import cv2
import numpy as np

from ...exceptions import ImageProcessingError
from ...model.element import Location, Pattern, Region
from ...model.match import Match as MatchObject
from ...util.common.best_positions import MAX_MATCHES, BestPosition
from ...util.common.content_check import ContentCheck
from ...util.common.template_checks import active_mask, is_unscorable
from ..match import Match
from ..match_list import MatchList

logger = logging.getLogger(__name__)

# Maximum templates per batch to avoid memory spikes
# (each template creates a full-size score map)
MAX_BATCH_SIZE = 20


class BatchTemplateMatcher:
    """Batch multi-template matcher using MTM library.

    Searches for multiple template patterns in a single screenshot
    simultaneously, returning deduplicated results with NMS applied
    across all templates.

    Args:
        method: OpenCV matching method (1-5; method 0/TM_SQDIFF not supported by MTM).
        nms_overlap_threshold: IoU threshold for NMS (0.0-1.0).
        cross_template_nms: If True, a match also suppresses overlapping
            matches of other patterns. If False, each pattern is matched as if
            it were searched for alone.
    """

    # MTM method mapping (MTM uses integer method IDs, not TM_SQDIFF=0)
    _METHOD_MAP = {
        "TM_CCOEFF": cv2.TM_CCOEFF,
        "TM_CCOEFF_NORMED": cv2.TM_CCOEFF_NORMED,
        "TM_CCORR": cv2.TM_CCORR,
        "TM_CCORR_NORMED": cv2.TM_CCORR_NORMED,
        "TM_SQDIFF_NORMED": cv2.TM_SQDIFF_NORMED,
    }

    def __init__(
        self,
        method: str = "TM_CCOEFF_NORMED",
        nms_overlap_threshold: float = 0.3,
        cross_template_nms: bool = True,
    ) -> None:
        if method == "TM_SQDIFF":
            raise ValueError(
                "TM_SQDIFF (method 0) is not supported by MTM. "
                "Use TM_CCOEFF_NORMED or another normalized method."
            )
        if method not in self._METHOD_MAP:
            raise ValueError(
                f"Unknown method: {method}. Available: {list(self._METHOD_MAP.keys())}"
            )
        self.method = method
        self.nms_overlap_threshold = nms_overlap_threshold
        self.cross_template_nms = cross_template_nms

    def find_all_patterns(
        self,
        screenshot: Any,
        patterns: list[Pattern],
        similarity: float = 0.8,
        search_region: tuple[int, int, int, int] | None = None,
    ) -> dict[str, MatchList[Match]]:
        """Find all patterns in a single screenshot using batch matching.

        Args:
            screenshot: Screenshot image (PIL Image, numpy array, or OpenCV mat).
            patterns: List of patterns to search for.
            similarity: Minimum similarity threshold (0.0-1.0).
            search_region: Optional (x, y, width, height) to restrict search area.

        Returns:
            Dict mapping pattern.name to list of Match objects.
            Patterns with no matches map to empty lists.

        Raises:
            ImageProcessingError: If image conversion or matching fails.
        """
        try:
            import MTM  # noqa: F401 — availability check
        except ImportError as e:
            raise ImageProcessingError(
                "Multi-Template-Matching not installed. "
                "Install with: pip install Multi-Template-Matching"
            ) from e

        if not patterns:
            return {}

        # Convert screenshot to OpenCV BGR
        screenshot_bgr = self._convert_to_opencv(screenshot)

        # Apply search region
        search_img, offset_x, offset_y = self._apply_search_region(
            screenshot_bgr, search_region
        )

        # Separate masked vs unmasked patterns
        # MTM has limited mask support, so masked patterns fall back to sequential
        unmasked_patterns: list[Pattern] = []
        masked_patterns: list[Pattern] = []

        for p in patterns:
            if self._has_active_mask(p):
                masked_patterns.append(p)
            elif is_unscorable(
                self._get_template_bgr(p), self._METHOD_MAP[self.method]
            ):
                self._warn_unmatchable(p, "it is a single colour")
            else:
                unmasked_patterns.append(p)

        results = {p.name: MatchList[Match]() for p in patterns}

        # Batch match unmasked patterns via MTM
        if unmasked_patterns:
            batch_results = self._batch_match(
                search_img, unmasked_patterns, similarity, offset_x, offset_y
            )
            results.update(batch_results)

        # Sequential fallback for masked patterns
        if masked_patterns:
            from .template_matcher import TemplateMatcher

            seq_matcher = TemplateMatcher()
            for p in masked_patterns:
                try:
                    results[p.name] = seq_matcher.find_matches(
                        screenshot=screenshot_bgr,
                        pattern=p,
                        find_all=True,
                        similarity=similarity,
                        search_region=search_region,
                    )
                except ImageProcessingError as e:
                    # One bad pattern must not cost the others their matches
                    self._warn_unmatchable(p, str(e))

        return results

    def _batch_match(
        self,
        search_img: np.ndarray,
        patterns: list[Pattern],
        similarity: float,
        offset_x: int,
        offset_y: int,
    ) -> dict[str, MatchList[Match]]:
        """Run MTM batch matching on unmasked patterns.

        Chunks patterns into batches of MAX_BATCH_SIZE to limit memory.
        """
        all_results = {p.name: MatchList[Match]() for p in patterns}

        # Chunk patterns to limit memory usage
        for chunk_start in range(0, len(patterns), MAX_BATCH_SIZE):
            chunk = patterns[chunk_start : chunk_start + MAX_BATCH_SIZE]

            # Build MTM template list: [(label, template_array), ...]
            list_templates = []
            names = []
            for p in chunk:
                template_bgr = self._get_template_bgr(p)
                if (
                    template_bgr.shape[0] > search_img.shape[0]
                    or template_bgr.shape[1] > search_img.shape[1]
                ):
                    self._warn_unmatchable(p, "it is larger than the search area")
                    continue
                list_templates.append((p.name, template_bgr))
                names.append(p.name)

            if not list_templates:
                continue

            method_id = self._METHOD_MAP[self.method]

            # A hit is a (label, bbox, score) tuple
            hits, cut_short = self._match_templates(
                list_templates,
                names,
                search_img,
                similarity,
                method_id,
                self.nms_overlap_threshold,
            )

            # Convert MTM hits to Match objects, grouped by pattern name
            for hit in hits:
                label, bbox, score = hit
                x, y, w, h = bbox

                # Apply search region offset
                abs_x = int(x) + offset_x
                abs_y = int(y) + offset_y

                center_x = abs_x + int(w) // 2
                center_y = abs_y + int(h) // 2

                match_obj = MatchObject(
                    target=Location(
                        x=center_x,
                        y=center_y,
                        region=Region(abs_x, abs_y, int(w), int(h)),
                    ),
                    score=float(score),
                    name=label,
                )
                all_results[label].append(Match(match_obj))
            for name in cut_short:
                all_results[name].limit_reached = True

        # Sort each pattern's matches by score descending
        for name in all_results:
            all_results[name].sort(key=lambda m: m.similarity, reverse=True)

        return all_results

    def _match_templates(
        self,
        list_templates: list[tuple[str, np.ndarray]],
        names: list[str],
        search_img: np.ndarray,
        similarity: float,
        method_id: int,
        max_overlap: float,
    ) -> tuple[list[Any], set[str]]:
        """Run MTM, removing overlaps across patterns or within each one.

        Matches with other content than their template are removed first, so that
        they do not hide a match of another pattern or size.

        names holds the pattern name of each template, since a label may
        carry a scale.

        Returns:
            Tuple of (hits, names of the patterns that have more than were checked)
        """
        import MTM

        if self.cross_template_nms:
            groups = [list(range(len(names)))]
        else:
            by_name: dict[str, list[int]] = {}
            for index, name in enumerate(names):
                by_name.setdefault(name, []).append(index)
            groups = list(by_name.values())

        check = ContentCheck(search_img)
        for _, template in list_templates:
            check.add_image(template)
        hits = []
        cut_short: set[str] = set()
        for group in groups:
            # Two patterns can share a name, so the hits are labelled by number
            numbered = [(str(index), list_templates[index][1]) for index in group]
            found, cut = self._with_content(
                MTM.findMatches(
                    numbered, search_img, method=method_id, score_threshold=similarity
                ),
                check,
                max_overlap,
                lowest_first=method_id == cv2.TM_SQDIFF_NORMED,
            )
            cut_short |= {names[index] for index in cut}
            found = [
                (list_templates[int(index)][0], box, score) for index, box, score in found
            ]
            hits += MTM.NMS(
                found,
                scoreThreshold=similarity,
                sortAscending=method_id == cv2.TM_SQDIFF_NORMED,
                maxOverlap=max_overlap,
            )
        if check.refused:
            logger.debug("%d matches show other content than the image", len(check.refused))
        return hits, cut_short

    @staticmethod
    def _with_content(
        hits: list[Any], check: ContentCheck, max_overlap: float, lowest_first: bool
    ) -> tuple[list[Any], list[int]]:
        """The hits that show the content of their template.

        Takes the best first, and leaves out those that overlap a hit it has checked of
        the same template too much: a plain edge gives thousands of hits. Checks
        MAX_MATCHES of each template at most, and returns the templates with more too.
        """
        kept = []
        cut = []
        by_template: dict[str, list[Any]] = {}
        for hit in hits:
            by_template.setdefault(hit[0], []).append(hit)
        for index, own in by_template.items():
            own.sort(key=lambda hit: hit[2], reverse=not lowest_first)
            lefts, tops = np.array([hit[1][:2] for hit in own]).T
            width, height = own[0][1][2:]
            left_out = np.zeros(len(own), dtype=bool)
            checked = 0
            for i, hit in enumerate(own):
                if left_out[i]:
                    continue
                if checked == MAX_MATCHES:
                    logger.warning(
                        "A pattern has more than %d matches; only the best ones are checked",
                        MAX_MATCHES,
                    )
                    cut.append(int(index))
                    break
                checked += 1
                x, y = hit[1][:2]
                if check.accepts(BestPosition(int(index), x, y, float(hit[2]))):
                    kept.append(hit)
                shared = (width - abs(lefts - x)).clip(0) * (height - abs(tops - y)).clip(0)
                left_out |= shared > max_overlap * (2 * width * height - shared)
        return kept, cut

    @staticmethod
    def _warn_unmatchable(pattern: Pattern, reason: str) -> None:
        """Log why a pattern is left out of the batch and gets no matches."""
        logger.warning("Pattern '%s' cannot be matched: %s", pattern.name, reason)

    def _has_active_mask(self, pattern: Pattern) -> bool:
        """Check if pattern has an active mask (not all-opaque)."""
        if pattern.pixel_data is None:
            return False
        return active_mask(pattern.pixel_data, pattern.mask) is not None

    def _get_template_bgr(self, pattern: Pattern) -> np.ndarray:
        """Extract BGR template from pattern (stripping alpha if present)."""
        if pattern.pixel_data is None:
            raise ImageProcessingError(f"Pattern '{pattern.name}' has no pixel data")

        template = pattern.pixel_data
        if len(template.shape) == 3 and template.shape[2] == 4:
            return template[:, :, :3]
        return template

    def _convert_to_opencv(self, image: Any) -> np.ndarray:
        """Convert various image formats to OpenCV BGR."""
        if hasattr(image, "get_mat_bgr"):
            result = image.get_mat_bgr()
            if result is None:
                raise ImageProcessingError("get_mat_bgr() returned None")
            return cast(np.ndarray, result)

        if isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 4:
                return image[:, :, :3]
            return image

        try:
            from PIL import Image as PILImage

            if isinstance(image, PILImage.Image):
                rgb_array = np.array(image)
                return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        except ImportError as e:
            raise ImageProcessingError("PIL not available for image conversion") from e

        raise ImageProcessingError(
            f"Unsupported image type: {type(image)}. "
            "Expected PIL Image, numpy array, or object with get_mat_bgr()"
        )

    def _apply_search_region(
        self,
        screenshot: np.ndarray,
        search_region: tuple[int, int, int, int] | None,
    ) -> tuple[np.ndarray, int, int]:
        """Apply search region cropping."""
        if search_region is None:
            return screenshot, 0, 0

        x, y, width, height = search_region
        x = max(0, min(x, screenshot.shape[1]))
        y = max(0, min(y, screenshot.shape[0]))
        width = min(width, screenshot.shape[1] - x)
        height = min(height, screenshot.shape[0] - y)

        return screenshot[y : y + height, x : x + width], x, y

    # ------------------------------------------------------------------
    # Multi-scale batch matching
    # ------------------------------------------------------------------

    def find_all_patterns_multiscale(
        self,
        screenshot: Any,
        patterns: list[Pattern],
        similarity: float = 0.8,
        search_region: tuple[int, int, int, int] | None = None,
        scales: list[float] | None = None,
    ) -> dict[str, MatchList[Match]]:
        """Find all patterns at multiple scales in a single screenshot.

        Generates scaled variants of each template, feeds the full set to
        MTM in one batch, then merges cross-scale results back to the
        original pattern names with IoU-based NMS deduplication.

        Args:
            screenshot: Screenshot image (PIL Image, numpy array, or OpenCV mat).
            patterns: List of patterns to search for.
            similarity: Minimum similarity threshold (0.0-1.0).
            search_region: Optional (x, y, width, height) to restrict search area.
            scales: Scale factors to try. If None, uses DPI-aware defaults
                    from ``OpenCVMatcher.dpi_aware_scales()``.

        Returns:
            Dict mapping pattern.name to list of Match objects (best first).
        """
        if scales is None:
            scales = self._get_dpi_aware_scales()

        if not patterns:
            return {}

        try:
            import MTM  # noqa: F401 — availability check
        except ImportError as e:
            raise ImageProcessingError(
                "Multi-Template-Matching not installed. "
                "Install with: pip install Multi-Template-Matching"
            ) from e

        screenshot_bgr = self._convert_to_opencv(screenshot)
        search_img, offset_x, offset_y = self._apply_search_region(
            screenshot_bgr, search_region
        )
        img_h, img_w = search_img.shape[:2]

        # Separate masked vs unmasked
        unmasked_patterns: list[Pattern] = []
        masked_patterns: list[Pattern] = []
        for p in patterns:
            if self._has_active_mask(p):
                masked_patterns.append(p)
            elif is_unscorable(
                self._get_template_bgr(p), self._METHOD_MAP[self.method]
            ):
                self._warn_unmatchable(p, "it is a single colour")
            else:
                unmasked_patterns.append(p)

        results = {p.name: MatchList[Match]() for p in patterns}

        # Build scaled template list for all unmasked patterns
        if unmasked_patterns:
            # Label format: "patternName@scale" to trace back after matching
            list_templates: list[tuple[str, np.ndarray]] = []
            names = []
            for p in unmasked_patterns:
                template_bgr = self._get_template_bgr(p)
                for scale in scales:
                    scaled = self._resize_template(template_bgr, scale)
                    if scaled is None:
                        continue  # Too small or too large
                    # Skip if scaled template is bigger than the search image
                    sh, sw = scaled.shape[:2]
                    if sh > img_h or sw > img_w:
                        continue
                    # Shrinking can average a fine texture into one colour
                    if is_unscorable(scaled, self._METHOD_MAP[self.method]):
                        continue
                    label = f"{p.name}@{scale}"
                    list_templates.append((label, scaled))
                    names.append(p.name)

            if list_templates:
                method_id = self._METHOD_MAP[self.method]

                # Run MTM on the full set of scaled templates
                # Use a generous maxOverlap here — we do our own cross-scale NMS
                hits, cut_short = self._match_templates(
                    list_templates,
                    names,
                    search_img,
                    similarity,
                    method_id,
                    0.8,  # Loose — tighten in cross-scale NMS
                )

                # Group hits by original pattern name
                for hit in hits:
                    label, bbox, score = hit
                    # Parse "patternName@scale"
                    original_name = label.rsplit("@", 1)[0]
                    x, y, w, h = bbox

                    abs_x = int(x) + offset_x
                    abs_y = int(y) + offset_y
                    center_x = abs_x + int(w) // 2
                    center_y = abs_y + int(h) // 2

                    match_obj = MatchObject(
                        target=Location(
                            x=center_x,
                            y=center_y,
                            region=Region(abs_x, abs_y, int(w), int(h)),
                        ),
                        score=float(score),
                        name=original_name,
                    )
                    results[original_name].append(Match(match_obj))

                # Cross-scale NMS per pattern
                for name in list(results.keys()):
                    if len(results[name]) > 1:
                        results[name] = MatchList(
                            self._nms_matches(results[name], self.nms_overlap_threshold)
                        )
                    results[name].limit_reached = name in cut_short

        # Sequential fallback for masked patterns (no multi-scale via MTM)
        if masked_patterns:
            from .template_matcher import TemplateMatcher

            seq_matcher = TemplateMatcher()
            for p in masked_patterns:
                try:
                    results[p.name] = seq_matcher.find_matches(
                        screenshot=screenshot_bgr,
                        pattern=p,
                        find_all=True,
                        similarity=similarity,
                        search_region=search_region,
                    )
                except ImageProcessingError as e:
                    # One bad pattern must not cost the others their matches
                    self._warn_unmatchable(p, str(e))

        # Sort each pattern's matches by score descending
        for name in results:
            results[name].sort(key=lambda m: m.similarity, reverse=True)

        return results

    @staticmethod
    def _resize_template(
        template: np.ndarray,
        scale: float,
        min_size: int = 10,
    ) -> np.ndarray | None:
        """Resize a template by a scale factor.

        Args:
            template: BGR template image.
            scale: Scale factor (1.0 = original size).
            min_size: Minimum dimension in pixels. Returns None if too small.

        Returns:
            Resized template, or None if the result would be too small.
        """
        if scale == 1.0:
            return template

        h, w = template.shape[:2]
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        if new_w < min_size or new_h < min_size:
            return None

        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(template, (new_w, new_h), interpolation=interpolation)

    @staticmethod
    def _get_dpi_aware_scales() -> list[float]:
        """Get DPI-aware scale list, reusing HAL logic when available."""
        try:
            from ...hal.implementations.opencv_matcher import OpenCVMatcher

            return OpenCVMatcher.dpi_aware_scales()
        except ImportError:
            pass

        # Fallback: try basic Windows DPI detection
        import sys

        if sys.platform == "win32":
            try:
                import ctypes

                ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
                dpi = ctypes.windll.user32.GetDpiForSystem()  # type: ignore[attr-defined]
                dpi_scale = round(dpi / 96.0, 3)
                scales = {1.0}
                if dpi_scale != 1.0:
                    scales.add(round(1.0 / dpi_scale, 3))
                    scales.add(dpi_scale)
                return sorted(scales)
            except Exception:
                logger.debug("DPI detection failed on Windows, using native scale only")

        return [1.0]  # No DPI info — native scale only

    @staticmethod
    def _nms_matches(matches: list[Match], overlap_threshold: float) -> list[Match]:
        """IoU-based Non-Maximum Suppression across matches.

        Keeps the highest-confidence match and removes overlapping lower-
        confidence matches that exceed the IoU threshold.
        """
        if len(matches) <= 1:
            return matches

        sorted_matches = sorted(matches, key=lambda m: m.similarity, reverse=True)
        kept: list[Match] = []

        for match in sorted_matches:
            region = match.get_region()
            if region is None:
                continue

            overlaps = False
            for k in kept:
                kr = k.get_region()
                if kr is None:
                    continue

                # Calculate IoU
                ix1 = max(region.x, kr.x)
                iy1 = max(region.y, kr.y)
                ix2 = min(region.x + region.width, kr.x + kr.width)
                iy2 = min(region.y + region.height, kr.y + kr.height)

                if ix2 > ix1 and iy2 > iy1:
                    intersection = (ix2 - ix1) * (iy2 - iy1)
                    area1 = region.width * region.height
                    area2 = kr.width * kr.height
                    iou = intersection / (area1 + area2 - intersection)
                    if iou > overlap_threshold:
                        overlaps = True
                        break

            if not overlaps:
                kept.append(match)

        return kept
