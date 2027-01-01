"""OpenCV-based pattern matching implementation."""

from collections.abc import Iterator
from typing import Any, NamedTuple, cast

import cv2
import numpy as np
from PIL import Image

from ...logging import get_logger
from ...util.common.best_positions import (
    MAX_MATCHES,
    BestPosition,
    ScoreMap,
    iou_above,
)
from ...util.common.content_check import ContentCheck
from ...util.common.template_checks import active_mask, unmatchable_reason
from ..config import HALConfig
from ..interfaces.pattern_matcher import Feature, IPatternMatcher, Match

logger = get_logger(__name__)

# Two matches of one search are the same place from this overlap on
_SAME_PLACE = iou_above(0.5, or_equal=True)


class _Search(NamedTuple):
    """The pattern in one size and rotation, and how well it matches where."""

    needle: np.ndarray[Any, Any]
    mask: np.ndarray[Any, Any] | None
    scores: np.ndarray[Any, Any]
    scale: float
    angle: float


class OpenCVMatcher(IPatternMatcher):
    """Pattern matching implementation using OpenCV.

    Provides fast, accurate template matching with support for:
    - Multi-scale matching
    - Feature detection (ORB, SIFT, SURF)
    - Histogram comparison

    A match must show the content of the pattern inside its frame, whatever the
    confidence is; see ContentCheck. What the pattern hides with its alpha channel is
    left out of that comparison.
    """

    def __init__(self, config: HALConfig | None = None) -> None:
        """Initialize OpenCV matcher.

        Args:
            config: HAL configuration
        """
        self.config = config or HALConfig()

        # Feature detectors
        self._feature_detectors = {
            "orb": cv2.ORB_create(),  # type: ignore[attr-defined]
            "akaze": cv2.AKAZE_create(),  # type: ignore[attr-defined]
        }

        # Try to create SIFT if available
        try:
            self._feature_detectors["sift"] = cv2.SIFT_create()  # type: ignore[attr-defined]
        except (cv2.error, AttributeError):
            logger.debug("SIFT not available in this OpenCV build")

        # Feature matchers (NORM_L2 for float descriptors like SIFT, NORM_HAMMING for binary)
        self._matcher_l2 = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        self._matcher_hamming = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        logger.info(
            "opencv_matcher_initialized",
            available_detectors=list(self._feature_detectors.keys()),
            threads=self.config.matcher_threads,
        )

        # Set number of threads for OpenCV
        cv2.setNumThreads(self.config.matcher_threads)

    def _pil_to_cv2(self, image: Image.Image) -> np.ndarray[Any, Any]:
        """Convert PIL Image to OpenCV format.

        Args:
            image: PIL Image

        Returns:
            OpenCV image array (BGR format)
        """
        # Convert PIL to numpy array
        if image.mode != "RGB":
            image = image.convert("RGB")
        np_image = np.array(image)
        # Convert RGB to BGR for OpenCV
        return cv2.cvtColor(np_image, cv2.COLOR_RGB2BGR)

    def _cv2_to_pil(self, cv_image: np.ndarray[Any, Any]) -> Image.Image:
        """Convert OpenCV image to PIL format.

        Args:
            cv_image: OpenCV image array

        Returns:
            PIL Image
        """
        # Convert BGR to RGB
        if len(cv_image.shape) == 3:
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = cv_image
        return Image.fromarray(rgb_image)

    @staticmethod
    def _mask_of(needle: Image.Image) -> np.ndarray[Any, Any] | None:
        """The alpha channel of the pattern, or None if it hides nothing."""
        if "A" not in needle.getbands():
            return None
        return active_mask(np.dstack([np.array(needle.getchannel("A"))] * 4))

    @staticmethod
    def _to_match(position: BestPosition, needle: np.ndarray[Any, Any]) -> Match:
        """The match of this pattern at a position."""
        h, w = needle.shape[:2]
        return Match(
            x=position.left,
            y=position.top,
            width=w,
            height=h,
            confidence=position.score,
            center=(position.left + w // 2, position.top + h // 2),
        )

    @staticmethod
    def _can_match(
        haystack: np.ndarray[Any, Any], needle: np.ndarray[Any, Any]
    ) -> bool:
        """Log and refuse a needle that OpenCV would report as found anywhere."""
        reason = unmatchable_reason(haystack, needle)
        if reason is not None:
            logger.warning(f"Pattern cannot be matched: {reason}")
        return reason is None

    def find_pattern(
        self,
        haystack: Image.Image,
        needle: Image.Image,
        confidence: float = 0.9,
        grayscale: bool = False,
    ) -> Match | None:
        """Find single pattern occurrence in image.

        Args:
            haystack: Image to search in
            needle: Pattern to search for
            confidence: Minimum confidence threshold (0.0 to 1.0)
            grayscale: Convert to grayscale before matching

        Returns:
            Match object if found, None otherwise
        """
        try:
            # Convert images
            haystack_cv = self._pil_to_cv2(haystack)
            needle_cv = self._pil_to_cv2(needle)

            # Convert to grayscale if requested
            if grayscale:
                haystack_cv = cv2.cvtColor(haystack_cv, cv2.COLOR_BGR2GRAY)
                needle_cv = cv2.cvtColor(needle_cv, cv2.COLOR_BGR2GRAY)

            if not self._can_match(haystack_cv, needle_cv):
                return None

            # Perform template matching
            result = cv2.matchTemplate(haystack_cv, needle_cv, cv2.TM_CCOEFF_NORMED)

            # Find best match
            best = ContentCheck(haystack_cv).find_best(
                result, needle_cv, confidence, self._mask_of(needle)
            )
            if best is None:
                return None

            logger.debug(
                "pattern_found", location=(best.left, best.top), confidence=best.score
            )
            return self._to_match(best, needle_cv)

        except Exception as e:
            logger.error(f"Pattern matching failed: {e}")
            return None

    def find_all_patterns(
        self,
        haystack: Image.Image,
        needle: Image.Image,
        confidence: float = 0.9,
        grayscale: bool = False,
        limit: int | None = None,
    ) -> list[Match]:
        """Find all pattern occurrences in image.

        Of matches that overlap by half or more, only the best is returned.

        Args:
            haystack: Image to search in
            needle: Pattern to search for
            confidence: Minimum confidence threshold
            grayscale: Convert to grayscale before matching
            limit: Maximum number of matches to return, at most MAX_MATCHES

        Returns:
            MatchList of the best matches by descending confidence, with
            limit_reached set if there are more
        """
        try:
            # Convert images
            haystack_cv = self._pil_to_cv2(haystack)
            needle_cv = self._pil_to_cv2(needle)

            # Convert to grayscale if requested
            if grayscale:
                haystack_cv = cv2.cvtColor(haystack_cv, cv2.COLOR_BGR2GRAY)
                needle_cv = cv2.cvtColor(needle_cv, cv2.COLOR_BGR2GRAY)

            if not self._can_match(haystack_cv, needle_cv):
                return self._no_matches()

            # Perform template matching
            result = cv2.matchTemplate(haystack_cv, needle_cv, cv2.TM_CCOEFF_NORMED)

            h, w = needle_cv.shape[:2]
            check = ContentCheck(haystack_cv)
            check.add_image(needle_cv, self._mask_of(needle))
            matches = self._best_matches(
                [ScoreMap(result, w, h)], confidence, limit or None, check
            )

            logger.debug("patterns_found", count=len(matches), confidence=confidence)

            return matches

        except Exception as e:
            logger.error(f"Pattern matching failed: {e}")
            return self._no_matches()

    def find_features(self, image: Image.Image, method: str = "orb") -> list[Feature]:
        """Detect features in image.

        Args:
            image: Image to analyze
            method: Feature detection method

        Returns:
            List of detected features
        """
        # Get detector
        detector = self._feature_detectors.get(method.lower())
        if not detector:
            logger.warning(f"Unknown feature detector: {method}, using ORB")
            detector = self._feature_detectors["orb"]

        # Convert image
        cv_image = self._pil_to_cv2(image)
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)

        # Detect keypoints and descriptors
        keypoints, descriptors = detector.detectAndCompute(gray, None)

        # Convert to Feature objects
        features = []
        for i, kp in enumerate(keypoints):
            feature = Feature(
                x=kp.pt[0],
                y=kp.pt[1],
                size=kp.size,
                angle=kp.angle,
                response=kp.response,
                octave=kp.octave,
                descriptor=descriptors[i] if descriptors is not None else None,
            )
            features.append(feature)

        logger.debug("features_detected", count=len(features), method=method)

        return features

    def match_features(
        self, features1: list[Feature], features2: list[Feature], threshold: float = 0.7
    ) -> list[tuple[Feature, Feature]]:
        """Match features between two feature sets.

        Args:
            features1: First feature set
            features2: Second feature set
            threshold: Matching threshold

        Returns:
            List of matched feature pairs
        """
        if not features1 or not features2:
            return []

        # Extract descriptors
        desc1 = np.array(
            [f.descriptor for f in features1 if f.descriptor is not None]
        )
        desc2 = np.array(
            [f.descriptor for f in features2 if f.descriptor is not None]
        )

        if desc1.size == 0 or desc2.size == 0:
            return []

        # Select matcher based on descriptor type (float -> L2, uint8 -> Hamming)
        if desc1.dtype in (np.float32, np.float64):
            matcher = self._matcher_l2
        else:
            matcher = self._matcher_hamming

        # Match descriptors
        matches = matcher.match(desc1, desc2)

        # Filter matches by distance
        matches = sorted(matches, key=lambda x: x.distance)
        if matches:
            max_distance = matches[0].distance / threshold
            good_matches = [m for m in matches if m.distance <= max_distance]
        else:
            good_matches = []

        # Convert to feature pairs
        matched_pairs = []
        for match in good_matches:
            f1 = features1[match.queryIdx]
            f2 = features2[match.trainIdx]
            matched_pairs.append((f1, f2))

        logger.debug(
            "features_matched", count=len(matched_pairs), threshold=threshold
        )

        return matched_pairs

    def find_template_multiscale(
        self,
        haystack: Image.Image,
        needle: Image.Image,
        scales: list[float] | None = None,
        confidence: float = 0.9,
    ) -> Match | None:
        """Find pattern at multiple scales.

        Args:
            haystack: Image to search in
            needle: Pattern to search for
            scales: List of scales to try
            confidence: Minimum confidence threshold

        Returns:
            Best Match if found, None otherwise
        """
        if scales is None:
            scales = [0.5, 0.75, 1.0, 1.25, 1.5]

        best_match: Match | None = None

        try:
            haystack_cv = self._pil_to_cv2(haystack)
            needle_cv = self._pil_to_cv2(needle)
            gray_haystack = cv2.cvtColor(haystack_cv, cv2.COLOR_BGR2GRAY)
            gray_needle = cv2.cvtColor(needle_cv, cv2.COLOR_BGR2GRAY)
            mask = self._mask_of(needle)
            check = ContentCheck(gray_haystack)

            for scale in scales:
                # Resize needle
                new_width = int(needle_cv.shape[1] * scale)
                new_height = int(needle_cv.shape[0] * scale)

                if new_width < 10 or new_height < 10:
                    continue

                resized_needle = cv2.resize(gray_needle, (new_width, new_height))
                # An oversized scale is an ordinary skip, not worth a warning
                if (
                    new_height > gray_haystack.shape[0]
                    or new_width > gray_haystack.shape[1]
                ):
                    continue
                if not self._can_match(gray_haystack, resized_needle):
                    continue

                # Match template
                result = cv2.matchTemplate(
                    gray_haystack, resized_needle, cv2.TM_CCOEFF_NORMED
                )
                best = check.find_best(
                    result,
                    resized_needle,
                    confidence,
                    None if mask is None else cv2.resize(mask, (new_width, new_height)),
                )
                if best and (not best_match or best.score > best_match.confidence):
                    best_match = self._to_match(best, resized_needle)

            if best_match:
                logger.debug(
                    "multiscale_match_found",
                    confidence=best_match.confidence,
                    size=(best_match.width, best_match.height),
                )

            return best_match

        except Exception as e:
            logger.error(f"Multiscale matching failed: {e}")
            return None

    # Default DPI-common scale factors: native, inverses (template at higher DPI),
    # and common Windows/macOS scale factors.
    _DEFAULT_INVARIANT_SCALES = [1.0, 0.8, 0.667, 1.25, 1.5, 1.75, 2.0]
    _EARLY_EXIT_CONFIDENCE = 0.95

    @staticmethod
    def dpi_aware_scales(current_dpi_scale: float | None = None) -> list[float]:
        """Build a compact scale list based on the current display DPI.

        When the display DPI is known we only need to try 1.0 (native
        match) and the ratio between the template's assumed DPI (96) and
        the actual DPI.  This reduces the 7-scale default grid to 2–3
        scales, cutting invariant matching latency to ~10ms.

        Args:
            current_dpi_scale: System DPI / 96.  E.g. 1.5 for 150%.
                If *None*, attempts auto-detection on Windows.

        Returns:
            List of scale factors to try (always includes 1.0).
        """
        if current_dpi_scale is None:
            current_dpi_scale = OpenCVMatcher._detect_system_dpi_scale()

        scales = {1.0}  # always try native
        if current_dpi_scale is not None and current_dpi_scale != 1.0:
            # Template captured at current DPI, screen at 100%
            scales.add(round(1.0 / current_dpi_scale, 3))
            # Template captured at 100%, screen at current DPI
            scales.add(round(current_dpi_scale, 3))
        return sorted(scales)

    @staticmethod
    def _detect_system_dpi_scale() -> float | None:
        """Auto-detect the system DPI scale factor.

        Returns:
            DPI scale (e.g. 1.5) or None if detection fails.
        """
        import sys

        if sys.platform != "win32":
            return None
        try:
            import ctypes

            # Set DPI awareness first
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except (OSError, AttributeError):
                pass
            dpi = ctypes.windll.user32.GetDpiForSystem()
            return cast(float, dpi / 96.0)
        except (OSError, AttributeError):
            return None

    def find_template_invariant(
        self,
        haystack: Image.Image,
        needle: Image.Image,
        scales: list[float] | None = None,
        rotations: list[float] | None = None,
        confidence: float = 0.9,
        grayscale: bool = True,
    ) -> Match | None:
        """Find pattern with scale and rotation invariance.

        Performs grid search over scale*rotation combinations.
        Optimised for GUI automation: 1.0 scale tried first, early
        exit at high confidence, no rotation by default.

        Args:
            haystack: Image to search in
            needle: Pattern to search for
            scales: Scale factors to try (default: common DPI ratios)
            rotations: Rotation angles in degrees (default: [0])
            confidence: Minimum confidence threshold
            grayscale: Convert to grayscale before matching

        Returns:
            Best Match if found, None otherwise
        """
        check: ContentCheck | None = None
        best_match: Match | None = None

        for haystack_work, search in self._invariant_searches(
            haystack, needle, scales, rotations, grayscale
        ):
            check = check or ContentCheck(haystack_work)
            best = check.find_best(search.scores, search.needle, confidence, search.mask)
            if best and (not best_match or best.score > best_match.confidence):
                best_match = self._to_match(best, search.needle)

                # Early exit on near-perfect match
                if best.score >= self._EARLY_EXIT_CONFIDENCE:
                    logger.debug(
                        "invariant_early_exit",
                        scale=search.scale,
                        angle=search.angle,
                        confidence=best.score,
                    )
                    return best_match

        if best_match:
            logger.debug(
                "invariant_match_found",
                confidence=best_match.confidence,
                size=(best_match.width, best_match.height),
            )

        return best_match

    def _invariant_searches(
        self,
        haystack: Image.Image,
        needle: Image.Image,
        scales: list[float] | None,
        rotations: list[float] | None,
        grayscale: bool,
    ) -> Iterator[tuple[np.ndarray[Any, Any], _Search]]:
        """Match the pattern in each size and rotation that fits, the native size first.

        Yields:
            The haystack as it is compared, and the search
        """
        if scales is None:
            scales = self._DEFAULT_INVARIANT_SCALES
        if rotations is None:
            rotations = [0.0]

        haystack_work = self._pil_to_cv2(haystack)
        needle_work = self._pil_to_cv2(needle)
        mask = self._mask_of(needle)
        if grayscale:
            haystack_work = cv2.cvtColor(haystack_work, cv2.COLOR_BGR2GRAY)
            needle_work = cv2.cvtColor(needle_work, cv2.COLOR_BGR2GRAY)

        h_h, h_w = haystack_work.shape[:2]
        n_h, n_w = needle_work.shape[:2]

        for scale in sorted(scales, key=lambda s: abs(s - 1.0)):
            new_w = int(n_w * scale)
            new_h = int(n_h * scale)

            # Skip if resized needle is too small or larger than haystack
            if new_w < 10 or new_h < 10:
                continue
            if new_w > h_w or new_h > h_h:
                continue

            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            scaled = cv2.resize(needle_work, (new_w, new_h), interpolation=interp)
            if not self._can_match(haystack_work, scaled):
                continue
            scaled_mask = (
                None
                if mask is None
                else cv2.resize(mask, (new_w, new_h), interpolation=interp)
            )

            for angle in rotations:
                image, image_mask = scaled, scaled_mask
                if angle != 0.0:
                    image = self._rotate_template(scaled, angle)
                    if image.shape[1] > h_w or image.shape[0] > h_h:
                        continue
                    # The corners of the canvas are not part of the pattern
                    if image_mask is None:
                        image_mask = np.full((new_h, new_w), 255, np.uint8)
                    image_mask = self._rotate_template(image_mask, angle)
                scores = cv2.matchTemplate(haystack_work, image, cv2.TM_CCOEFF_NORMED)
                yield haystack_work, _Search(image, image_mask, scores, scale, angle)

    @staticmethod
    def _rotate_template(
        template: np.ndarray[Any, Any], angle: float
    ) -> np.ndarray[Any, Any]:
        """Rotate a template image around its center.

        Expands the canvas so the rotated template is fully visible.

        Args:
            template: Image to rotate.
            angle: Rotation angle in degrees (counter-clockwise).

        Returns:
            Rotated image with expanded canvas.
        """
        h, w = template.shape[:2]
        cx, cy = w / 2, h / 2
        mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)

        # Compute new bounding box size
        cos_a = abs(mat[0, 0])
        sin_a = abs(mat[0, 1])
        new_w = int(h * sin_a + w * cos_a)
        new_h = int(h * cos_a + w * sin_a)

        # Adjust the rotation matrix for the new center
        mat[0, 2] += (new_w / 2) - cx
        mat[1, 2] += (new_h / 2) - cy

        return cv2.warpAffine(template, mat, (new_w, new_h))

    def find_all_template_invariant(
        self,
        haystack: Image.Image,
        needle: Image.Image,
        scales: list[float] | None = None,
        rotations: list[float] | None = None,
        confidence: float = 0.9,
        grayscale: bool = True,
        limit: int | None = None,
    ) -> list[Match]:
        """Find all pattern occurrences with scale and rotation invariance.

        For each scale/rotation combination, extracts all matches above
        *confidence*. Of matches that overlap by half or more, at the same or at
        different scales and rotations, only the best is returned.

        Args:
            haystack: Image to search in
            needle: Pattern to search for
            scales: Scale factors to try (default: common DPI ratios)
            rotations: Rotation angles in degrees (default: [0])
            confidence: Minimum confidence threshold
            grayscale: Convert to grayscale before matching
            limit: Maximum number of matches to return, at most MAX_MATCHES

        Returns:
            MatchList sorted by confidence (highest first), with limit_reached
            set if there are more matches.
        """
        score_maps: list[ScoreMap] = []
        check: ContentCheck | None = None

        for haystack_work, search in self._invariant_searches(
            haystack, needle, scales, rotations, grayscale
        ):
            # The maps are kept until all are made, and one takes 32 MB on a
            # 3840x2160 screen
            if (search.scores >= confidence).any():
                check = check or ContentCheck(haystack_work)
                check.add_image(search.needle, search.mask)
                h, w = search.needle.shape[:2]
                score_maps.append(ScoreMap(search.scores, w, h))

        if check is None:
            return self._no_matches()
        all_matches = self._best_matches(score_maps, confidence, limit, check)

        logger.debug(
            "invariant_find_all_done",
            total_matches=len(all_matches),
        )
        return all_matches

    @staticmethod
    def _no_matches() -> list[Match]:
        # Not at the top of the module: qontinui.find imports the HAL
        from ...find.match_list import MatchList

        return MatchList([], False)

    @staticmethod
    def _best_matches(
        score_maps: list[ScoreMap],
        confidence: float,
        limit: int | None,
        check: ContentCheck,
    ) -> list[Match]:
        """Best matches that do not overlap, as a MatchList that knows if it was cut.

        The check has the patterns of the score maps, and refuses those that show
        something else.
        """
        # Not at the top of the module: qontinui.find imports the HAL
        from ...find.match_list import MatchList

        positions, limit_reached = check.find(
            score_maps,
            confidence,
            _SAME_PLACE,
            MAX_MATCHES if limit is None else min(limit, MAX_MATCHES),
        )
        matches = []
        for index, x, y, score in positions:
            w, h = score_maps[index].width, score_maps[index].height
            matches.append(
                Match(
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    confidence=score,
                    center=(x + w // 2, y + h // 2),
                )
            )
        return MatchList(matches, limit_reached)

    def compare_histograms(
        self, image1: Image.Image, image2: Image.Image, method: str = "correlation"
    ) -> float:
        """Compare histograms of two images.

        Args:
            image1: First image
            image2: Second image
            method: Comparison method

        Returns:
            Similarity score (0.0 to 1.0)
        """
        try:
            # Convert images
            cv1 = self._pil_to_cv2(image1)
            cv2_img = self._pil_to_cv2(image2)

            # Calculate histograms
            hist1 = cv2.calcHist(
                [cv1], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]
            )
            hist1 = cv2.normalize(hist1, hist1).flatten()

            hist2 = cv2.calcHist(
                [cv2_img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]
            )
            hist2 = cv2.normalize(hist2, hist2).flatten()

            # Compare histograms
            method_map = {
                "correlation": cv2.HISTCMP_CORREL,
                "chi-square": cv2.HISTCMP_CHISQR,
                "intersection": cv2.HISTCMP_INTERSECT,
                "bhattacharyya": cv2.HISTCMP_BHATTACHARYYA,
            }

            cv_method = method_map.get(method.lower(), cv2.HISTCMP_CORREL)
            similarity = cv2.compareHist(hist1, hist2, cv_method)

            # Normalize to 0-1 range
            if method.lower() == "chi-square":
                similarity = 1.0 / (1.0 + similarity)
            elif method.lower() == "bhattacharyya":
                similarity = 1.0 - min(similarity, 1.0)
            else:
                similarity = max(0.0, min(1.0, similarity))

            logger.debug("histograms_compared", method=method, similarity=similarity)

            return float(similarity)

        except Exception as e:
            logger.error(f"Histogram comparison failed: {e}")
            return 0.0
