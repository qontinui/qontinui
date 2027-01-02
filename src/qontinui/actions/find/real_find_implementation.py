"""RealFindImplementation - Performs actual template matching.

This is the real execution implementation in model-based GUI automation.
It performs actual image finding using OpenCV template matching.

Self-Healing Integration:
When template matching fails and healing is enabled, this implementation:
1. First checks the action cache for previously healed locations
2. If cache miss, triggers VisionHealer for visual search + optional LLM healing
3. Stores successful healed locations in cache for future use
4. Optionally validates successful actions with VisualValidator
"""

import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from ...config.framework_settings import FrameworkSettings
from ...find.filters import merge_areas
from ...find.match_list import MatchList, is_cut_short
from ...find.matchers.template_matcher import TemplateMatcher
from ...find.screenshot.pure_actions_provider import PureActionsScreenshotProvider
from ...find.search_frame import Crop, crop_to_search_regions, to_bgr
from ...model.element import Pattern, Region
from ...model.match import Match as ModelMatch
from ...monitor_areas import is_inside
from ...reporting.events import EventType, emit_event
from .find_options import FindOptions
from .find_result import FindResult
from .matches import Matches
from .visual_debug import VisualDebugGenerator

if TYPE_CHECKING:
    from ...validation import ValidationResult

logger = logging.getLogger(__name__)

# The smallest size that healing tries, relative to the pattern
_SMALLEST_HEALED_SCALE = 0.8


def _fits(pattern: Pattern, image: np.ndarray, scale: float = 1.0) -> bool:
    """Whether a searched image can hold the pattern at a scale."""
    if pattern.pixel_data is None:
        return True
    height, width = (int(side * scale) for side in pattern.pixel_data.shape[:2])
    return bool(image.shape[0] >= height and image.shape[1] >= width)


def _smallest_searched_scale(options: FindOptions) -> float:
    """The smallest size that the cascade tries, relative to the pattern."""
    if not options.scale_invariant:
        return 1.0

    from ...hal.implementations.opencv_matcher import OpenCVMatcher

    return min(OpenCVMatcher.dpi_aware_scales())


def _cause(error: BaseException) -> str:
    """Describe an error. Never empty, since an empty text reads as no error."""
    return str(error) or type(error).__name__


class RealFindImplementation:
    """Performs actual template matching for find operations.

    Single Responsibility: Execute real image finding with template matching.

    Components:
    - ScreenshotProvider: Captures screen
    - TemplateMatcher: Performs OpenCV matching
    - Event emission: Emits IMAGE_RECOGNITION events
    """

    def __init__(self) -> None:
        """Initialize real implementation with components."""
        self.screenshot_provider = PureActionsScreenshotProvider()
        self.template_matcher = TemplateMatcher()
        self.visual_debug = VisualDebugGenerator()
        self._cascade_detector = self._create_cascade_detector()

    @staticmethod
    def _create_cascade_detector() -> Any:
        """Create a CascadeDetector with available backends.

        Pulls OCR engine from the HAL factory and VisionLLMClient from the
        healing subsystem when they are available, so the cascade can use
        text detection and vision-LLM backends as expensive fallbacks.

        Returns the detector or None if creation fails.
        """
        try:
            from ...find.backends.cascade import CascadeDetector

            ocr_engine = RealFindImplementation._get_ocr_engine()
            llm_client = RealFindImplementation._get_llm_client()

            return CascadeDetector(
                ocr_engine=ocr_engine,
                llm_client=llm_client,
            )
        except Exception:
            logger.debug("CascadeDetector not available, cascade fallback disabled")
            return None

    @staticmethod
    def _get_ocr_engine() -> Any:
        """Try to obtain an OCR engine from the HAL factory.

        Returns None silently if OCR is not configured or unavailable.
        """
        try:
            from ...hal.factory import HALFactory

            engine = HALFactory.get_ocr_engine()
            # Skip the null/disabled engine
            if type(engine).__name__ == "NullOCREngine":
                return None
            return engine
        except Exception:
            return None

    @staticmethod
    def _get_llm_client() -> Any:
        """Try to obtain a VisionLLMClient from the healing subsystem.

        Returns None silently if LLM healing is disabled or unavailable.
        """
        try:
            from ...healing.vision_healer import get_vision_healer

            healer = get_vision_healer()
            client = healer.config.get_client()
            # Skip the disabled client
            if type(client).__name__ == "DisabledVisionClient":
                return None
            if not client.is_available:
                return None
            return client
        except Exception:
            return None

    def _frame(self, options: FindOptions) -> Any:
        """Get the picture to search: the given image, else the screen."""
        if options.image is None:
            return self.screenshot_provider.capture(monitor=options.monitor_index)
        return to_bgr(options.image)

    def _apply_search_regions(
        self, frame: np.ndarray, options: FindOptions
    ) -> list[Crop]:
        """Crop a captured frame to the search regions of the find options."""
        return crop_to_search_regions(
            frame,
            options.search_regions,
            self.screenshot_provider if options.image is None else None,
            options.monitor_index,
            regions_are_absolute=options.search_regions_are_absolute,
            regions_monitor=options.search_regions_monitor,
            only_monitors=options.only_monitors,
        )

    def _preprocess_image(self, image: np.ndarray, options: FindOptions) -> np.ndarray:
        """Apply image preprocessing based on FindOptions.

        Args:
            image: Input image (BGR format)
            options: Find options with preprocessing flags

        Returns:
            Preprocessed image
        """
        result = image.copy()

        # Apply grayscale conversion
        if options.grayscale:
            if len(result.shape) == 3:
                result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
                # Convert back to 3-channel for consistent processing
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

        # Apply edge detection (Canny)
        if options.edge_detection:
            if len(result.shape) == 3:
                gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
            else:
                gray = result
            edges = cv2.Canny(gray, 100, 200)
            # Convert edges to 3-channel for consistent processing
            result = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        # Apply color tolerance (blur to reduce color sensitivity)
        if options.color_tolerance > 0:
            # Use bilateral filter to blur while preserving edges
            # color_tolerance maps to d parameter (larger = more blur)
            d = max(1, options.color_tolerance // 25)  # Scale 0-255 to ~0-10
            result = cv2.bilateralFilter(result, d, 75, 75)

        return result

    def _preprocess_pattern(self, pattern: Pattern, options: FindOptions) -> Pattern:
        """Apply preprocessing to pattern's pixel data.

        Creates a modified pattern with preprocessed pixel data.

        Args:
            pattern: Original pattern
            options: Find options with preprocessing flags

        Returns:
            Pattern with preprocessed pixel_data (or original if no preprocessing)
        """
        if pattern.pixel_data is None:
            return pattern

        # Check if any preprocessing is needed
        if not (
            options.grayscale or options.edge_detection or options.color_tolerance > 0
        ):
            return pattern

        # Preprocess the template
        preprocessed = self._preprocess_image(pattern.pixel_data, options)

        # Create a new pattern with preprocessed data
        # We can't modify the original pattern, so we create a shallow copy approach
        # by returning a new pattern with the same attributes but different pixel_data
        from copy import copy

        new_pattern = copy(pattern)
        # Directly set the pixel_data (this is a shallow copy, so we need to be careful)
        object.__setattr__(new_pattern, "pixel_data", preprocessed)

        return new_pattern

    async def execute(
        self,
        patterns: list[Pattern],
        options: FindOptions,
        max_concurrent: int = 15,
    ) -> list[FindResult]:
        """Execute real find operations for multiple patterns.

        When batch matching is enabled and multiple patterns are provided,
        uses BatchTemplateMatcher to search all templates against a single
        screenshot capture, each as if searched for alone. A pattern it does
        not find gets a single find, unless options.any_match makes it needless.

        Args:
            patterns: List of patterns to find
            options: Find configuration
            max_concurrent: Maximum concurrent pattern searches

        Returns:
            List of FindResults for each pattern

        Raises:
            ValueError: If max_concurrent is less than 1
        """
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent must be at least 1, not {max_concurrent}")

        if options.image is not None:
            # Cached locations are places on the screen
            options = replace(
                options, monitor_index=None, use_cache=False, store_in_cache=False
            )

        searches = list(zip(patterns, options.of_each(patterns), strict=True))

        logger.info(f"Executing find for {len(patterns)} patterns")

        # Try batch matching for multi-pattern searches
        if len(patterns) > 1 and options.use_batch_matching:
            batch_results = await self._try_batch_execute(
                patterns, options, max_concurrent
            )
            if batch_results is not None:
                return batch_results

        # Fallback: sequential per-pattern matching
        results = await self._execute_singles(searches, max_concurrent)

        # Convert exceptions to empty FindResults
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, BaseException):
                logger.error(f"Error finding pattern {patterns[i].name}: {_cause(result)}")
                final_results.append(
                    FindResult(
                        matches=Matches(),
                        found=False,
                        pattern_name=patterns[i].name,
                        duration_ms=0.0,
                        debug_data={"error": _cause(result)},
                    )
                )
            else:
                final_results.append(result)

        return final_results

    async def _execute_singles(
        self,
        searches: list[tuple[Pattern, FindOptions]],
        max_concurrent: int,
    ) -> list[FindResult | BaseException]:
        """Run single finds, at most max_concurrent at a time.

        Returns one result or raised exception per search, in order.
        """
        import asyncio

        limit = asyncio.Semaphore(max_concurrent)

        async def find(pattern: Pattern, options: FindOptions) -> FindResult:
            async with limit:
                return await asyncio.to_thread(self._execute_single, pattern, options)

        return await asyncio.gather(
            *(find(pattern, options) for pattern, options in searches),
            return_exceptions=True,
        )

    async def _try_batch_execute(
        self,
        patterns: list[Pattern],
        options: FindOptions,
        max_concurrent: int = 15,
    ) -> list[FindResult] | None:
        """Attempt batch multi-template matching.

        Captures a single screenshot and matches all patterns at once.
        Returns None if batch matching is unavailable or inappropriate,
        falling back to the sequential path.
        """
        import asyncio

        # Skip batch for options that only the single-pattern find carries out
        needs_single_find = (
            options.grayscale
            or options.edge_detection
            or options.color_tolerance > 0
            or options.rotation_invariant
            or options.use_cache
            or options.store_in_cache
            or options.enable_healing
            or options.enable_validation
            or options.collect_debug
        )
        if needs_single_find:
            logger.debug("Batch matching skipped: options require single finds")
            return None

        # The matcher keys its results by name
        if len({p.name for p in patterns}) < len(patterns):
            logger.debug("Batch matching skipped: patterns share a name")
            return None

        try:
            from ...find.matchers.batch_template_matcher import BatchTemplateMatcher
        except ImportError:
            logger.debug(
                "Batch matching unavailable: Multi-Template-Matching not installed"
            )
            return None

        start_time = time.time()
        searches = list(zip(patterns, options.of_each(patterns), strict=True))

        try:
            # Capture screenshot once
            screenshot = self._frame(options)
            capture_ms = (time.time() - start_time) * 1000

            # Converted here, so that the matcher does not do it for every area
            screenshot_array = to_bgr(screenshot)
            groups: dict[tuple[int, ...], list[tuple[Pattern, FindOptions]]] = {}
            for search in searches:
                groups.setdefault(search[1].only_monitors, []).append(search)
            areas: list[tuple[Region | None, list[Pattern]]] = []
            for group in groups.values():
                try:
                    crops = self._apply_search_regions(screenshot_array, group[0][1])
                except ValueError as e:
                    if len(groups) == 1:
                        raise
                    # The others are searched, and the single finds say why not these
                    logger.debug(f"Batch matching left out some patterns: {_cause(e)}")
                    continue
                members = [pattern for pattern, _ in group]
                areas += [
                    (area, members)
                    for image, area in crops
                    # The matcher also tries smaller patterns if scale_invariant is set
                    if options.scale_invariant or any(_fits(p, image) for p in members)
                ]

            # Run batch matching in a thread to avoid blocking
            batch_matcher = BatchTemplateMatcher(
                nms_overlap_threshold=self.template_matcher.nms_overlap_threshold,
                cross_template_nms=False,
            )

            # Use multi-scale batch matching when scale_invariant is enabled
            find_batch = (
                batch_matcher.find_all_patterns_multiscale
                if options.scale_invariant
                else batch_matcher.find_all_patterns
            )

            # The matcher takes the area in the frame's coordinates and
            # returns its matches in them too
            per_area = [
                await asyncio.to_thread(
                    find_batch,
                    screenshot_array,
                    members,
                    similarity=options.similarity,
                    search_region=(
                        (area.x, area.y, area.width, area.height) if area else None
                    ),
                )
                for area, members in areas
            ]

            total_ms = (time.time() - start_time) * 1000

            # Convert to FindResult list (preserving pattern order)
            final_results: list[FindResult] = []
            missed: list[int] = []
            for pattern in patterns:
                raw_matches_list = merge_areas(
                    [found.get(pattern.name, []) for found in per_area],
                    options.find_all,
                )
                # Convert find.match.Match to model.match.Match
                converted_list: list[ModelMatch] = []
                for fm in raw_matches_list:
                    converted_list.append(
                        ModelMatch(
                            score=(
                                fm.match_object.score
                                if hasattr(fm, "match_object")
                                else fm.similarity
                            ),
                            target=(
                                fm.match_object.target
                                if hasattr(fm, "match_object")
                                else fm.location
                            ),
                            name=pattern.name,
                        )
                    )
                if not converted_list:
                    # A single find has more to try (the cascade) and says why
                    # a pattern cannot be matched. Filled in below.
                    missed.append(len(final_results))
                    final_results.append(
                        FindResult(
                            matches=Matches(),
                            found=False,
                            pattern_name=pattern.name,
                            duration_ms=total_ms,
                        )
                    )
                    continue
                if not options.find_all:
                    converted_list = sorted(
                        converted_list, key=lambda m: m.similarity, reverse=True
                    )[:1]
                matches_list = converted_list
                matches_obj = Matches(matches_list)

                result = FindResult(
                    matches=matches_obj,
                    found=True,
                    pattern_name=pattern.name,
                    duration_ms=total_ms,
                    debug_data={
                        "batch_matching": True,
                        "multiscale": options.scale_invariant,
                        "capture_ms": capture_ms,
                        "total_patterns": len(patterns),
                    },
                    limit_reached=is_cut_short(raw_matches_list) and options.find_all,
                )

                await asyncio.to_thread(
                    self._emit_image_recognition_event,
                    pattern=pattern,
                    matches=matches_list,
                    options=options,
                    threshold=options.similarity,
                    duration_ms=total_ms,
                    debug_data=None,
                    screenshot_timestamp=start_time,
                    screenshot=screenshot,
                )

                final_results.append(result)

            if (
                options.any_match
                and not options.find_all
                and any(result.found for result in final_results)
            ):
                missed = []

            singles = await self._execute_singles(
                [searches[i] for i in missed], max_concurrent
            )
            for i, single in zip(missed, singles, strict=True):
                if isinstance(single, BaseException):
                    raise single
                final_results[i] = single

            logger.info(
                f"Batch matching completed: {len(patterns)} patterns in {total_ms:.1f}ms "
                f"(capture: {capture_ms:.1f}ms)"
            )
            return final_results

        except Exception as e:
            logger.warning(f"Batch matching failed, falling back to sequential: {_cause(e)}")
            return None

    def _execute_single(
        self,
        pattern: Pattern,
        options: FindOptions,
    ) -> FindResult:
        """Execute real find operation for a single pattern.

        This method integrates:
        1. Cache lookup - Check for cached location before expensive template matching
        2. Template matching - Standard OpenCV matching
        3. Self-healing - Fallback when template matching fails
        4. Cache storage - Store successful matches for future use
        5. Validation - Optional visual validation of results

        Args:
            pattern: Pattern to find
            options: Find configuration

        Returns:
            FindResult with actual matches from screen
        """
        logger.debug(
            f"[FIND_DEBUG] RealFindImplementation.execute() ENTRY - pattern.id={pattern.id}, pattern.name={pattern.name}"
        )
        logger.debug(
            f"[FIND_DEBUG] Pattern pixel_data is None: {pattern.pixel_data is None}"
        )
        if pattern.pixel_data is not None:
            logger.debug(
                f"[FIND_DEBUG] Pattern pixel_data shape: {pattern.pixel_data.shape}"
            )
        logger.debug(
            f"[FIND_DEBUG] FindOptions: similarity={options.similarity}, find_all={options.find_all}"
        )
        logger.debug(
            f"[FIND_DEBUG] Self-healing: enable_healing={options.enable_healing}, "
            f"use_cache={options.use_cache}, store_in_cache={options.store_in_cache}"
        )

        start_time = time.time()

        # Get debug setting from FrameworkSettings
        settings = FrameworkSettings.get_instance()
        collect_debug = options.collect_debug or settings.image_debug.emit_match_details

        logger.debug(
            f"[DEBUG_FEATURE] emit_match_details={collect_debug} for image {pattern.id}"
        )

        try:
            # Capture the whole frame and record timestamp. The search regions are
            # applied below, once, so that cached locations, matches and events
            # all use the coordinates of this frame.
            logger.debug(
                f"[FIND_DEBUG] Getting the frame to search (monitor={options.monitor_index})"
            )
            screenshot_start_time = time.time()
            screenshot = self._frame(options)
            screenshot_timestamp = screenshot_start_time  # Save for event emission
            screenshot_end_time = time.time()
            screenshot_duration = screenshot_end_time - screenshot_start_time

            logger.debug(
                f"[FIND_DEBUG] Screenshot captured - shape: {screenshot.shape if hasattr(screenshot, 'shape') else 'unknown'}"
            )
            # Log screenshot timing
            logger.debug(
                f"[TIMING] Screenshot capture took {screenshot_duration:.3f}s ({screenshot_duration * 1000:.1f}ms) for pattern {pattern.name}"
            )

            # Arrays are BGR everywhere below, like pattern pixel data
            screenshot_array = to_bgr(screenshot)

            # Everything that searches gets these crops of the frame
            crops = self._apply_search_regions(screenshot_array, options)

            # ================================================================
            # STEP 1: Try cache lookup first (if enabled)
            # ================================================================
            matches: list[ModelMatch] = []
            debug_data: dict[str, Any] | None = None
            cache_hit = False
            healed = False
            limit_reached = False
            threshold = options.similarity  # A cached match keeps this one too

            if options.use_cache:
                matches, cache_hit = self._try_cache_lookup(
                    pattern, screenshot_array, options, [area for _, area in crops]
                )
                if cache_hit:
                    logger.info(f"[FIND] Cache hit for pattern {pattern.name}")
                    debug_data = {"source": "cache"}

            # ================================================================
            # STEP 2: Template matching (if no cache hit)
            # ================================================================
            if not cache_hit:
                # The matcher fails on a crop that cannot hold the pattern, which
                # must not end the search of the others. The fallbacks get such
                # a crop too, last, if a smaller copy could be in it.
                smallest_scale = _smallest_searched_scale(options)
                usable = [
                    crop
                    for crop in crops
                    if _fits(
                        pattern, crop[0], min(smallest_scale, _SMALLEST_HEALED_SCALE)
                    )
                ]
                usable.sort(key=lambda crop: not _fits(pattern, crop[0]))
                crops = usable or crops[:1]

                # Apply image preprocessing if any variant options are enabled
                searched_crops = crops
                searched_pattern = pattern

                if (
                    options.grayscale
                    or options.edge_detection
                    or options.color_tolerance > 0
                ):
                    logger.debug(
                        f"[FIND_DEBUG] Applying preprocessing: grayscale={options.grayscale}, "
                        f"edge_detection={options.edge_detection}, color_tolerance={options.color_tolerance}"
                    )
                    # Without the alpha channel, if there is one
                    searched_crops = [
                        (self._preprocess_image(image[..., :3], options), area)
                        for image, area in crops
                    ]
                    searched_pattern = self._preprocess_pattern(pattern, options)

                fitting_crops = [
                    crop for crop in searched_crops if _fits(pattern, crop[0])
                ]
                # Whether there can only be a smaller copy, which the cascade finds
                only_smaller = not fitting_crops and bool(usable) and smallest_scale < 1

                # Perform template matching with debug support
                matching_start_time = time.time()
                if not only_smaller:
                    # If no crop can hold the pattern, the matcher says so
                    matches, debug_data = self._match_crops(
                        searched_pattern,
                        fitting_crops or searched_crops[:1],
                        options,
                        collect_debug,
                    )
                    limit_reached = is_cut_short(matches)
                matching_end_time = time.time()
                matching_duration = matching_end_time - matching_start_time

                logger.debug(
                    f"[FIND_DEBUG] Template matching returned {len(matches) if matches else 0} matches"
                )
                # Log matching timing
                logger.debug(
                    f"[TIMING] Template matching took {matching_duration:.3f}s ({matching_duration * 1000:.1f}ms) for pattern {pattern.name}"
                )

                # ================================================================
                # STEP 2b: Cascade fallback (if template matching failed)
                # ================================================================
                if not matches and self._cascade_detector is not None:
                    # One crop at a time, as each try can be a model call. The
                    # backends' confidences are not comparable, so there is no
                    # best match to look for in the other crops.
                    per_crop: list[list[ModelMatch]] = []
                    for image, area in searched_crops:
                        per_crop.append(
                            self._try_cascade_fallback(
                                searched_pattern, image, options, area
                            )
                        )
                        if per_crop[-1] and not options.find_all:
                            break
                    cascade_matches = merge_areas(per_crop, options.find_all)
                    if cascade_matches:
                        matches = cascade_matches
                        settings = pattern.match_settings
                        if settings and settings.min_confidence is not None:
                            threshold = settings.min_confidence
                        limit_reached = is_cut_short(cascade_matches)
                        if debug_data is None:
                            debug_data = {}
                        debug_data["source"] = "cascade"
                        logger.info(
                            f"[FIND] Cascade fallback succeeded for {pattern.name}"
                        )

                if only_smaller and not matches:
                    # As without scale_invariant, this fails before healing is tried:
                    # the matcher says that no crop can hold the pattern
                    self._match_crops(
                        searched_pattern, searched_crops[:1], options, collect_debug
                    )

                # ================================================================
                # STEP 3: Self-healing fallback (if template matching failed)
                # ================================================================
                if not matches and options.enable_healing:
                    logger.info(
                        f"[FIND] Template matching failed for {pattern.name}, attempting healing"
                    )
                    # One crop at a time, as each try can be a model call
                    healed_matches: list[ModelMatch] = []
                    for image, area in crops:
                        if not _fits(pattern, image, _SMALLEST_HEALED_SCALE):
                            continue
                        healed_matches = self._try_healing(
                            pattern, image, options, area
                        )
                        if healed_matches:
                            break
                    if healed_matches:
                        matches = healed_matches
                        healed = True
                        if debug_data is None:
                            debug_data = {}
                        debug_data["source"] = "healing"
                        logger.info(
                            f"[FIND] Healing succeeded for pattern {pattern.name}"
                        )

                # ================================================================
                # STEP 4: Store successful matches in cache (if enabled)
                # ================================================================
                if matches and options.store_in_cache and not cache_hit:
                    self._store_in_cache(pattern, matches[0], options)

            duration_ms = (time.time() - start_time) * 1000

            # Log total find timing
            logger.debug(
                f"[TIMING] Total FIND operation took {duration_ms:.1f}ms for pattern {pattern.name}"
            )

            # Generate visual debug image if debug mode is enabled
            visual_debug_image = None
            if collect_debug and debug_data and not cache_hit:
                logger.info("[REAL_FIND] Generating visual debug image")
                visual_debug_image = self.visual_debug.generate_debug_image(
                    screenshot=screenshot_array,
                    matches=matches,
                    debug_data=debug_data,
                    threshold=options.similarity,  # What the candidates were held to
                )
                if visual_debug_image:
                    logger.info("[REAL_FIND] Visual debug image generated successfully")
                else:
                    logger.warning(
                        "[REAL_FIND] Visual debug image generation returned None"
                    )

            # ================================================================
            # STEP 5: Optional visual validation
            # ================================================================
            validation_result = None
            if matches and options.enable_validation:
                validation_result = self._validate_match(
                    options.pre_screenshot, screenshot_array, options
                )
                if validation_result and debug_data:
                    debug_data["validation"] = {
                        "success": validation_result.success,
                        "message": validation_result.message,
                        "change_percentage": validation_result.actual_change_percentage,
                    }

            # Emit IMAGE_RECOGNITION event (this makes debug work everywhere!)
            logger.debug("[FIND_DEBUG] Calling _emit_image_recognition_event()")
            self._emit_image_recognition_event(
                pattern=pattern,
                matches=matches,
                options=options,
                threshold=threshold,
                duration_ms=duration_ms,
                debug_data=debug_data if collect_debug else None,
                visual_debug_image=visual_debug_image,
                screenshot_timestamp=screenshot_timestamp,
                screenshot=screenshot,
            )
            logger.debug("[FIND_DEBUG] _emit_image_recognition_event() completed")

            # Add source info to debug_data for transparency
            if debug_data:
                if cache_hit:
                    debug_data["match_source"] = "cache"
                elif healed:
                    debug_data["match_source"] = "healing"
                else:
                    debug_data["match_source"] = "template_matching"

            return FindResult(
                matches=Matches(matches),
                found=len(matches) > 0,
                pattern_name=pattern.name,
                duration_ms=duration_ms,
                debug_data=debug_data if collect_debug else None,
                limit_reached=limit_reached,
            )

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            logger.error(f"Error finding pattern {pattern.name}: {e}", exc_info=True)

            # Emit error event
            self._emit_image_recognition_event(
                pattern=pattern,
                matches=[],
                options=options,
                threshold=options.similarity,
                duration_ms=duration_ms,
                debug_data={"error": _cause(e)},
            )

            return FindResult(
                matches=Matches(),
                found=False,
                pattern_name=pattern.name,
                duration_ms=duration_ms,
                debug_data={"error": _cause(e)},
            )

    def _match_crops(
        self,
        pattern: Pattern,
        crops: list[Crop],
        options: FindOptions,
        collect_debug: bool,
    ) -> tuple[list[ModelMatch], dict[str, Any] | None]:
        """Match the pattern in every crop and merge the matches.

        Args:
            pattern: Pattern to find
            crops: Crops of the captured frame to search
            options: Find configuration
            collect_debug: Whether to collect debug data

        Returns:
            Tuple of (matches, debug data if collected), in frame coordinates. The
            matches have limit_reached set if the search of any crop stopped at
            its limit.
        """
        per_crop: list[list[ModelMatch]] = []
        debug_per_crop: list[dict[str, Any]] = []
        for image, area in crops:
            raw_matches, debug_data = self.template_matcher.find_matches_with_debug(
                screenshot=image,
                pattern=pattern,
                find_all=options.find_all,
                similarity=options.similarity,
                collect_debug=collect_debug,
            )
            dx, dy = (area.x, area.y) if area is not None else (0, 0)
            if debug_data:
                for top_match in debug_data.get("top_matches", []):
                    top_match["location"]["x"] += dx
                    top_match["location"]["y"] += dy
                debug_per_crop.append(debug_data)

            # Convert find.match.Match to model.match.Match
            matches: list[ModelMatch] = []
            for fm in raw_matches:
                target = (
                    fm.match_object.target
                    if hasattr(fm, "match_object")
                    else fm.location
                )
                score = (
                    fm.match_object.score
                    if hasattr(fm, "match_object")
                    else fm.similarity
                )
                if area is not None and target is not None:
                    target = replace(
                        target,
                        x=target.x + dx,
                        y=target.y + dy,
                        region=target.region and target.region.offset(dx, dy),
                    )
                matches.append(
                    ModelMatch(score=score, target=target, name=pattern.name)
                )
            per_crop.append(MatchList(matches, is_cut_short(raw_matches)))

        return (
            merge_areas(per_crop, options.find_all),
            self._merge_debug_data(debug_per_crop),
        )

    @staticmethod
    def _merge_debug_data(per_crop: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Combine the matcher's debug data of all crops.

        Args:
            per_crop: Debug data of each crop, in frame coordinates

        Returns:
            The debug data of the crop with the best candidate, with the five
            best candidates of all crops. None if there is no debug data.
        """
        if len(per_crop) < 2:
            return per_crop[0] if per_crop else None

        def confidence(top_match: dict[str, Any]) -> float:
            return float(top_match["confidence"])

        best = max(
            per_crop,
            key=lambda data: max(map(confidence, data["top_matches"]), default=-1.0),
        )
        # Overlapping crops can have the same candidate
        by_place = {
            (top["location"]["x"], top["location"]["y"]): top
            for data in per_crop
            for top in data["top_matches"]
        }
        candidates = sorted(by_place.values(), key=confidence, reverse=True)
        return {
            **best,
            "top_matches": [
                {**top, "rank": rank} for rank, top in enumerate(candidates[:5], 1)
            ],
        }

    def _emit_image_recognition_event(
        self,
        pattern: Pattern,
        matches: list,
        options: FindOptions,
        threshold: float,
        duration_ms: float,
        debug_data: dict[str, Any] | None,
        visual_debug_image: str | None = None,
        screenshot_timestamp: float | None = None,
        screenshot: Any | None = None,
    ) -> None:
        """Emit IMAGE_RECOGNITION event for runner to display.

        This event is what the runner uses to populate the Images tab.
        By emitting it for ALL find operations, debug info works everywhere.

        Args:
            pattern: Pattern that was searched for
            matches: List of Match objects found
            options: Find options used
            threshold: The least confidence of a match
            duration_ms: Time taken in milliseconds
            debug_data: Debug information dictionary
            visual_debug_image: Base64-encoded PNG image with annotated matches
            screenshot_timestamp: Unix timestamp when screenshot was captured
            screenshot: Screenshot image data (NumPy array or PIL Image) for encoding
        """
        logger.debug(
            "_emit_image_recognition_event CALLED: pattern.id=%s, pattern.name=%s, "
            "matches count=%d, found=%s",
            pattern.id,
            pattern.name,
            len(matches),
            len(matches) > 0,
        )
        # Get template size from pattern
        template_size: tuple[int, int] = (0, 0)
        if hasattr(pattern, "pixel_data") and pattern.pixel_data is not None:
            template_size = pattern.pixel_data.shape[:2][::-1]  # type: ignore[assignment]

        # Get pattern name with fallback - use pattern.id as it's the filename
        # pattern.name might be empty, but pattern.id contains the actual filename
        pattern_name = (
            pattern.name if pattern.name and pattern.name.strip() else pattern.id
        )

        logger.debug(
            f"Pattern name='{pattern.name}', id='{pattern.id}', using='{pattern_name}'"
        )

        # Build location with full region info (x, y, width, height)
        location = None
        if matches:
            region = matches[0].target.region
            location = {
                "x": region.x,
                "y": region.y,
                "width": region.width,
                "height": region.height,
            }

        # Build event data
        # Debug: Log the monitor_index value
        logger.info(
            f"[EVENT] Building event data with monitor_index={options.monitor_index}"
        )
        event_data = {
            "image_id": pattern.id,
            "pattern_name": pattern_name,
            "image_path": pattern_name,  # Frontend expects image_path for display name
            "template_size": template_size,
            "threshold": threshold,
            "found": len(matches) > 0,
            "confidence": matches[0].similarity if matches else 0.0,
            "location": location,
            "duration_ms": duration_ms,
            "screenshot_timestamp": screenshot_timestamp,  # Unix timestamp when screenshot was captured
            "monitor_index": options.monitor_index,  # Which monitor was captured (None = all monitors)
        }

        # Debug: Log that we're including screenshot_timestamp
        logger.debug(f"[EVENT] Including screenshot_timestamp: {screenshot_timestamp}")

        # Add screenshot as base64 JPEG (preserving full resolution for debugging)
        if screenshot is not None:
            logger.info(f"[EVENT] Encoding screenshot for pattern {pattern.id}")
            # Get screenshot dimensions before encoding
            import numpy as np
            from PIL import Image

            if isinstance(screenshot, Image.Image):
                screenshot_width, screenshot_height = screenshot.size
            elif isinstance(screenshot, np.ndarray):
                screenshot_height, screenshot_width = screenshot.shape[:2]
            else:
                screenshot_width, screenshot_height = 0, 0

            # Add screenshot dimensions to event data
            event_data["screenshot_size"] = (screenshot_width, screenshot_height)
            logger.debug(
                f"[EVENT] Screenshot dimensions: {screenshot_width}x{screenshot_height}"
            )

            screenshot_image = self._encode_screenshot(screenshot)
            if screenshot_image:
                logger.info(
                    f"[EVENT] Screenshot encoded successfully, length={len(screenshot_image)}"
                )
                event_data["screenshot_base64"] = screenshot_image
            else:
                logger.warning(
                    f"[EVENT] Screenshot encoding returned None for pattern {pattern.id}"
                )

        # Add template image as separate base64 PNG
        if hasattr(pattern, "pixel_data") and pattern.pixel_data is not None:
            logger.info(f"[EVENT] Encoding template image for pattern {pattern.id}")
            template_image = self._encode_template_image(pattern.pixel_data)
            if template_image:
                logger.info(
                    f"[EVENT] Template image encoded successfully, length={len(template_image)}"
                )
                event_data["template_image"] = template_image
                event_data["image_data"] = (
                    template_image  # Frontend expects image_data for template display
                )
            else:
                logger.warning(
                    f"[EVENT] Template image encoding returned None for pattern {pattern.id}"
                )

        # Add matched region crop from screenshot for debugging false positives
        if screenshot is not None and matches and location:
            logger.info(f"[EVENT] Extracting matched region for pattern {pattern.id}")
            matched_region_image = self._encode_matched_region(
                screenshot, location, pattern.pixel_data
            )
            if matched_region_image:
                logger.info(
                    f"[EVENT] Matched region encoded successfully, length={len(matched_region_image)}"
                )
                event_data["matched_region_image"] = matched_region_image
            else:
                logger.warning(
                    f"[EVENT] Matched region encoding returned None for pattern {pattern.id}"
                )

        # Add debug data if available
        if debug_data:
            event_data["debug"] = debug_data

        # Add visual debug image if available
        if visual_debug_image:
            event_data["visual_debug_image"] = visual_debug_image
            event_data["debug_visual_base64"] = (
                visual_debug_image  # Alias for spec compliance
            )

        # Add timestamp
        event_data["timestamp"] = time.time()

        # Emit MATCH_ATTEMPTED event (EventTranslator listens for this)
        logger.debug(
            f"[FIND_DEBUG] Emitting MATCH_ATTEMPTED event for pattern {pattern.id}"
        )

        logger.debug(
            "About to call emit_event(%s, ...): event_data keys=%s",
            EventType.MATCH_ATTEMPTED,
            list(event_data.keys()),
        )

        emit_event(EventType.MATCH_ATTEMPTED, event_data)

        logger.info(
            f"[EventTranslator] MATCH_ATTEMPTED event emitted successfully for pattern {pattern.id}"
        )

    def _encode_template_image(self, template: Any) -> str | None:
        """Encode template as base64 PNG for display.

        Args:
            template: Template image data (PIL Image or NumPy array)

        Returns:
            Base64-encoded PNG string, or None on error
        """
        try:
            import base64

            import cv2
            import numpy as np
            from PIL import Image

            # Convert PIL Image to NumPy if needed
            if isinstance(template, Image.Image):
                template = np.array(template)
                template = cv2.cvtColor(template, cv2.COLOR_RGB2BGR)

            # Validate
            if template is None or template.size == 0:
                return None

            # Scale template for visibility (minimum 100px on larger dimension)
            t_h, t_w = template.shape[:2]
            min_display_size = 100
            max_display_size = 200

            scale_factor = 1.0
            larger_dimension = max(t_w, t_h)

            if larger_dimension < min_display_size:
                scale_factor = min_display_size / larger_dimension
            elif larger_dimension > max_display_size:
                scale_factor = max_display_size / larger_dimension

            if scale_factor != 1.0:
                new_w = int(t_w * scale_factor)
                new_h = int(t_h * scale_factor)
                interpolation = (
                    cv2.INTER_CUBIC if scale_factor > 1.0 else cv2.INTER_AREA
                )
                template = cv2.resize(
                    template, (new_w, new_h), interpolation=interpolation
                )

            # Encode as PNG
            success, buffer = cv2.imencode(".png", template)
            if not success:
                return None

            # Convert to base64
            png_bytes = buffer.tobytes()
            base64_str = base64.b64encode(png_bytes).decode("utf-8")

            return base64_str

        except Exception as e:
            logger.error(f"Failed to encode template image: {e}")
            return None

    def _encode_screenshot(self, screenshot: Any) -> str | None:
        """Encode screenshot as base64 JPEG for display, preserving original dimensions.

        Unlike _encode_template_image which scales down to 200px for templates,
        this method preserves the full screenshot resolution for debugging purposes.
        Uses JPEG with quality 85 to reduce size while maintaining visual fidelity.

        Args:
            screenshot: Screenshot image data (PIL Image or NumPy array)

        Returns:
            Base64-encoded JPEG string, or None on error
        """
        try:
            import base64

            import cv2
            import numpy as np
            from PIL import Image

            # Convert PIL Image to NumPy if needed
            if isinstance(screenshot, Image.Image):
                screenshot = np.array(screenshot)
                screenshot = cv2.cvtColor(screenshot, cv2.COLOR_RGB2BGR)

            # Validate
            if screenshot is None or screenshot.size == 0:
                return None

            # Log original dimensions
            s_h, s_w = screenshot.shape[:2]
            logger.debug(
                f"[SCREENSHOT] Encoding screenshot with original size: {s_w}x{s_h}"
            )

            # Encode as JPEG with quality 85 for reasonable file size
            # JPEG is much smaller than PNG for photos/screenshots
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, 85]
            success, buffer = cv2.imencode(".jpg", screenshot, encode_params)
            if not success:
                return None

            # Convert to base64
            jpeg_bytes = buffer.tobytes()
            base64_str = base64.b64encode(jpeg_bytes).decode("utf-8")

            logger.debug(
                f"[SCREENSHOT] Encoded screenshot: {s_w}x{s_h} -> {len(base64_str)} chars base64"
            )

            return base64_str

        except Exception as e:
            logger.error(f"Failed to encode screenshot: {e}")
            return None

    def _encode_matched_region(
        self, screenshot: Any, location: dict, template: Any
    ) -> str | None:
        """Extract and encode the matched region from the screenshot.

        This crops the screenshot at the match location and encodes it as a base64 PNG
        for side-by-side comparison with the template image, helping debug false positives.

        Args:
            screenshot: Screenshot image data (PIL Image or NumPy array)
            location: Dictionary with x, y, width, height of the match
            template: Template image data to determine crop dimensions if width/height not in location

        Returns:
            Base64-encoded PNG string, or None on error
        """
        try:
            import base64

            import cv2
            import numpy as np
            from PIL import Image

            # Convert PIL Image to NumPy if needed
            if isinstance(screenshot, Image.Image):
                screenshot = np.array(screenshot)
                screenshot = cv2.cvtColor(screenshot, cv2.COLOR_RGB2BGR)

            # Validate
            if screenshot is None or screenshot.size == 0:
                return None

            s_h, s_w = screenshot.shape[:2]

            # Get crop dimensions
            x = int(location.get("x", 0))
            y = int(location.get("y", 0))
            width = int(location.get("width", 0))
            height = int(location.get("height", 0))

            # If width/height not available, try to get from template
            if (width == 0 or height == 0) and template is not None:
                if isinstance(template, np.ndarray):
                    height, width = template.shape[:2]
                elif isinstance(template, Image.Image):
                    width, height = template.size

            # Ensure we have valid dimensions
            if width <= 0 or height <= 0:
                logger.warning(f"[MATCHED_REGION] Invalid dimensions: {width}x{height}")
                return None

            # Clamp to screenshot boundaries
            x = max(0, min(x, s_w - 1))
            y = max(0, min(y, s_h - 1))
            x2 = min(x + width, s_w)
            y2 = min(y + height, s_h)

            # Extract the matched region
            matched_region = screenshot[y:y2, x:x2]

            if matched_region.size == 0:
                logger.warning(
                    f"[MATCHED_REGION] Empty crop at ({x}, {y}) size {width}x{height}"
                )
                return None

            # Scale for visibility (same logic as template)
            m_h, m_w = matched_region.shape[:2]
            min_display_size = 100
            max_display_size = 200

            scale_factor = 1.0
            larger_dimension = max(m_w, m_h)

            if larger_dimension < min_display_size:
                scale_factor = min_display_size / larger_dimension
            elif larger_dimension > max_display_size:
                scale_factor = max_display_size / larger_dimension

            if scale_factor != 1.0:
                new_w = int(m_w * scale_factor)
                new_h = int(m_h * scale_factor)
                interpolation = (
                    cv2.INTER_CUBIC if scale_factor > 1.0 else cv2.INTER_AREA
                )
                matched_region = cv2.resize(
                    matched_region, (new_w, new_h), interpolation=interpolation
                )

            # Encode as PNG
            success, buffer = cv2.imencode(".png", matched_region)
            if not success:
                return None

            # Convert to base64
            png_bytes = buffer.tobytes()
            base64_str = base64.b64encode(png_bytes).decode("utf-8")

            logger.debug(
                f"[MATCHED_REGION] Encoded matched region: {m_w}x{m_h} -> {len(base64_str)} chars base64"
            )

            return base64_str

        except Exception as e:
            logger.error(f"Failed to encode matched region: {e}")
            return None

    # ========================================================================
    # Self-Healing Integration Methods
    # ========================================================================

    def _try_cache_lookup(
        self,
        pattern: Pattern,
        screenshot: np.ndarray,
        options: FindOptions,
        search_areas: list[Region | None],
    ) -> tuple[list[ModelMatch], bool]:
        """Try to get cached location before template matching.

        Args:
            pattern: Pattern to look up
            screenshot: Current screenshot for cache validation
            options: Find options with cache settings
            search_areas: Searched parts of the screenshot, None for all of
                it. A cached location that is inside none of them is a miss.

        Returns:
            Tuple of (matches_list, cache_hit). If cache_hit is True,
            the matches_list contains the cached match. If False, list is empty.
        """
        if not options.use_cache:
            return [], False

        try:
            from ...cache import get_action_cache

            cache = get_action_cache()

            # Build cache key
            key = cache.build_key(
                pattern=pattern,
                state_id=options.state_id,
                action_type=options.action_type,
            )

            # Try to get cached entry
            result = cache.try_get(key, screenshot, pattern)

            if result.hit and result.entry:
                # Convert cached coordinates to Match object
                from ...model.element.location import Location

                coords = result.entry.coordinates
                region = Region(
                    x=coords.region_x,
                    y=coords.region_y,
                    width=coords.region_width,
                    height=coords.region_height,
                )

                # The cache key has no region, so check it here
                if not any(
                    area is None or is_inside(region, area) for area in search_areas
                ):
                    logger.debug(
                        f"[CACHE_MISS] Cached location for pattern {pattern.name} "
                        "is outside the search regions"
                    )
                    return [], False

                # Create match using cached data - Match uses score and target (Location)
                match = ModelMatch(
                    score=result.entry.confidence,
                    target=Location(x=coords.x, y=coords.y, region=region),
                )

                logger.info(
                    f"[CACHE_HIT] Found cached location for pattern {pattern.name} "
                    f"at ({coords.x}, {coords.y})"
                )
                return [match], True

            logger.debug(
                f"[CACHE_MISS] No valid cache entry for pattern {pattern.name}"
            )
            return [], False

        except Exception as e:
            logger.warning(f"[CACHE_ERROR] Failed to check cache: {e}")
            return [], False

    def _try_cascade_fallback(
        self,
        pattern: Pattern,
        screenshot: Any,
        options: FindOptions,
        search_area: Region | None = None,
    ) -> list[ModelMatch]:
        """Try cascade detection backends when template matching fails.

        Runs the CascadeDetector which tries progressively more expensive
        backends (feature, edge, invariant, etc.). The template backend
        will be tried again but short-circuits quickly (~20ms) at the same
        threshold, so the real value is in the subsequent backends.

        Args:
            pattern: Pattern that failed template matching, preprocessed like
                the screenshot.
            screenshot: Image to search (any format accepted by backends),
                already cropped to the search region.
            options: Find options.
            search_area: Part of the full frame that the image covers, None
                for all of it. Returned matches use full frame coordinates.

        Returns:
            List of ModelMatch from cascade (empty if it found nothing or failed), with
            limit_reached set if the backend stopped at its limit.
        """
        if self._cascade_detector is None:
            return []

        try:
            from ...model.element.location import Location

            config: dict[str, Any] = {
                "needle_type": "template",
                "min_confidence": options.similarity,
                "find_all": options.find_all,
                # The image is already cropped: most backends ignore this key
                "search_region": None,
            }

            # Use pattern-level match_settings if available
            match_settings = getattr(pattern, "match_settings", None)
            if match_settings is not None:
                config["match_settings"] = match_settings

            # Route scale/rotation-invariant requests to the invariant backend
            if options.scale_invariant or options.rotation_invariant:
                from ...find.backends.cascade import MatchSettings

                # Create a fresh MatchSettings to avoid mutating the pattern's
                # shared match_settings object.
                ms = MatchSettings(
                    preferred_backend="invariant_template",
                    min_confidence=(
                        match_settings.min_confidence if match_settings else None
                    ),
                    max_backends=match_settings.max_backends if match_settings else 5,
                    search_region=(
                        match_settings.search_region if match_settings else None
                    ),
                )
                if options.rotation_invariant:
                    config["invariant_rotations"] = [0.0, 90.0, 180.0, 270.0]
                config["match_settings"] = ms

            results = self._cascade_detector.find(pattern, screenshot, config)
            if not results:
                return []

            matches: list[ModelMatch] = []
            for dr in results:
                region = Region(x=dr.x, y=dr.y, width=dr.width, height=dr.height)
                cx, cy = dr.center
                if search_area is not None:
                    region = region.offset(search_area.x, search_area.y)
                    cx, cy = cx + search_area.x, cy + search_area.y
                    # Backends that estimate a box can overshoot the image
                    if not is_inside(region, search_area):
                        continue
                match = ModelMatch(
                    score=dr.confidence,
                    target=Location(x=cx, y=cy, region=region),
                    name=pattern.name,
                )
                matches.append(match)

            matches.sort(key=lambda m: m.score, reverse=True)
            return MatchList(
                matches, any(dr.metadata.get("limit_reached") for dr in results)
            )

        except Exception as e:
            # The template match did complete, so its result stands
            logger.warning(f"[CASCADE] Cascade fallback failed: {e}")
            return []

    def _try_healing(
        self,
        pattern: Pattern,
        screenshot: np.ndarray,
        options: FindOptions,
        search_area: Region | None = None,
    ) -> list[ModelMatch]:
        """Try self-healing when template matching fails.

        Args:
            pattern: Pattern that failed to match
            screenshot: Image to search, already cropped to the search region
            options: Find options with healing settings
            search_area: Part of the full frame that the image covers, None
                for all of it. Returned matches use full frame coordinates.

        Returns:
            List of matches from healing (empty if healing failed)
        """
        if not options.enable_healing:
            return []

        try:
            from ...healing import HealingContext, HealingStrategy, get_vision_healer

            healer = get_vision_healer()

            # Build healing context
            description = options.healing_context_description or pattern.name
            context = HealingContext(
                original_description=description,
                action_type=options.action_type,
                failure_reason="Template matching failed - no matches above threshold",
                state_id=options.state_id,
            )

            # Get pattern pixel data for visual search
            pattern_pixels = (
                pattern.pixel_data if pattern.pixel_data is not None else None
            )

            # Attempt healing
            logger.info(
                f"[HEALING] Attempting to heal failed lookup for '{description}'"
            )
            result = healer.heal(screenshot, context, pattern_pixels)

            if result.success and result.location:
                logger.info(
                    f"[HEALING_SUCCESS] Found element via {result.strategy.value} "
                    f"at ({result.location.x}, {result.location.y}) "
                    f"confidence={result.location.confidence:.3f}"
                )

                # Convert healed location to Match
                from ...model.element.location import Location

                loc = result.location
                region = Region(
                    x=loc.region[0] if loc.region else loc.x,
                    y=loc.region[1] if loc.region else loc.y,
                    width=loc.region[2] if loc.region else 1,
                    height=loc.region[3] if loc.region else 1,
                )
                if result.strategy == HealingStrategy.UIA_SELECTOR:
                    if options.image is not None:
                        logger.warning(
                            f"[HEALING_FAILED] '{description}' was found on the "
                            "screen, not in the image to search"
                        )
                        return []
                    # The accessibility tree uses absolute screen coordinates
                    origin_x, origin_y = self.screenshot_provider.frame_origin(
                        options.monitor_index
                    )
                    region = region.offset(-origin_x, -origin_y)
                elif search_area is not None:
                    region = region.offset(search_area.x, search_area.y)
                height, width = screenshot.shape[:2]
                if not is_inside(region, search_area or Region(0, 0, width, height)):
                    logger.warning(
                        f"[HEALING_FAILED] Healed location for '{description}' "
                        "is outside the searched area"
                    )
                    return []

                # Create match - Match uses score and target (Location)
                match = ModelMatch(
                    score=loc.confidence,
                    target=Location(
                        x=region.x + region.width // 2,
                        y=region.y + region.height // 2,
                        region=region,
                    ),
                )

                # Store in cache if enabled
                if options.store_in_cache:
                    self._store_in_cache(pattern, match, options)

                return [match]

            logger.warning(
                f"[HEALING_FAILED] Could not heal lookup for '{description}': {result.message}"
            )
            return []

        except Exception as e:
            logger.error(f"[HEALING_ERROR] Healing failed with exception: {e}")
            return []

    def _store_in_cache(
        self,
        pattern: Pattern,
        match: ModelMatch,
        options: FindOptions,
    ) -> None:
        """Store successful match in action cache.

        Args:
            pattern: Pattern that was found
            match: Match result to cache
            options: Find options with cache settings
        """
        if not options.store_in_cache:
            return

        try:
            from ...cache import get_action_cache

            cache = get_action_cache()

            # Match.region property can return None
            region = match.region
            if region is None:
                logger.warning(
                    f"[CACHE_STORE_ERROR] Cannot cache match without region for {pattern.name}"
                )
                return

            # Build cache key
            key = cache.build_key(
                pattern=pattern,
                state_id=options.state_id,
                action_type=options.action_type,
            )

            # Get center coordinates
            center_x = region.x + region.width // 2
            center_y = region.y + region.height // 2

            # Store in cache
            success = cache.store(
                key=key,
                coordinates=(center_x, center_y),
                region=region,
                confidence=match.similarity,
                pattern=pattern,
            )

            if success:
                logger.info(
                    f"[CACHE_STORE] Cached match for pattern {pattern.name} "
                    f"at ({center_x}, {center_y})"
                )

        except Exception as e:
            logger.warning(f"[CACHE_STORE_ERROR] Failed to store in cache: {e}")

    def _validate_match(
        self,
        pre_screenshot: np.ndarray | None,
        post_screenshot: np.ndarray,
        options: FindOptions,
    ) -> "ValidationResult | None":
        """Validate that the action produced expected visual change.

        Args:
            pre_screenshot: Screenshot before action (from options)
            post_screenshot: Screenshot after action
            options: Find options with validation settings

        Returns:
            ValidationResult if validation was performed, None otherwise
        """
        if not options.enable_validation or pre_screenshot is None:
            return None

        try:
            from ...validation import get_visual_validator

            validator = get_visual_validator()

            # Validate with default expectation (any change)
            result = validator.validate(pre_screenshot, post_screenshot)

            if result.success:
                logger.debug(
                    f"[VALIDATION_SUCCESS] Visual change detected: "
                    f"{result.actual_change_percentage:.2f}%"
                )
            else:
                logger.warning(
                    f"[VALIDATION_WARNING] No visual change detected: {result.message}"
                )

            return result

        except Exception as e:
            logger.warning(f"[VALIDATION_ERROR] Validation failed: {e}")
            return None
