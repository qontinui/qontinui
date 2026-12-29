"""FindOptions - Configuration for find operations.

This module handles options for FIND, EXISTS, and other image search actions.
Options can come from multiple sources with a defined priority cascade.

IMPORTANT: This is a simplified FindOptions for Python-native actions.
For JSON config actions (using SearchOptions from frontend), additional
conversion logic is needed to map all SearchOptions fields to FindOptions
or directly to the underlying find implementation.

TODO: Expand this class or create conversion utility to support:
- max_matches/min_matches
- polling configuration
- pattern options (scale_invariant, rotation_invariant, etc.)
- match adjustments
- capture_image flag

These would all follow the same cascade priority as similarity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ...model.element import Pattern, Region


def _get_default_similarity() -> float:
    """Get default similarity using proper cascade priority.

    Priority (highest to lowest):
    1. Pattern.similarity (if set on the pattern being searched)
    2. Project config (QontinuiSettings.similarity_threshold)
    3. Library default (action_defaults.FindActionDefaults.default_similarity_threshold)

    Note: This function provides the baseline. Pattern-level similarity
    is handled separately when Pattern is passed to find operations.
    """
    # Try to get project-level config first
    try:
        from ...config.settings import QontinuiSettings

        settings = QontinuiSettings()
        return settings.similarity_threshold
    except Exception:
        # Fall back to library default if project config unavailable
        pass

    # Library default (lowest priority)
    from ...config.action_defaults import get_defaults

    return get_defaults().find.default_similarity_threshold


@dataclass
class FindOptions:
    """Options for find operations.

    Used by all find operations regardless of mock/real execution.

    Similarity Priority:
    1. FindOptions.similarity (if explicitly set) - highest priority
    2. Pattern.similarity (if set on pattern)
    3. StateImage._similarity (if using StateImage)
    4. Default threshold of the configuration being run
    5. Project config (QontinuiSettings.similarity_threshold)
    6. Library default (action_defaults) - lowest priority

    Image Variant Options:
    - grayscale: Convert to grayscale before matching
    - edge_detection: Use edge detection for matching
    - scale_invariant: Enable scale-invariant template matching (DPI-aware)
    - rotation_invariant: Enable rotation-invariant template matching
    - color_tolerance: Tolerance for color differences (0-255)
    """

    # Core options
    similarity: float = field(default_factory=_get_default_similarity)
    find_all: bool = False
    any_match: bool = False
    """The patterns are variations of one target, so one match is enough: unless
    find_all is set, the others get no second search once a batch found one."""
    search_regions: list[Region] = field(default_factory=list)
    """Regions to search, empty for the whole frame. Every region that overlaps the
    captured frame is searched and the matches are merged. Relative to the monitor if
    monitor_index is given, else absolute, unless search_regions_are_absolute or
    search_regions_monitor is set.
    Mock finds use only the first."""
    search_regions_are_absolute: bool = False
    """search_regions are in absolute screen coordinates, as the regions of a
    StateImage or Pattern are, even when monitor_index is given."""
    search_regions_monitor: int | None = None
    """The monitor search_regions are relative to, where that is not decided by
    monitor_index: the regions a StateImage is configured with belong to its own
    monitor, whichever one is captured. It wins over search_regions_are_absolute."""
    collect_debug: bool = False
    monitor_index: int | None = (
        None  # Target monitor for screenshot capture (None = all monitors)
    )
    only_monitors: tuple[int, ...] = ()
    """The monitors a match has to be on when all monitors are captured, empty if
    it can be on any. Each entry is a 0-based monitor index. A negative entry is
    not allowed here: it means every monitor only in the monitors of a StateImage.
    A match can lie across the edge where two of them touch, and search regions are
    cut to the areas they make up together. No effect on a capture of one monitor, on
    an image to search, or in mock mode."""
    only_monitors_by_pattern: tuple[tuple[int, ...], ...] = ()
    """The only_monitors of each pattern of a find, in order, where they differ. They
    replace only_monitors. Empty if that one is for all patterns."""
    image: Any = None
    """Image to search instead of the screen, also in mock mode: a qontinui or PIL
    Image or a BGR numpy array. Search regions and matches are relative to its top
    left, monitor_index has no effect and the action cache is not used."""

    # Image variant options (from FindImage)
    grayscale: bool = False
    """Convert images to grayscale before matching."""

    edge_detection: bool = False
    """Apply edge detection (Canny) before matching."""

    scale_invariant: bool = False
    """Enable DPI-aware scale-invariant template matching via InvariantMatchBackend."""

    rotation_invariant: bool = False
    """Enable rotation-invariant template matching (0°, 90°, 180°, 270°)."""

    color_tolerance: int = 0
    """Tolerance for color differences (0-255). 0 means exact match."""

    # Self-healing options
    enable_healing: bool = False
    """Enable self-healing when pattern matching fails."""

    healing_context_description: str = ""
    """Description of element for healing context (e.g., 'login button')."""

    state_id: str | None = None
    """Current state machine state ID for cache key generation."""

    action_type: str | None = None
    """Type of action (click, type, etc.) for cache key and healing context."""

    # Caching options
    use_cache: bool = False
    """Check action cache before template matching."""

    store_in_cache: bool = False
    """Store successful matches in action cache."""

    # Validation options
    enable_validation: bool = False
    """Enable visual validation after successful match."""

    # BGR numpy array, like the screenshot the find takes to compare with it
    pre_screenshot: Any = None
    """Pre-action screenshot for validation (captured before action). numpy.ndarray or None."""

    # Batch matching options
    use_batch_matching: bool = True
    """Use batch multi-template matching when searching for multiple patterns.
    Set to False when patterns need different preprocessing options."""

    def __post_init__(self) -> None:
        for monitors in (self.only_monitors, *self.only_monitors_by_pattern):
            if negative := [m for m in monitors if m < 0]:
                raise ValueError(
                    f"only_monitors holds {negative}, but a monitor has an index from "
                    "0. Leave it empty for every monitor"
                )

    def of_each(self, patterns: Sequence[Pattern]) -> list[FindOptions]:
        """The options to search for each of the patterns alone.

        Raises:
            ValueError: If only_monitors_by_pattern is for another number of patterns
        """
        if not self.only_monitors_by_pattern:
            return [self] * len(patterns)
        if len(self.only_monitors_by_pattern) != len(patterns):
            raise ValueError(
                f"only_monitors_by_pattern is for {len(self.only_monitors_by_pattern)} "
                f"patterns, not {len(patterns)}"
            )
        return [
            replace(self, only_monitors=monitors, only_monitors_by_pattern=())
            for monitors in self.only_monitors_by_pattern
        ]
