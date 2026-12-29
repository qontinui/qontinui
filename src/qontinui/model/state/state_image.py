"""StateImage - ported from Qontinui framework.

Images associated with states for identification.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import zip_longest
from typing import TYPE_CHECKING, Any

from ..element import Image, Pattern, Region
from ..search_regions import SearchRegions
from .action_history import ActionHistory

if TYPE_CHECKING:
    from qontinui.model.state.state import State


class SearchMode(StrEnum):
    """Search mode for finding images.

    Determines whether to use template matching or RAG-based semantic search.
    """

    DEFAULT = "default"  # Use project default
    RAG = "rag"  # Use RAG/semantic search
    TEMPLATE = "template"  # Use traditional template matching


class MultiPatternMode(StrEnum):
    """How to search when StateImage has multiple patterns.

    For RAG search, patterns can be searched individually or combined
    into a single vector for similarity matching.
    """

    ALL = "all"  # Search each pattern separately
    COMBINED = "combined"  # Search using combined/averaged vector


def image_name(image: Any) -> str:
    """Name an image in a message. A registered value may be no Image at all, which
    building its pattern reports."""
    return getattr(image, "name", None) or type(image).__name__


@dataclass
class StateImage:
    """Image associated with a state.

    Port of StateImage from Qontinui framework class.
    Represents an image that helps identify a state.
    """

    image: Image | Pattern
    name: str | None = None
    owner_state: State | None = None

    # Further visual variations, set by the navigation config loader. They are
    # searched through `variations` or `patterns`; get_pattern() gives the primary
    # image only.
    additional_images: Sequence[Image | Pattern] = field(default_factory=list)

    # Monitors this image is on (0-based, [-1] = all), empty if not configured, and
    # the registry IDs of the variations, in their order. Set by the same loader.
    monitors: list[int] = field(default_factory=list)
    image_ids: Sequence[str] = field(default_factory=list)

    # ID in the configuration, which search regions of other images can be linked to.
    # Set by the same loader, None if it has none.
    config_id: str | None = None

    # Image properties
    _fixed: bool = False  # If true, always appears in same location
    _shared: bool = False  # If true, can appear in multiple states
    _probability: float = 1.0  # Probability this image appears in state

    # Search configuration
    _search_region: Region | None = None
    _search_regions: SearchRegions | None = (
        None  # SearchRegions associated with this StateImage
    )

    # RAG search configuration
    _search_mode: SearchMode = SearchMode.DEFAULT
    _rag_multi_pattern_mode: MultiPatternMode = MultiPatternMode.ALL

    # Similarity threshold for this state image
    #
    # Similarity Priority Cascade (highest to lowest):
    # 1. FindOptions.similarity (action-level, explicit) - HIGHEST
    # 2. Pattern.similarity (image-level override)
    # 3. StateImage._similarity (THIS LEVEL - from JSON config)
    # 4. recognition.defaultThreshold of the configuration, if its file sets it
    # 5. QontinuiSettings.similarity_threshold (project config = 0.85)
    # 6. Library default (action_defaults = 0.7) - LOWEST
    #
    # This value is applied to Patterns created from this StateImage (via get_pattern())
    # only if the Pattern doesn't already have its own similarity set. None means
    # not set, which leaves the choice to the levels below.
    _similarity: float | None = None

    # Cascade detection settings (optional per-target overrides)
    _match_settings: Any = None  # MatchSettings from find.backends.cascade

    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)

    # Action history for integration testing
    action_history: ActionHistory = field(default_factory=ActionHistory)

    # Screenshot IDs for pixel stability analysis
    screenshot_ids: list[str] = field(default_factory=list)

    @property
    def screenshots(self) -> list[str]:
        """Get screenshot IDs as property.

        Returns:
            List of screenshot IDs
        """
        return self.screenshot_ids

    def __post_init__(self):
        """Initialize StateImage properties."""
        if self.name is None:
            if isinstance(self.image, Pattern):
                self.name = self.image.name
            elif isinstance(self.image, Image):
                self.name = self.image.name

    def get_pattern(self) -> Pattern:
        """Get pattern for finding with proper similarity cascade.

        Similarity Priority:
        1. Pattern.similarity (if already set) - respects pattern-level override
        2. StateImage._similarity (this level) - applies if pattern has no similarity
        3. Lower priorities handled by FindOptions

        Returns:
            Pattern object with appropriate configuration
        """
        return self.to_pattern(self.image)

    def to_pattern(self, image: Image | Pattern) -> Pattern:
        """Apply this StateImage's search configuration to one of its images.

        The pattern carries the owner state's name. A Pattern given as the image
        may belong to other StateImages too, so the name and the search regions
        go on a copy of it. Its own search regions win over this StateImage's.
        """
        owner = self.owner_state_name or None
        if isinstance(image, Pattern):
            pattern = copy.copy(image)
            pattern.owner_state_name = owner or image.owner_state_name
        else:
            pattern = Pattern.from_image(image)
            pattern.owner_state_name = owner

        # Apply StateImage similarity only if Pattern doesn't have its own
        # This respects the similarity priority hierarchy
        if pattern.similarity is None and self._similarity is not None:
            pattern = pattern.with_similarity(self._similarity)

        pattern.search_regions = SearchRegions(self.regions_of(image))

        # Apply cascade match_settings if set on this StateImage
        if self._match_settings is not None and pattern.match_settings is None:
            pattern.match_settings = self._match_settings

        return pattern

    def regions_of(self, image: Image | Pattern) -> SearchRegions:
        """Get the regions one of the images is searched in: its own, else those of
        this StateImage. Empty for the whole screen."""
        if isinstance(image, Pattern) and not image.search_regions.is_empty():
            return image.search_regions
        if self._search_regions is not None and not self._search_regions.is_empty():
            return self._search_regions
        return SearchRegions([self._search_region] if self._search_region else None)

    def set_fixed(self, fixed: bool = True) -> StateImage:
        """Set whether image is fixed in position (fluent).

        Args:
            fixed: True if image is fixed

        Returns:
            Self for chaining
        """
        self._fixed = fixed
        return self

    def set_shared(self, shared: bool = True) -> StateImage:
        """Set whether image is shared across states (fluent).

        Args:
            shared: True if image is shared

        Returns:
            Self for chaining
        """
        self._shared = shared
        return self

    def set_probability(self, probability: float) -> StateImage:
        """Set probability that image appears (fluent).

        Args:
            probability: Probability (0.0 to 1.0)

        Returns:
            Self for chaining
        """
        self._probability = max(0.0, min(1.0, probability))
        return self

    def set_search_region(self, region: Region) -> StateImage:
        """Set search region (fluent).

        Args:
            region: Region to search in

        Returns:
            Self for chaining
        """
        self._search_region = region
        return self

    def set_similarity(self, similarity: float) -> StateImage:
        """Set similarity threshold (fluent).

        Args:
            similarity: Similarity (0.0 to 1.0)

        Returns:
            Self for chaining
        """
        self._similarity = max(0.0, min(1.0, similarity))
        return self

    def set_match_settings(self, match_settings: Any) -> StateImage:
        """Set cascade detection settings (fluent).

        Args:
            match_settings: MatchSettings instance from find.backends.cascade.

        Returns:
            Self for chaining
        """
        self._match_settings = match_settings
        return self

    def set_search_regions(self, search_regions: SearchRegions) -> StateImage:
        """Set search regions for this image (fluent).

        Args:
            search_regions: SearchRegions to use for finding this image

        Returns:
            Self for chaining
        """
        self._search_regions = search_regions
        return self

    def set_search_mode(self, mode: SearchMode | str) -> StateImage:
        """Set search mode for this image (fluent).

        Args:
            mode: SearchMode enum or string value ("default", "rag", "template")

        Returns:
            Self for chaining
        """
        if isinstance(mode, str):
            self._search_mode = SearchMode(mode)
        else:
            self._search_mode = mode
        return self

    def set_rag_multi_pattern_mode(self, mode: MultiPatternMode | str) -> StateImage:
        """Set RAG multi-pattern mode for this image (fluent).

        Args:
            mode: MultiPatternMode enum or string value ("all", "combined")

        Returns:
            Self for chaining
        """
        if isinstance(mode, str):
            self._rag_multi_pattern_mode = MultiPatternMode(mode)
        else:
            self._rag_multi_pattern_mode = mode
        return self

    @property
    def search_regions(self) -> SearchRegions | None:
        """Get search regions for this image."""
        return self._search_regions

    @property
    def search_mode(self) -> SearchMode:
        """Get search mode for this image."""
        return self._search_mode

    @property
    def rag_multi_pattern_mode(self) -> MultiPatternMode:
        """Get RAG multi-pattern mode for this image."""
        return self._rag_multi_pattern_mode

    @property
    def uses_rag(self) -> bool:
        """Check if this image uses RAG search.

        Returns:
            True if search_mode is RAG
        """
        return self._search_mode == SearchMode.RAG

    @property
    def is_fixed(self) -> bool:
        """Check if image is fixed in position."""
        return self._fixed

    @property
    def is_shared(self) -> bool:
        """Check if image is shared across states."""
        return self._shared

    @property
    def probability(self) -> float:
        """Get probability that image appears."""
        return self._probability

    @property
    def patterns(self) -> list[Pattern]:
        """Get the patterns of every variation of this image, primary first.

        Returns:
            get_pattern() followed by one pattern per additional image
        """
        return [self.to_pattern(image) for image in self.variations]

    @property
    def variations(self) -> list[Image | Pattern]:
        """Every variation of this image, primary first."""
        return [self.image, *self.additional_images]

    @property
    def owner_state_name(self) -> str:
        """Get owner state name as a property.

        Returns:
            Owner state name or empty string
        """
        return self.owner_state.name if self.owner_state else ""

    def get_name(self) -> str:
        """Get the name of this state image.

        Returns:
            Name or empty string
        """
        return self.name or ""

    def build_patterns(self) -> tuple[list[tuple[Pattern, str | None]], list[str]]:
        """Get a pattern for each image that has one, and why the others do not.

        Each comes with the ID of its image, None if the image has none.

        For searches where one unusable variation must not hide the others.
        """
        patterns: list[tuple[Pattern, str | None]] = []
        errors: list[str] = []
        images = self.variations
        for image, image_id in zip_longest(images, self.image_ids[: len(images)]):
            try:
                patterns.append((self.to_pattern(image), image_id))
            except Exception as e:
                errors.append(f"image '{image_name(image)}': {type(e).__name__}: {e}")
        return patterns, errors

    def get_patterns(self) -> list[Pattern]:
        """Get patterns for finding this image.

        Returns:
            List containing the pattern
        """
        return self.patterns

    def get_owner_state_name(self) -> str:
        """Get the owner state name.

        Returns:
            Owner state name or empty string
        """
        return self.owner_state_name

    def get_all_match_snapshots(self) -> list[Any]:
        """Get all match snapshots for this state image.

        Returns:
            List of match snapshots
        """
        # This would typically return historical match data
        # For now, return empty list
        return []

    def __str__(self) -> str:
        """String representation."""
        state_name = self.owner_state.name if self.owner_state else "None"
        return f"StateImage('{self.name}' in state '{state_name}')"

    def __repr__(self) -> str:
        """Developer representation."""
        return f"StateImage(name='{self.name}', fixed={self._fixed}, shared={self._shared})"
