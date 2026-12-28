"""Search regions - ported from Brobot framework.

Manages multiple search areas for pattern matching, supporting both
dynamic and fixed location patterns.
"""

from dataclasses import dataclass, field
from typing import Optional

from ..vision_exceptions import VisualSearchError
from .element.region import Region


@dataclass
class SearchRegions:
    """Container for defining screen regions to search within.

    Port of SearchRegions from Brobot framework. This class provides sophisticated
    control over where patterns are searched for on the screen, supporting both
    dynamic and fixed location patterns.

    Key features:
    - Multiple Regions: Supports searching in multiple rectangular areas
    - Fixed Region: Special handling for patterns that always appear in the same location
    - Dynamic Selection: Can select from available regions for load distribution

    Attributes:
        regions: List of regions to search within
        fixed_region: The fixed region for patterns that always appear in the same location
        monitor_index: The monitor all these regions are relative to
        linked_images: The StateImages whose places are search regions as well
        linked_from: The StateImage the links belong to
    """

    regions: list[Region] = field(default_factory=list)
    """The list of regions to search within."""

    fixed_region: Region | None = None
    """The fixed region is defined when an image with a fixed location is found.
    This region is then used in future FIND operations. Initialized to None to
    distinguish between 'not set' and 'explicitly set to a region'."""

    monitor_index: int | None = None
    """The 0-based monitor whose top-left the regions are relative to, or None if
    they are in absolute screen coordinates."""

    linked_images: list[str] = field(default_factory=list)
    """IDs of StateImages: wherever each of them is found is a region to search too.
    LinkedImages.place() turns them into regions just before a search."""

    linked_from: str | None = None
    """ID of the StateImage these regions are configured for, if it has links."""

    def __init__(self, other: Optional["SearchRegions | list[Region]"] = None) -> None:
        """Initialize search regions.

        Args:
            other: Another SearchRegions instance to copy from, or a list of Regions to use
        """
        self.monitor_index = None
        self.linked_images = []
        self.linked_from = None
        if other:
            if isinstance(other, list):
                self.regions = [r for r in other if r is not None]
                self.fixed_region = None
            elif isinstance(other, SearchRegions):
                self.monitor_index = other.monitor_index
                self.linked_images = list(other.linked_images)
                self.linked_from = other.linked_from
                self.regions = [
                    Region(x=r.x, y=r.y, width=r.width, height=r.height)
                    for r in other.regions
                    if r is not None
                ]
                self.fixed_region = (
                    Region(
                        x=other.fixed_region.x,
                        y=other.fixed_region.y,
                        width=other.fixed_region.width,
                        height=other.fixed_region.height,
                    )
                    if other.fixed_region
                    else None
                )
            else:
                self.regions = []
                self.fixed_region = None
        else:
            self.regions = []
            self.fixed_region = None

    def is_fixed_region_set(self) -> bool:
        """Check if the fixed region has been set.

        Returns:
            True if fixed region is defined, False otherwise
        """
        return self.fixed_region is not None

    def reset_fixed_region(self) -> None:
        """Reset the fixed region, allowing the pattern to be found anywhere."""
        self.fixed_region = None

    def set_fixed_region(self, region: Region) -> None:
        """Set the fixed region for this pattern.

        Args:
            region: The fixed region where this pattern is always found
        """
        self.fixed_region = region

    def add_search_regions(self, *regions: Region) -> "SearchRegions":
        """Add one or more regions to the search areas.

        Args:
            *regions: The region(s) to add

        Returns:
            This instance for method chaining
        """
        for region in regions:
            if region is not None:
                self.regions.append(region)
        return self

    def add_region(self, region: Region) -> "SearchRegions":
        """Add a region to the search areas.

        Args:
            region: The region to add

        Returns:
            This instance for method chaining
        """
        return self.add_search_regions(region)

    def set_regions(self, regions: list[Region]) -> None:
        """Set the search regions. They replace links to other images too.

        Args:
            regions: List of regions to use for searching. None entries are
                dropped, as in add_search_regions.
        """
        self.regions = [r for r in regions if r is not None]
        self.linked_images = []

    @property
    def unplaced_links(self) -> list[str]:
        """The linked images to find before a search. A fixed region wins over them."""
        return [] if self.fixed_region is not None else self.linked_images

    def _require_placed(self) -> None:
        if self.unplaced_links:
            raise VisualSearchError(
                "The search regions linked to "
                f"{', '.join(repr(i) for i in self.unplaced_links)} have no place yet"
            )

    def get_regions(self, fixed: bool) -> list[Region]:
        """Get the search regions based on whether the pattern has a fixed location.

        When the pattern has a fixed location:
        - If a fixed region is defined, it is returned
        - Otherwise, all search regions are returned

        A fixed region is also returned for a pattern that is not fixed if the
        regions have links, since they are never placed beside a fixed region.

        Args:
            fixed: Whether the pattern has a fixed location

        Returns:
            List of regions to search, empty for the whole screen

        Raises:
            VisualSearchError: If a region is linked to an image and not placed yet
        """
        self._require_placed()
        # A fixed region wins over links, which are never placed beside one
        if self.fixed_region is not None and (fixed or self.linked_images):
            return [self.fixed_region]

        return list(self.regions)

    def get_fixed_if_defined_or_random_region(self, fixed: bool) -> Region:
        """Get the fixed region if defined, otherwise return a random search region.

        Args:
            fixed: Whether the pattern has a fixed location

        Returns:
            A search region

        Raises:
            VisualSearchError: If a region is linked to an image and not placed yet
        """
        import random

        region_list = self.get_regions(fixed)
        if not region_list:
            return Region()  # Full screen default
        return random.choice(region_list)

    def get_regions_for_search(self) -> list[Region]:
        """Get regions for searching, with full-screen default if none are configured.

        Returns:
            List of search regions (never empty)

        Raises:
            VisualSearchError: If a region is linked to an image and not placed yet
        """
        self._require_placed()
        if self.fixed_region is not None:
            return [self.fixed_region]
        regions = [region for region in self.regions if region is not None]
        return regions or [Region()]  # Full screen default

    def clear(self) -> "SearchRegions":
        """Clear all search regions, and the links to other images.

        Returns:
            This instance for method chaining
        """
        self.regions.clear()
        self.linked_images.clear()
        return self

    def is_empty(self) -> bool:
        """Check if there are no search regions defined.

        Returns:
            True if no regions are defined, and none is linked to an image
        """
        return (
            self.fixed_region is None
            and not self.linked_images
            and all(r is None for r in self.regions)
        )

    def is_defined(self, fixed: bool) -> bool:
        """Check if regions are defined based on whether pattern has fixed position.

        Args:
            fixed: Whether the pattern has a fixed position

        Returns:
            True if fixed and fixed region is set, or if not fixed and any region is defined
        """
        if self.fixed_region is not None:
            return True
        if fixed:
            return False  # Should be fixed but the region is not defined
        return not self.is_empty()

    def get_fixed_region(self) -> Region | None:
        """Get the fixed region if defined.

        Returns:
            Fixed region if available, None otherwise
        """
        return self.fixed_region
