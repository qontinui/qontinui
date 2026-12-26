"""FindImage class - ported from Qontinui framework.

Specialized find class for image-based pattern matching.

MIGRATION NOTE: This class now uses FindOptions image variant options
to delegate image processing to the new FindAction system.
"""

from ..actions.find import FindOptions as NewFindOptions
from ..model.element import Image, Location, Region
from .find import Find
from .find_results import FindResults
from .match import Match
from .match_list import MatchList, is_cut_short
from .matches import Matches


class FindImage(Find):
    """Specialized find class for image matching.

    MIGRATION: This class now uses FindOptions image variant options
    to configure image processing in the new FindAction system.
    """

    def __init__(self, image: Image | str | None = None) -> None:
        """Initialize FindImage with optional image.

        Args:
            image: Image or path to find
        """
        super().__init__()
        if image:
            if isinstance(image, str):
                self.image(Image.from_file(image))
            else:
                self.image(image)

        # Image-specific settings (now passed to FindOptions)
        self._use_grayscale = False
        self._use_edges = False
        self._scale_invariant = False
        self._rotation_invariant = False
        self._color_tolerance = 0

    def grayscale(self, use: bool = True) -> "FindImage":
        """Enable/disable grayscale matching (fluent).

        Args:
            use: True to use grayscale matching

        Returns:
            Self for chaining
        """
        self._use_grayscale = use
        return self

    def edges(self, use: bool = True) -> "FindImage":
        """Enable/disable edge-based matching (fluent).

        Args:
            use: True to use edge detection

        Returns:
            Self for chaining
        """
        self._use_edges = use
        return self

    def scale_invariant(self, enable: bool = True) -> "FindImage":
        """Enable/disable scale-invariant matching (fluent).

        Args:
            enable: True for scale-invariant matching

        Returns:
            Self for chaining
        """
        self._scale_invariant = enable
        return self

    def rotation_invariant(self, enable: bool = True) -> "FindImage":
        """Enable/disable rotation-invariant matching (fluent).

        Args:
            enable: True for rotation-invariant matching

        Returns:
            Self for chaining
        """
        self._rotation_invariant = enable
        return self

    def color_tolerance(self, tolerance: int) -> "FindImage":
        """Set color tolerance for matching (fluent).

        Args:
            tolerance: Color tolerance value (0-255)

        Returns:
            Self for chaining
        """
        self._color_tolerance = max(0, min(255, tolerance))
        return self

    def in_region(self, region: Region) -> "FindImage":
        """Set search region (fluent).

        Args:
            region: Region to search in

        Returns:
            Self for chaining
        """
        self.search_region(region)
        return self

    def near(self, location: Location, radius: int) -> "FindImage":
        """Search near a specific location (fluent).

        Args:
            location: Center location
            radius: Search radius in pixels

        Returns:
            Self for chaining
        """
        region = Region(
            location.x - radius, location.y - radius, radius * 2, radius * 2
        )
        self.search_region(region)
        return self

    def above(self, reference: Match | Region, distance: int = 100) -> "FindImage":
        """Search above a reference (fluent).

        Args:
            reference: Reference match or region
            distance: How far above to search

        Returns:
            Self for chaining
        """
        if isinstance(reference, Match):
            ref_region = reference.region
            if ref_region is None:
                raise ValueError("Match does not have a region")
        else:
            ref_region = reference

        search_region = ref_region.above(distance)
        self.search_region(search_region)
        return self

    def below(self, reference: Match | Region, distance: int = 100) -> "FindImage":
        """Search below a reference (fluent).

        Args:
            reference: Reference match or region
            distance: How far below to search

        Returns:
            Self for chaining
        """
        if isinstance(reference, Match):
            ref_region = reference.region
            if ref_region is None:
                raise ValueError("Match does not have a region")
        else:
            ref_region = reference

        search_region = ref_region.below(distance)
        self.search_region(search_region)
        return self

    def left_of(self, reference: Match | Region, distance: int = 100) -> "FindImage":
        """Search to the left of a reference (fluent).

        Args:
            reference: Reference match or region
            distance: How far left to search

        Returns:
            Self for chaining
        """
        if isinstance(reference, Match):
            ref_region = reference.region
            if ref_region is None:
                raise ValueError("Match does not have a region")
        else:
            ref_region = reference

        search_region = ref_region.left_of(distance)
        self.search_region(search_region)
        return self

    def right_of(self, reference: Match | Region, distance: int = 100) -> "FindImage":
        """Search to the right of a reference (fluent).

        Args:
            reference: Reference match or region
            distance: How far right to search

        Returns:
            Self for chaining
        """
        if isinstance(reference, Match):
            ref_region = reference.region
            if ref_region is None:
                raise ValueError("Match does not have a region")
        else:
            ref_region = reference

        search_region = ref_region.right_of(distance)
        self.search_region(search_region)
        return self

    async def best_match(self) -> Match | None:
        """Find the best match by similarity.

        Returns:
            Best match or None
        """
        results = await self.execute()
        return results.best_match

    async def all_matches(self) -> list[Match]:
        """Find all matches as a list.

        Returns:
            List of all matches, a MatchList with limit_reached set if the
            search stopped at a limit
        """
        results = await self.find_all(True).execute()
        return MatchList(results.matches, results.limit_reached)

    async def count_matches(self) -> int:
        """Count number of matches.

        Returns:
            Number of matches found. Only the result of execute() says whether
            the search stopped at a limit (FindResults.limit_reached).
        """
        results = await self.find_all(True).execute()
        return results.count

    async def execute(self) -> FindResults:
        """Execute the find operation with image variant options.

        MIGRATION: This method overrides Find.execute() to add image
        variant options (grayscale, edge detection, etc.) to FindOptions.

        Returns:
            FindResults with matches
        """
        if not self._target:
            return FindResults.empty()

        import time

        start_time = time.time()

        # Build FindOptions with image variant options
        options = NewFindOptions(
            similarity=self._min_similarity,
            find_all=self._find_all_mode,
            timeout=self._timeout,
            collect_debug=True,
            # Image variant options
            grayscale=self._use_grayscale,
            edge_detection=self._use_edges,
            scale_invariant=self._scale_invariant,
            rotation_invariant=self._rotation_invariant,
            color_tolerance=self._color_tolerance,
        )

        # Create Matches collection
        found, sources = await self._search_regions_for(self._target, options)
        matches = Matches(found)
        limit_reached = is_cut_short(found)

        # Sort matches if configured
        if self._sort_by == "similarity":
            matches.sort_by_similarity()
        elif self._sort_by == "position":
            matches.sort_by_position()

        # Apply max matches limit
        if not self._find_all_mode and matches.size() > 0:
            first_match = matches.first
            if first_match is not None:
                matches = Matches([first_match])
        elif self._max_matches < matches.size():
            matches = Matches(matches.to_list()[: self._max_matches])
            limit_reached = True

        duration = time.time() - start_time

        return FindResults(
            matches=matches,
            pattern=self._target,
            search_region=self._region_of(matches, sources),
            duration=duration,
            screenshot=None,
            method=self._method,
            limit_reached=limit_reached,
        )

    async def highlight_matches(self, duration: float = 2.0) -> "FindImage":
        """Highlight all found matches on screen.

        Args:
            duration: How long to show highlights

        Returns:
            Self for chaining
        """
        results = await self.execute()
        for match in results.matches:
            match.highlight(duration)
        return self

    async def click_best(self) -> bool:
        """Click on the best match.

        Returns:
            True if clicked successfully
        """
        match = await self.best_match()
        if match:
            result = await match.click()
            return result.success
        return False

    async def click_all(self) -> int:
        """Click on all matches.

        Returns:
            Number of successful clicks
        """
        matches = await self.all_matches()
        successful = 0
        for match in matches:
            result = await match.click()
            if result.success:
                successful += 1
        return successful

    async def wait_and_click(self, timeout: float = 10.0) -> bool:
        """Wait for image to appear and click it.

        Args:
            timeout: Maximum wait time

        Returns:
            True if found and clicked
        """
        match = await self.wait_until_exists(timeout)
        if match:
            result = await match.click()
            return result.success
        return False

    def __str__(self) -> str:
        """String representation."""
        target_name = self._target.name if self._target else "None"
        return f"FindImage('{target_name}')"
