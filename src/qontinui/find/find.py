"""Find class - ported from Qontinui framework.

Base class for all find operations with builder pattern.

MIGRATION NOTE: This class now delegates to the new FindAction system.
This provides backward compatibility while the codebase is migrated.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

from ..actions.find import FindAction
from ..actions.find import FindOptions as NewFindOptions
from ..actions.find.find_options_builder import (
    CascadeContext,
    CascadedRegions,
    cascade_search_regions,
)
from ..config.framework_settings import FrameworkSettings
from ..model.element import Image, Pattern, Region
from ..model.match import Match as ModelMatch
from ..model.search_regions import SearchRegions
from .filters import merge_areas
from .find_results import FindResults
from .match import Match
from .match_list import MatchList, is_cut_short
from .matches import Matches

# Type alias for search regions
SearchRegion = Region | SearchRegions


class Find:
    """Base find class with builder pattern.

    MIGRATION: This class now delegates to FindAction for all operations.
    The builder pattern is preserved for backward compatibility.
    """

    def __init__(self, target: Pattern | Image | str | None = None) -> None:
        """Initialize Find with optional target.

        Args:
            target: Pattern, Image, or image path to find
        """
        # Pattern now has mask support built-in
        self._target: Pattern | None
        if isinstance(target, Pattern):
            self._target = target
        else:
            self._target = self._convert_to_pattern(target) if target else None

        # Options storage for builder pattern
        self._min_similarity: float = 0.8
        self._search_region: SearchRegion | None = None
        self._timeout: float = 0.0
        self._max_matches: int = 100
        self._find_all_mode: bool = False
        self._sort_by: str = "similarity"
        self._screenshot: Any | None = None

        # The new system instance
        self._find_action = FindAction()

    def _convert_to_pattern(self, target: Pattern | Image | str) -> Pattern:
        """Convert various input types to Pattern.

        Args:
            target: Pattern, Image, or path string

        Returns:
            Pattern object with full mask
        """
        if isinstance(target, Pattern):
            return target
        elif isinstance(target, Image):
            return Pattern.from_image(target)
        elif isinstance(target, str):
            return Pattern.from_file(target)
        else:
            raise ValueError(f"Invalid target type: {type(target)}")

    def pattern(self, pattern: Pattern) -> Find:
        """Set the pattern to find (fluent).

        Args:
            pattern: Pattern to search for

        Returns:
            Self for chaining
        """
        self._target = pattern
        return self

    def image(self, image: Image) -> Find:
        """Set the image to find (fluent).

        Args:
            image: Image to search for

        Returns:
            Self for chaining
        """
        self._target = Pattern.from_image(image)
        return self

    def similarity(self, similarity: float) -> Find:
        """Set minimum similarity threshold (fluent).

        Args:
            similarity: Minimum similarity (0.0 to 1.0)

        Returns:
            Self for chaining
        """
        self._min_similarity = similarity
        if self._target:
            self._target.similarity = similarity
        return self

    def search_region(self, region: Region | SearchRegions) -> Find:
        """Set search region (fluent). It wins over the regions of the pattern.

        Args:
            region: Region to search within. One that is linked to a StateImage of
                the loaded configuration is where that one is found

        Returns:
            Self for chaining
        """
        if isinstance(region, SearchRegions):
            self._search_region = region
        elif isinstance(region, Region):
            self._search_region = Region(
                region.x, region.y, region.width, region.height
            )
        return self

    def timeout(self, seconds: float) -> Find:
        """Set timeout for find operation (fluent).

        Args:
            seconds: Timeout in seconds

        Returns:
            Self for chaining
        """
        self._timeout = seconds
        return self

    def max_matches(self, count: int) -> Find:
        """Set maximum number of matches to find (fluent).

        Args:
            count: Maximum matches

        Returns:
            Self for chaining
        """
        self._max_matches = count
        return self

    def find_all(self, find_all: bool = True) -> Find:
        """Enable/disable finding all matches (fluent).

        Args:
            find_all: True to find all matches

        Returns:
            Self for chaining
        """
        self._find_all_mode = find_all
        return self

    def screenshot(self, screenshot: Any) -> Find:
        """Set the image to search instead of the screen (fluent).

        It is searched in mock mode too. The matches are relative to its top left,
        so clicking on one only makes sense if it shows the whole virtual desktop.
        So are the search regions, also those a pattern is configured with: for a
        pattern whose regions belong to a monitor, give a screenshot of that monitor.

        Args:
            screenshot: qontinui or PIL Image, or a BGR numpy array

        Returns:
            Self for chaining
        """
        self._screenshot = screenshot
        return self

    def sort_by(self, criteria: str) -> Find:
        """Set sort criteria for results (fluent).

        Args:
            criteria: Sort criteria: 'similarity' (best first), 'position' (from
                top to bottom, then from left to right) or 'size' (largest first)

        Returns:
            Self for chaining

        Raises:
            ValueError: If the criteria are none of these
        """
        if criteria not in ("similarity", "position", "size"):
            raise ValueError(f"Unknown sort criteria: {criteria}")
        self._sort_by = criteria
        return self

    async def execute(self) -> FindResults:
        """Execute the find operation by delegating to FindAction.

        MIGRATION: This method now delegates to the new FindAction system.
        The result is converted back to FindResults for backward compatibility.

        Returns:
            FindResults with matches. If a search could not run, metadata["errors"]
            says why.
        """
        if not self._target:
            return FindResults.empty()

        start_time = time.time()

        # Create Matches collection
        where, errors = await self._where_to_search(self._target)
        found: list[Match] = []
        sources: dict[int, Region] = {}
        if where is not None:
            found, sources, failures = await self._search_regions_for(
                self._target, self._find_options(), where
            )
            errors += failures
        matches = Matches(found)
        limit_reached = is_cut_short(found)

        # Sort matches if configured
        if self._sort_by == "similarity":
            matches.sort_by_similarity()
        elif self._sort_by == "position":
            matches.sort_by_position()
        elif self._sort_by == "size":
            matches.sort_by_size()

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
            search_region=self._region_of(matches, sources, where),
            duration=duration,
            screenshot=self._screenshot,
            limit_reached=limit_reached,
            metadata={"errors": errors} if errors else {},
        )

    def _find_options(self) -> NewFindOptions:
        """Get the options of the find, without a search region."""
        return NewFindOptions(
            similarity=self._min_similarity,
            find_all=self._find_all_mode,
            timeout=self._timeout,
            collect_debug=True,  # Always collect debug for visual reporting
            image=self._screenshot,
        )

    async def _search_regions_for(
        self, target: Pattern, options: NewFindOptions, where: CascadedRegions
    ) -> tuple[list[Match], dict[int, Region], list[str]]:
        """Run the find once for each search region and merge the matches.

        Args:
            target: Pattern to search for
            options: Find options without a search region
            where: The search regions

        Returns:
            Tuple of (matches from all regions, search region that each came
            from, keyed by the match's id(), reasons why a region could not be
            searched). The matches are a MatchList with limit_reached set if any
            search stopped at its limit. An element that two overlapping regions
            both found appears once. A mock find has no screen to search, so it
            runs once, in the first region.
        """
        regions = where.regions
        options = where.apply_to(options)
        if options.image is None and FrameworkSettings.get_instance().core.mock:
            regions = regions[:1]

        per_region: list[list[Match]] = []
        errors: list[str] = []
        sources: dict[int, Region] = {}
        searched: list[Region | None] = [*regions] or [None]
        for region in searched:
            result = await self._find_action.find(
                target, replace(options, search_regions=[region] if region else [])
            )
            if result.debug_data and result.debug_data.get("error"):
                errors.append(result.debug_data["error"])
            # Convert new Match objects to old Match wrapper objects
            converted = self._convert_matches(result.matches.to_list())
            if region is not None:
                sources.update((id(match), region) for match in converted)
            per_region.append(MatchList(converted, result.limit_reached))

        return merge_areas(per_region, options.find_all), sources, errors

    async def _where_to_search(
        self, target: Pattern
    ) -> tuple[CascadedRegions | None, list[str]]:
        """Get the search regions of this find, else those of the pattern, and why
        others cannot be searched. None if that leaves nowhere to search."""
        if isinstance(self._search_region, Region):
            return CascadedRegions([self._search_region]), []
        stored = self._search_region
        if stored is None or stored.is_empty():
            stored = target.search_regions
        if not stored.unplaced_links:
            if stored is target.search_regions:
                return cascade_search_regions(CascadeContext(pattern=target)), []
            return CascadedRegions.stored(stored), []

        from ..navigation_visibility import ImageSearcher

        searcher = ImageSearcher(
            picture=self._screenshot, find_action=self._find_action
        )
        placed = await searcher.place(stored, target)
        if placed.regions.is_empty():
            return None, placed.causes
        return CascadedRegions.stored(placed.regions), placed.causes

    @staticmethod
    def _region_of(
        matches: Matches, sources: dict[int, Region], where: CascadedRegions | None
    ) -> Region | None:
        """Get the search region to report with the results.

        Match positions are relative to the captured screen and search regions
        are not, so the two are not compared here.

        Args:
            matches: Matches as they will be returned
            sources: Search region each match came from, keyed by its id()
            where: The search regions, None if there was nowhere to search

        Returns:
            The region the first match came from, else the first search region,
            or None if there is none
        """
        default = where.regions[0] if where and where.regions else None
        first = matches.first
        return default if first is None else sources.get(id(first), default)

    def _convert_matches(self, model_matches: list[ModelMatch]) -> list[Match]:
        """Convert new system Match objects to old Match wrapper objects.

        Args:
            model_matches: List of model/match/Match objects

        Returns:
            List of find/match/Match wrapper objects
        """
        return [Match(match_object=m) for m in model_matches]

    async def find(self) -> Match | None:
        """Find first/best match.

        Returns:
            First match or None
        """
        results = await self.find_all(False).execute()
        return results.first_match

    async def find_all_matches(self) -> Matches:
        """Find all matches.

        Returns:
            Matches collection. Only the result of execute() says whether the
            search stopped at a limit (FindResults.limit_reached).
        """
        results = await self.find_all(True).execute()
        return results.matches

    async def exists(self) -> bool:
        """Check if pattern exists.

        Returns:
            True if pattern is found
        """
        match = await self.find()
        return match is not None and match.exists()

    async def wait_until_exists(self, timeout: float = 10.0) -> Match | None:
        """Wait until pattern appears.

        Args:
            timeout: Maximum wait time in seconds

        Returns:
            Match when found or None if timeout
        """
        import asyncio

        start_time = time.time()
        check_interval = 0.5

        while time.time() - start_time < timeout:
            match = await self.find()
            if match and match.exists():
                return match
            await asyncio.sleep(check_interval)

        return None

    async def wait_until_vanishes(self, timeout: float = 10.0) -> bool:
        """Wait until pattern disappears.

        Args:
            timeout: Maximum wait time in seconds

        Returns:
            True if pattern vanished, False if timeout
        """
        import asyncio

        start_time = time.time()
        check_interval = 0.5

        while time.time() - start_time < timeout:
            if not await self.exists():
                return True
            await asyncio.sleep(check_interval)

        return False

    def __str__(self) -> str:
        """String representation."""
        target_name = self._target.name if self._target else "None"
        return f"Find(target='{target_name}')"

    def __repr__(self) -> str:
        """Developer representation."""
        return (
            f"Find(target={self._target}, "
            f"similarity={self._min_similarity})"
        )
