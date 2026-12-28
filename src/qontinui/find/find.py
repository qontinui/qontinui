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
from ..actions.find.find_options_builder import CascadeContext, CascadedRegions
from ..actions.find.undecided import look_until, undecided_search
from ..actions.find.where_to_search import WhereToSearch, where_to_search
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
        results, _ = await self._search()
        return results

    async def _decided(self) -> FindResults:
        """Execute the find, for a caller that has no room to say why nothing was found.

        Raises:
            VisualSearchError: If nothing was found and a search could not run, an
                UnplacedRegionError if a search region had no place
        """
        results, where = await self._search()
        errors = results.metadata.get("errors")
        if not self._target or not errors or results.found:
            return results
        if where.regions and len(where.regions.regions) > 1 and not where.unplaced:
            # The regions were searched one by one. A find of them all skips one that
            # is not on the screen or is too small, like every other find
            together = await self._find_action.find(
                self._target, where.regions.apply_to(self._find_options())
            )
            error = (together.debug_data or {}).get("error")
            if together.found or not error:
                found = self._convert_matches(together.matches.to_list())
                matches, limit_reached = self._arrange(
                    MatchList(found, together.limit_reached)
                )
                return replace(
                    results, matches=matches, limit_reached=limit_reached, metadata={}
                )
            errors = [error]
        raise undecided_search(
            self._target.name, errors, region_left_out=bool(where.unplaced)
        )

    async def _search(self) -> tuple[FindResults, WhereToSearch]:
        """Execute the find, and say where it searched."""
        if not self._target:
            return FindResults.empty(), WhereToSearch(None)

        start_time = time.time()

        # Create Matches collection
        where = await self._where_to_search(self._target)
        errors = where.causes
        found: list[Match] = []
        sources: dict[int, Region] = {}
        if where.regions is not None:
            found, sources, failures = await self._search_regions_for(
                self._target, self._find_options(), where.regions
            )
            errors += failures
        matches, limit_reached = self._arrange(found)
        duration = time.time() - start_time

        results = FindResults(
            matches=matches,
            pattern=self._target,
            search_region=self._region_of(matches, sources, where.regions),
            duration=duration,
            screenshot=self._screenshot,
            limit_reached=limit_reached,
            metadata={"errors": errors} if errors else {},
        )
        return results, where

    def _arrange(self, found: list[Match]) -> tuple[Matches, bool]:
        """Sort the matches and keep as many as were asked for. Also says whether there
        are more."""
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
        return matches, limit_reached

    def _find_options(self) -> NewFindOptions:
        """Get the options of the find, without a search region."""
        return NewFindOptions(
            similarity=self._min_similarity,
            find_all=self._find_all_mode,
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

    async def _where_to_search(self, target: Pattern) -> WhereToSearch:
        """Get the search regions of this find, else those of the pattern."""
        own = self._search_region
        if isinstance(own, Region):
            return WhereToSearch(CascadedRegions([own]))
        return await where_to_search(
            CascadeContext(pattern=target),
            instead=None if own is None or own.is_empty() else own,
            find_action=self._find_action,
            picture=self._screenshot,
        )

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
            First match, or None if the pattern is not there

        Raises:
            VisualSearchError: If nothing was found and a search could not run, an
                UnplacedRegionError if a search region had no place
        """
        results = await self.find_all(False)._decided()
        return results.first_match

    async def find_all_matches(self) -> Matches:
        """Find all matches.

        Returns:
            Matches collection. Only the result of execute() says whether the
            search stopped at a limit (FindResults.limit_reached).

        Raises:
            VisualSearchError: As find()
        """
        results = await self.find_all(True)._decided()
        return results.matches

    async def exists(self) -> bool:
        """Check if pattern exists.

        Returns:
            True if pattern is found, False if it is not there

        Raises:
            VisualSearchError: As find()
        """
        match = await self.find()
        return match is not None and match.exists()

    async def wait_until_exists(self, timeout: float = 10.0) -> Match | None:
        """Wait until pattern appears. Looks at least once.

        Args:
            timeout: Maximum wait time in seconds

        Returns:
            Match when found or None if timeout

        Raises:
            VisualSearchError: As find(), if that is so for the last look
        """

        async def look() -> Match | None:
            match = await self.find()
            return match if match and match.exists() else None

        return await look_until(look, timeout)

    async def wait_until_vanishes(self, timeout: float = 10.0) -> bool:
        """Wait until pattern disappears. Looks at least once.

        Args:
            timeout: Maximum wait time in seconds

        Returns:
            True if pattern vanished, False if timeout

        Raises:
            VisualSearchError: As find(), if that is so for the last look
        """

        async def look() -> bool:
            return not await self.exists()

        return await look_until(look, timeout)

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
