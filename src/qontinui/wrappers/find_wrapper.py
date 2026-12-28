"""FindWrapper - Routes pattern finding to the consolidated FindAction system.

This wrapper provides the entry point for pattern finding operations,
delegating to FindAction which handles mock/real routing internally.

Architecture:
    High-level APIs (StateDetector, etc.)
      ↓
    FindWrapper (this layer) ← Entry point
      ↓
    FindAction → FindWrapper (actions/find/) → Mock or Real implementation
      ↓
    FindResult (unified return type)
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..actions.find import FindAction, FindOptions
from ..actions.find.find_options_builder import CascadeContext, CascadedRegions
from ..actions.find.find_result import FindResult
from ..actions.find.undecided import look_until, undecided_search
from ..actions.find.where_to_search import (
    WhereToSearch,
    group_by_regions,
    where_to_search,
)
from ..find.match_list import MatchList
from ..model.element.region import Region
from .base import BaseWrapper

if TYPE_CHECKING:
    from ..model.element.pattern import Pattern
    from ..model.match.match import Match

logger = logging.getLogger(__name__)


def _find_options(similarity: float | None, find_all: bool) -> FindOptions:
    """Build the find options, with the default similarity if none is given."""
    options = FindOptions(find_all=find_all)
    if similarity is not None:
        options.similarity = similarity
    return options


@dataclass(frozen=True)
class _Look:
    """What one look for a pattern showed."""

    pattern: Pattern
    where: WhereToSearch
    result: FindResult
    """If nothing was found and a search could not run, debug_data["error"] says why."""

    @classmethod
    def of(
        cls, pattern: Pattern, where: WhereToSearch, found: FindResult | None
    ) -> _Look:
        """Add the reasons why regions were left out to the result of the search, which
        is None if there was nowhere to search."""
        result = found or FindResult(pattern_name=pattern.name)
        if where.unplaced and not result.found:
            debug_data = result.debug_data or {}
            causes = [*where.causes, debug_data.get("error")]
            error = "; ".join(cause for cause in causes if cause)
            result = replace(result, debug_data={**debug_data, "error": error})
        return cls(pattern, where, result)

    def decided(self) -> FindResult:
        """The result, for a caller that has no room to say why nothing was found.

        Raises:
            VisualSearchError: If nothing was found and a search could not run, an
                UnplacedRegionError if a search region had no place
        """
        error = (self.result.debug_data or {}).get("error")
        if error and not self.result.found:
            raise undecided_search(
                self.pattern.name, [error], region_left_out=bool(self.where.unplaced)
            )
        return self.result


class FindWrapper(BaseWrapper):
    """Wrapper for pattern finding operations.

    Delegates all find operations to the consolidated FindAction system.
    The FindAction handles mock/real routing internally, so this wrapper
    just provides a convenient API.

    Without a search_region, a pattern is searched for in the search regions it is
    configured with, or on the whole screen if it has none. A region that is linked to
    a StateImage of the loaded configuration is where that one is found, and has no
    place if it is not found. A given search_region is searched instead of all these.

    That a pattern was not found does not mean that it is not on the screen if a search
    could not run or a region had no place. find and find_patterns then say why in the
    debug_data["error"] of the FindResult. The other methods raise a VisualSearchError,
    which is an UnplacedRegionError if a region had no place.
    """

    def __init__(self) -> None:
        """Initialize FindWrapper."""
        super().__init__()
        self._find_action: FindAction | None = None
        logger.debug("FindWrapper initialized")

    @property
    def find_action(self) -> FindAction:
        """Get FindAction instance (lazy initialization)."""
        if self._find_action is None:
            self._find_action = FindAction()
            logger.debug("FindAction initialized")
        return self._find_action

    async def find(
        self,
        pattern: Pattern,
        search_region: Region | None = None,
        similarity: float | None = None,
    ) -> FindResult:
        """Find a pattern (single best match).

        Delegates to FindAction which handles mock/real routing.

        Args:
            pattern: Pattern to find
            search_region: Region to search instead of those of the pattern
            similarity: Optional similarity threshold override

        Returns:
            FindResult with match data (works identically for mock and real). If
            nothing was found and a search could not run or a search region had no
            place, debug_data["error"] says why
        """
        logger.debug(f"FindWrapper.find: {pattern.name}")
        look = await self._look(pattern, search_region, similarity, find_all=False)
        return look.result

    async def find_all(
        self,
        pattern: Pattern,
        search_region: Region | None = None,
        similarity: float | None = None,
    ) -> list[Match]:
        """Find all occurrences of a pattern.

        Delegates to FindAction which handles mock/real routing.

        Args:
            pattern: Pattern to find
            search_region: Region to search instead of those of the pattern
            similarity: Optional similarity threshold override

        Returns:
            List of Match objects (empty if there is none), a MatchList with
            limit_reached set if the search stopped at its limit. If there are some
            and a search region had no place, the reason is logged

        Raises:
            VisualSearchError: If nothing was found and a search could not run, an
                UnplacedRegionError if a search region had no place
        """
        logger.debug(f"FindWrapper.find_all: {pattern.name}")
        look = await self._look(pattern, search_region, similarity, find_all=True)
        result = look.decided()
        if look.where.unplaced:
            causes = "; ".join(look.where.causes)
            logger.warning(f"Did not search everywhere for '{pattern.name}': {causes}")
        return MatchList(result.matches, result.limit_reached)

    async def wait_for(
        self,
        pattern: Pattern,
        timeout: float = 5.0,
        search_region: Region | None = None,
        similarity: float | None = None,
    ) -> Match | None:
        """Wait for a pattern to appear.

        Polls for pattern at regular intervals until found or timeout, and at least
        once. An image that a search region is linked to is looked for every time.

        Args:
            pattern: Pattern to wait for
            timeout: Maximum wait time in seconds
            search_region: Region to search instead of those of the pattern
            similarity: Optional similarity threshold override

        Returns:
            Match if found within timeout, None otherwise

        Raises:
            VisualSearchError: If the last look found nothing and could not search
                everywhere, an UnplacedRegionError if a search region had no place
        """

        async def look() -> Match | None:
            seen = await self._look(pattern, search_region, similarity, find_all=False)
            return seen.decided().best_match

        logger.debug(f"FindWrapper.wait_for: {pattern.name}, timeout={timeout}")
        match = await look_until(look, timeout)
        if match is None:
            logger.debug(
                f"Timeout waiting for pattern {pattern.name} after {timeout}s"
            )
        return match

    async def exists(
        self,
        pattern: Pattern,
        search_region: Region | None = None,
        similarity: float | None = None,
    ) -> bool:
        """Check if a pattern exists on screen.

        Args:
            pattern: Pattern to check for
            search_region: Region to search instead of those of the pattern
            similarity: Optional similarity threshold override

        Returns:
            True if pattern is found, False if it is not there

        Raises:
            VisualSearchError: If nothing was found and a search could not run, an
                UnplacedRegionError if a search region had no place
        """
        look = await self._look(pattern, search_region, similarity, find_all=False)
        return look.decided().found

    async def find_patterns(
        self,
        patterns: list[Pattern],
        search_region: Region | None = None,
        similarity: float | None = None,
        max_concurrent: int = 15,
    ) -> list[FindResult]:
        """Find multiple patterns asynchronously.

        Patterns with the same search regions are searched for together, in one
        capture of the screen, and those with others after them. An image that several
        are linked to is searched for once.

        Args:
            patterns: List of patterns to find
            search_region: Region to search instead of those of the patterns
            similarity: Optional similarity threshold override
            max_concurrent: Maximum concurrent pattern searches

        Returns:
            List of FindResults, one per pattern in the same order, each as from find()

        Raises:
            ValueError: If max_concurrent is less than 1
        """
        # Checked here too since a semaphore of size 0 would wait for ever
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent must be at least 1, not {max_concurrent}")

        logger.debug(f"FindWrapper.find_patterns: {len(patterns)} patterns")
        options = _find_options(similarity, find_all=False)
        places = await self._places(patterns, search_region, max_concurrent)
        found: dict[int, FindResult] = {}
        for group, regions in group_by_regions(
            (index, where.regions)
            for index, where in enumerate(places)
            if where.regions is not None
        ):
            results = await self.find_action.find(
                [patterns[index] for index in group],
                regions.apply_to(options),
                max_concurrent,
            )
            found.update(zip(group, results, strict=True))
        return [
            _Look.of(pattern, where, found.get(index)).result
            for index, (pattern, where) in enumerate(zip(patterns, places, strict=True))
        ]

    async def _look(
        self,
        pattern: Pattern,
        search_region: Region | None,
        similarity: float | None,
        find_all: bool,
    ) -> _Look:
        """Search once for a pattern, and for the images its regions are linked to."""
        [where] = await self._places([pattern], search_region)
        found = None
        if where.regions is not None:
            options = where.regions.apply_to(_find_options(similarity, find_all))
            found = await self.find_action.find(pattern, options)
        return _Look.of(pattern, where, found)

    async def _places(
        self,
        patterns: list[Pattern],
        search_region: Region | None,
        max_concurrent: int = 15,
    ) -> list[WhereToSearch]:
        """Get where to search for each pattern, with one search per linked image."""
        if search_region is not None:
            return [WhereToSearch(CascadedRegions([search_region]))] * len(patterns)

        searcher = None
        if any(pattern.search_regions.unplaced_links for pattern in patterns):
            from ..navigation_visibility import ImageSearcher

            searcher = ImageSearcher(
                limit=asyncio.Semaphore(max_concurrent), find_action=self.find_action
            )
        return await asyncio.gather(
            *(
                where_to_search(CascadeContext(pattern=pattern), searcher)
                for pattern in patterns
            )
        )
