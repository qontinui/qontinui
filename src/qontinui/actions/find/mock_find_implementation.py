"""MockFindImplementation - Returns pre-recorded matches.

This is the mock execution implementation in model-based GUI automation.
It returns matches from ActionHistory without any actual image finding.

A pattern owned by a state is found only while that state is active, subject to
the state's mock probability. Which states are active comes from the shared
MockStateManagement. A pattern with no owner state is not restricted, and no
pattern is restricted by activity while nothing has said which states are active.

For a pattern that is shown, the lookup order is:
1. Pattern's local ActionHistory
2. Generated mock (fallback)

Mock mode makes no network call: matches come from the pattern's own history
or are generated.
"""

import logging
import random
from typing import TYPE_CHECKING

from ...model.element import Location, Pattern, Region
from ...model.match import Match
from .find_options import FindOptions
from .find_result import FindResult
from .matches import Matches

if TYPE_CHECKING:
    from ...mock.mock_state_management import MockStateManagement

logger = logging.getLogger(__name__)

class MockFindImplementation:
    """Returns pre-recorded matches from ActionHistory.

    Single Responsibility: Provide mock find execution using historical data.

    This implementation returns FindResult in the SAME format as
    RealFindImplementation, so the action layer is completely agnostic.

    A pattern whose owner state is not shown is not found. Otherwise the
    lookup order is:
    1. Pattern's local ActionHistory
    2. Generated mock (fallback)
    """

    @property
    def state_management(self) -> "MockStateManagement":
        """The process-wide MockStateManagement."""
        from ...mock.mock_state_management import get_mock_state_management

        return get_mock_state_management()

    async def execute(
        self,
        patterns: list[Pattern],
        options: FindOptions,
    ) -> list[FindResult]:
        """Execute mock find operation for multiple patterns.

        Returns matches from ActionHistory, or generates mock matches.

        Args:
            patterns: List of patterns to find
            options: Find configuration

        Returns:
            List of FindResults for each pattern
        """
        import asyncio

        # Get active states for context (shared across all patterns)
        active_states = self._get_active_states()

        # Process all patterns concurrently
        tasks = [
            asyncio.to_thread(self._execute_single, pattern, options, active_states)
            for pattern in patterns
        ]
        return await asyncio.gather(*tasks)

    def find_text(
        self, text: str, owner_state_name: str | None, options: FindOptions
    ) -> list[Match]:
        """Execute mock find for a text.

        Args:
            text: Text to find
            owner_state_name: Name of the state that owns the text, if any
            options: Find configuration

        Returns:
            One generated match, or none if the owner state is not shown
        """
        if not self._is_shown(owner_state_name, self._get_active_states()):
            return []
        matches = self._generate_mock_matches(options)
        for match in matches:
            match.ocr_text = text
        return matches

    def _execute_single(
        self,
        pattern: Pattern,
        options: FindOptions,
        active_states: set[str],
    ) -> FindResult:
        """Execute mock find for a single pattern.

        Args:
            pattern: Pattern to find
            options: Find configuration
            active_states: Currently active states

        Returns:
            FindResult with historical or generated matches
        """
        # Before the history, which would otherwise match an unshown state
        if not self._is_shown(pattern.owner_state_name, active_states):
            return self._create_result(pattern, [], options)

        # 1. Try to get matches from local ActionHistory
        if hasattr(pattern, "match_history") and not pattern.match_history.is_empty():
            matches = self._get_matches_from_history(pattern, active_states)
            if matches:
                return self._create_result(pattern, matches, options)

        # 2. No history - generate a mock match
        matches = self._generate_mock_matches(options)
        return self._create_result(pattern, matches, options)

    def _create_result(
        self,
        pattern: Pattern,
        matches: list[Match],
        options: FindOptions,
    ) -> FindResult:
        """Create FindResult from matches.

        Args:
            pattern: Pattern that was searched
            matches: List of matches found
            options: Find configuration

        Returns:
            FindResult with matches
        """
        # Filter by find_all option
        if not options.find_all and matches:
            matches = [matches[0]]

        # Mock timing
        duration_ms = random.uniform(10.0, 50.0)

        return FindResult(
            matches=Matches(matches),
            found=len(matches) > 0,
            pattern_name=pattern.name,
            duration_ms=duration_ms,
            debug_data=None,  # No debug data in mock mode
        )

    def _get_active_states(self) -> set[str]:
        """Get currently active states."""
        return set(self.state_management.get_active_states())

    def _get_matches_from_history(
        self,
        pattern: Pattern,
        active_states: set[str],
    ) -> list[Match]:
        """Get matches from pattern's ActionHistory.

        Args:
            pattern: Pattern with ActionHistory
            active_states: Currently active states

        Returns:
            List of matches from history, or empty list
        """
        # Get random snapshot preferring ones matching active states
        snapshot = pattern.match_history.get_random_snapshot(  # type: ignore[attr-defined]
            active_states=active_states,
            action_type="FIND",
        )

        if snapshot and hasattr(snapshot, "matches") and snapshot.matches:
            logger.debug(
                f"Using local historical snapshot with {len(snapshot.matches)} matches"
            )
            return snapshot.matches  # type: ignore[no-any-return]

        if snapshot and hasattr(snapshot, "match_list") and snapshot.match_list:
            logger.debug(
                f"Using local historical snapshot with {len(snapshot.match_list)} matches"
            )
            return snapshot.match_list  # type: ignore[no-any-return]

        return []

    def _is_shown(self, owner: str | None, active_states: set[str]) -> bool:
        """Whether the mock screen shows a pattern or text this time.

        Args:
            owner: Name of the state that owns what is searched for, if any
            active_states: Currently active states

        Returns:
            True if there is no owner state. Otherwise the owner must
            pass its mock probability and, once the active states are known, be
            one of them.
        """
        if not owner or owner == "NULL":
            return True

        if self.state_management.restricts_by_owner and owner not in active_states:
            logger.debug(f"Owner state '{owner}' not active")
            return False

        probability = self.state_management.get_state_probability(owner) / 100.0
        if random.random() >= probability:
            logger.debug(f"Mock find failed (probability was {probability})")
            return False
        return True

    def _generate_mock_matches(self, options: FindOptions) -> list[Match]:
        """Generate a mock match when the pattern has no history.

        Args:
            options: Find configuration

        Returns:
            One match at a random place in the first search region
        """
        # Generate random match within search region
        regions = options.search_regions
        region = regions[0] if regions else Region(0, 0, 1920, 1080)

        width = min(random.randint(50, 200), region.width)
        height = min(random.randint(30, 100), region.height)
        x = region.x + random.randint(0, region.width - width)
        y = region.y + random.randint(0, region.height - height)

        match = Match(
            target=Location(
                x=x + width // 2,
                y=y + height // 2,
                region=Region(x, y, width, height),
            ),
            score=random.uniform(0.85, 0.99),
            ocr_text="",
        )

        logger.debug(f"Generated mock match at ({x}, {y})")
        return [match]
