"""Match collection builder for ObjectCollection.

Handles Matches and ActionResults.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...find.match import Match as FoundMatch
    from ...model.match import Match
    from ...model.state import StateImage, StateRegion
    from ..action_result import ActionResult


class MatchCollectionBuilder:
    """Builder for match-related objects in ObjectCollection.

    Handles:
    - ActionResults (matches)
    - Match objects converted to regions
    - Match objects converted to state images
    """

    def __init__(self) -> None:
        """Initialize builder with empty lists."""
        self.matches: list[ActionResult] = []
        self.state_regions_from_matches: list[StateRegion] = []
        self.state_images_from_matches: list[StateImage] = []

    def with_matches(self, *matches: ActionResult) -> MatchCollectionBuilder:
        """Add matches to collection.

        Args:
            matches: Variable number of ActionResult objects

        Returns:
            This builder for method chaining
        """
        self.matches.extend(matches)
        return self

    def set_matches(self, matches: list[ActionResult]) -> MatchCollectionBuilder:
        """Set matches list.

        Args:
            matches: List of ActionResult objects

        Returns:
            This builder for method chaining
        """
        self.matches = matches
        return self

    def with_match_objects_as_regions(
        self, *matches: Match | FoundMatch
    ) -> MatchCollectionBuilder:
        """Add match objects as regions.

        Args:
            matches: Variable number of Match objects. They are relative to the virtual
                desktop, unless they say that they are in screen coordinates

        Returns:
            This builder for method chaining

        Raises:
            ValueError: If a match has no region
        """
        from ...coordinates import CoordinateService
        from ...model.element import Region
        from ...model.state import StateRegion

        for match in matches:
            match_region = match.get_region()
            if match_region is None:
                raise ValueError(f"{match} has no region to act on")
            if not getattr(match, "in_screen_coordinates", False):
                corner = CoordinateService.get_instance().to_screen(
                    match_region.x, match_region.y
                )
                match_region = Region(
                    corner.x, corner.y, match_region.width, match_region.height
                )
            # Absolute now, so its coordinates are of no monitor
            state_region = StateRegion(
                region=match_region, name="match_region", monitors=[]
            )
            self.state_regions_from_matches.append(state_region)
        return self

    def with_match_objects_as_state_images(
        self, *matches: Match
    ) -> MatchCollectionBuilder:
        """Add match objects as state images.

        Args:
            matches: Variable number of Match objects

        Returns:
            This builder for method chaining
        """
        for match in matches:
            self.state_images_from_matches.append(match.to_state_image())  # type: ignore[arg-type]
        return self

    def build(
        self,
    ) -> tuple[list[ActionResult], list[StateRegion], list[StateImage]]:
        """Build and return the matches and derived objects.

        Returns:
            Tuple of (matches, state_regions_from_matches, state_images_from_matches) copies
        """
        return (
            self.matches.copy(),
            self.state_regions_from_matches.copy(),
            self.state_images_from_matches.copy(),
        )
