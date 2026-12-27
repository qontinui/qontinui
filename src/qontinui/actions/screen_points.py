"""The screen points of the objects an action is given, and of its matches."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..model.element.location import Location
from ..model.match import Match as ModelMatch
from .object_collection import ObjectCollection

if TYPE_CHECKING:
    from ..find.match import Match


def screen_points(collection: ObjectCollection) -> list[Location]:
    """Get the absolute screen point of every match, region and location.

    Args:
        collection: Objects to act on

    Returns:
        The targets of the matches, then the centres of the regions, then the locations
    """
    points = []
    for result in collection.matches:
        for match in result.matches:
            point = result.to_screen(match)
            points.append(Location(point.x, point.y))
    points += [
        state_region.get_search_region().get_center()
        for state_region in collection.state_regions
    ]
    points += [
        state_location.location.get_final_location()
        for state_location in collection.state_locations
    ]
    return points


def point_match(point: Location, score: float = 1.0) -> Match:
    """Get the match that records an absolute screen point acted on.

    Args:
        point: Where the action took place
        score: Similarity of the match that led there
    """
    # Local import: find.match imports the actions package
    from ..find.match import Match

    return Match(
        match_object=ModelMatch(target=point, score=score), in_screen_coordinates=True
    )
