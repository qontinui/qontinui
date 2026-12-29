"""The screen points of the objects an action is given, and of its matches."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..configured_search import first_monitor
from ..coordinates import CoordinateService
from ..linked_regions import on_screen
from ..model.element import Location, Region
from ..model.match import Match as ModelMatch
from ..model.state.state_image import StateImage
from ..model.state.state_location import StateLocation
from .find import FindAction, FindOptions
from .find.state_image_find import find_state_images
from .object_collection import ObjectCollection

if TYPE_CHECKING:
    from ..find.match import Match


def screen_points(collection: ObjectCollection) -> list[Location]:
    """Get the absolute screen point of every match, region and location.

    StateImages have no place of their own: find_on_screen looks for them.

    Args:
        collection: Objects to act on

    Returns:
        The targets of the matches, then the centres of the regions, then the locations

    Raises:
        ValueError: If a location is on a monitor that does not exist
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
    points += [_location_on_screen(location) for location in collection.state_locations]
    return points


def _location_on_screen(state_location: StateLocation) -> Location:
    """Get the absolute point of a location, which is relative to its first monitor,
    or absolute already if it is not on a single one.

    Raises:
        ValueError: If there is no such monitor
    """
    point = state_location.location.get_final_location()
    monitor = first_monitor(state_location.monitors)
    if monitor is None:
        return point
    corner = on_screen(Region(point.x, point.y, 1, 1), monitor)
    return Location(corner.x, corner.y)


async def find_on_screen(
    find_action: FindAction, state_images: Sequence[StateImage], similarity: float
) -> tuple[list[Match], list[str]]:
    """Look for StateImages on the screen, each in its search regions if it has any.

    Args:
        find_action: Performs the finds
        state_images: What to look for
        similarity: Lowest similarity of a match

    Returns:
        The best match of every StateImage found, in absolute screen coordinates,
        and for each of the others the reason why there is none
    """
    results = await find_state_images(
        find_action, state_images, FindOptions(similarity=similarity)
    )
    found: list[Match] = []
    failures: list[str] = []
    for state_image, result in zip(state_images, results, strict=True):
        best = result.best_match
        if best is None:
            patterns, _ = state_image.build_patterns()
            limited = any(not p.search_regions.is_empty() for p, _ in patterns)
            absent = "not in its search regions" if limited else "not on the screen"
            reason = (result.debug_data or {}).get("error", absent)
            failures.append(f"Could not find {state_image.name!r}: {reason}")
            continue
        target = best.target or best.center
        place = CoordinateService.get_instance().to_screen(target.x, target.y)
        found.append(point_match(Location(place.x, place.y), best.similarity))
    return found, failures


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
