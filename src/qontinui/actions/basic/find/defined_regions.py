"""Take the search regions of StateImages as matches, without a search."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ....linked_regions import on_screen
from ....model.element import Region
from ....model.match import Match
from ....model.state.state_image import StateImage
from ...find import FindAction, FindOptions, FindResult
from ...find.matches import Matches

if TYPE_CHECKING:
    from ....navigation_visibility import ImageSearcher


async def defined_regions(
    find_action: FindAction, state_images: Sequence[StateImage], options: FindOptions
) -> list[FindResult]:
    """Get a match for the regions that each StateImage is searched in.

    Args:
        find_action: Finds the StateImages that regions are linked to
        state_images: What to get the regions of
        options: Tells whether every region is a match, or the first one only

    Returns:
        One result per StateImage, in order. The matches are in absolute screen
        coordinates. If there is none, debug_data["error"] says why
    """
    # Local import: navigation_visibility imports the find package
    from ....navigation_visibility import ImageSearcher

    searcher = ImageSearcher(find_action=find_action)
    return [
        await _regions_of(state_image, options.find_all, searcher)
        for state_image in state_images
    ]


async def _regions_of(
    state_image: StateImage, every_region: bool, searcher: ImageSearcher
) -> FindResult:
    patterns, errors = state_image.build_patterns()
    regions: list[Region] = []
    for pattern, _ in patterns:
        search_regions = pattern.search_regions
        fixed = search_regions.fixed_region
        if search_regions.is_empty():
            errors.append(f"image '{pattern.name}': it has no region")
        elif fixed is not None:
            monitor = search_regions.monitor_index
            regions.append(fixed if monitor is None else on_screen(fixed, monitor))
        else:
            placed = await searcher.place(search_regions, pattern)
            regions += placed.regions.regions
            errors += placed.causes

    matches: list[Match] = []
    seen: set[tuple[int, int, int, int]] = set()
    for region in regions:
        # The images of a StateImage share the regions that are configured for it
        place = (region.x, region.y, region.width, region.height)
        if place in seen or (matches and not every_region):
            continue
        seen.add(place)
        match = Match.from_region(region)
        match.score, match.name = 1.0, state_image.get_name()
        matches.append(match)
    return FindResult(
        matches=Matches(matches),
        found=bool(matches),
        pattern_name=state_image.get_name(),
        debug_data=None if matches else {"error": "; ".join(errors)},
    )
