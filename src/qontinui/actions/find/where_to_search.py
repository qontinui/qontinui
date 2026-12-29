"""Decides where an image is searched for, by its own configuration.

Shared by every find that takes a pattern and no action configuration. The rules for
regions that are linked to a StateImage are those of linked_regions.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .find_options_builder import (
    CascadeContext,
    CascadedRegions,
    cascade_search_regions,
)

if TYPE_CHECKING:
    from ...linked_regions import UnplacedRegion
    from ...model.search_regions import SearchRegions
    from ...navigation_visibility import ImageSearcher
    from .find_action import FindAction


@dataclass(frozen=True)
class WhereToSearch:
    """Where to search for an image."""

    regions: CascadedRegions | None
    """None if there is nowhere to search, which is not the whole screen."""

    unplaced: list[UnplacedRegion] = field(default_factory=list)
    """The regions that were left out because they have no place."""

    @property
    def causes(self) -> list[str]:
        """Why regions were left out."""
        return [region.cause for region in self.unplaced]


async def where_to_search(
    context: CascadeContext,
    searcher: ImageSearcher | None = None,
    *,
    instead: SearchRegions | None = None,
    find_action: FindAction | None = None,
    picture: Any | None = None,
) -> WhereToSearch:
    """Get the regions to search for a pattern, with linked ones in their place.

    The pattern is not changed, so a later look can follow a linked image that moves.

    Args:
        context: The pattern, its StateImage if there is one, the monitor that will
            be captured, and the monitors to search on it
        searcher: Searches for the linked images, or None to make one if there are
            links. Pass one to search only once for an image that several patterns
            are linked to
        instead: Regions to use instead of those of the pattern
        find_action: Performs the finds of a searcher that is made here
        picture: What a searcher that is made here searches instead of the screen

    Returns:
        The regions, and those that were left out

    Raises:
        ValueError: If the context has no pattern
    """
    pattern = context.pattern
    if pattern is None:
        raise ValueError("There is no pattern to search for")
    regions = pattern.search_regions if instead is None else instead
    if not regions.unplaced_links:
        if instead is not None:
            return WhereToSearch(CascadedRegions.stored(instead))
        return WhereToSearch(cascade_search_regions(context))

    if searcher is None:
        from ...navigation_visibility import ImageSearcher

        searcher = ImageSearcher(picture=picture, find_action=find_action)
    placed = await searcher.place(
        regions, pattern, context.monitor_index, context.only_monitors
    )
    if placed.regions.is_empty():
        return WhereToSearch(None, placed.unplaced)
    return WhereToSearch(CascadedRegions.stored(placed.regions), placed.unplaced)


def group_by_place[T, P](
    items: Iterable[tuple[T, P]],
) -> list[tuple[list[T], P]]:
    """Group what is searched for in the same place, in order of appearance."""
    groups: list[tuple[list[T], P]] = []
    for item, regions in items:
        for group, group_regions in groups:
            if group_regions == regions:
                group.append(item)
                break
        else:
            groups.append(([item], regions))
    return groups
