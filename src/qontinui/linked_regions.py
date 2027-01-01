"""Gives search regions that are linked to a StateImage their place.

Such a region is the rectangle where the linked StateImage is found. The links are
kept in SearchRegions, and LinkedImages.place() replaces them just before a search.

A region without a place is never the whole screen, and never proof that the image
is absent. The caller gets the reason, and has to report that it could not tell
unless the image is found in another region.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass, field

from .config.framework_settings import FrameworkSettings
from .coordinates import CoordinateService
from .hal.config import get_config
from .model.element import Pattern, Region
from .model.search_regions import SearchRegions
from .monitor_areas import joined_areas, shared_area
from .vision_exceptions import VisualSearchError


class LinkedImageUnknownError(VisualSearchError):
    """Whether a linked image is on screen could not be told."""

    def __init__(self, message: str, absent: Collection[str] = ()) -> None:
        super().__init__(message)
        self.absent = frozenset(absent)
        """See UnplacedRegion.absent."""


class UnplacedRegionError(VisualSearchError):
    """An image was not found, and a region it can be in could not be searched because
    the region has no place, by any of the causes in UnplacedRegion. It can get one
    while its linked image is only not on screen yet."""


@dataclass(frozen=True)
class UnplacedRegion:
    """A region that cannot be searched, and why."""

    cause: str

    absent: frozenset[str] = frozenset()
    """The StateImages that were searched and not found, if that is the only
    reason. They are at the end of the links: the linked image itself, or those its
    own regions are linked to. Empty for any other reason."""


@dataclass(frozen=True)
class PlacedRegions:
    """The regions to search, and those that have no place."""

    regions: SearchRegions
    """Empty if none was configured, which is the whole screen, or if none has a
    place. See leave_nothing_to_search."""

    unplaced: list[UnplacedRegion] = field(default_factory=list)

    @property
    def causes(self) -> list[str]:
        return [region.cause for region in self.unplaced]

    @property
    def leave_nothing_to_search(self) -> bool:
        """Whether every region is unplaced. Without any region, the whole screen is
        searched."""
        return bool(self.unplaced) and self.regions.is_empty()


class LinkedImages:
    """Finds linked StateImages, each of them once. Use a new one for every look at
    the screen, so that an image that moves is followed."""

    def __init__(
        self,
        links_of: Callable[[str], Collection[str] | None],
        find: Callable[[str], Awaitable[Region | None]],
    ) -> None:
        """Initialize with the StateImages that can be linked to.

        Args:
            links_of: Gives the IDs that the regions of a StateImage are linked to,
                or None if there is no such StateImage
            find: Finds a StateImage by its own configuration. Returns its rectangle
                in absolute screen coordinates (or in the picture that is searched),
                or None if it is not on screen; raises if it cannot tell. It may call
                place() of this object
        """
        self._links_of = links_of
        self._find = find
        self._searches: dict[str, asyncio.Future[Region | None]] = {}

    async def place(
        self,
        search_regions: SearchRegions,
        pattern: Pattern,
        areas_of: Callable[[], list[Region] | None],
        *,
        in_picture: bool = False,
    ) -> PlacedRegions:
        """Find the images that search regions are linked to.

        Args:
            search_regions: Regions, some of them linked to an image
            pattern: What will be searched for in them
            areas_of: Gives the areas that will be searched, in the coordinates that
                find returns, or None if nothing will be. A linked region must hold
                the pattern inside one of them. If this raises, no region can be searched
            in_picture: Whether a picture is searched instead of the screen. All
                regions are then relative to its top left

        Returns:
            The regions without links, in absolute coordinates, and why others are
            missing
        """
        try:
            areas = areas_of()
        except Exception as e:
            cause = f"nothing to search: {type(e).__name__}: {e}"
            return PlacedRegions(SearchRegions(), [UnplacedRegion(cause)])
        unplaced: list[UnplacedRegion] = []
        placed: list[Region] = []
        monitor = None if in_picture else search_regions.monitor_index
        for region in search_regions.regions:
            try:
                placed.append(region if monitor is None else on_screen(region, monitor))
            except ValueError as e:
                unplaced.append(UnplacedRegion(f"search region {region}: {e}"))

        linked = await asyncio.gather(
            *(
                self._place_link(image_id, search_regions.linked_from, pattern, areas)
                for image_id in dict.fromkeys(search_regions.unplaced_links)
            )
        )
        for result in linked:
            if isinstance(result, UnplacedRegion):
                unplaced.append(result)
            else:
                placed.append(result)
        return PlacedRegions(SearchRegions(placed), unplaced)

    async def _place_link(
        self,
        image_id: str,
        owner: str | None,
        pattern: Pattern,
        areas: list[Region] | None,
    ) -> Region | UnplacedRegion:
        region_name = f"the search region linked to image '{image_id}' has no place"
        # First, since a link that is followed in a circle would wait for itself
        if cycle := self._cycle(owner, image_id):
            path = " -> ".join(f"'{i}'" for i in cycle)
            return UnplacedRegion(f"{region_name}: the links go in a circle, {path}")
        if self._links_of(image_id) is None:
            return UnplacedRegion(
                f"{region_name}: no StateImage that can be searched for has this ID"
            )
        try:
            found = await self._found(image_id)
        except LinkedImageUnknownError as e:
            return UnplacedRegion(f"{region_name}: {e}", e.absent)
        except Exception as e:
            return UnplacedRegion(f"{region_name}: {e or type(e).__name__}")
        if found is None:
            return UnplacedRegion(
                f"{region_name}: the image is not on screen", frozenset([image_id])
            )
        if areas is not None and not any(_can_hold(found, pattern, a) for a in areas):
            return UnplacedRegion(
                f"{region_name}: where the image is, {found}, the searched "
                f"{' or '.join(map(str, areas))} has no room for '{pattern.name}'"
            )
        return found

    async def _found(self, image_id: str) -> Region | None:
        if image_id not in self._searches:
            self._searches[image_id] = asyncio.ensure_future(self._find(image_id))
        return await self._searches[image_id]

    def _cycle(self, owner: str | None, linked: str) -> list[str] | None:
        """The way from the owner over the linked image back to it, if there is one."""
        if owner is None:
            return None
        ways = [[owner, linked]]
        seen = {linked}
        for way in ways:
            if way[-1] == owner:
                return way
            for image_id in self._links_of(way[-1]) or ():
                if image_id not in seen:
                    seen.add(image_id)
                    ways.append([*way, image_id])
        return None


def on_screen(region: Region, monitor_index: int | None) -> Region:
    """Convert a region of a capture to absolute screen coordinates. In mock mode
    there is no screen, and the region is returned as it is.

    Args:
        region: Region relative to what was captured
        monitor_index: The monitor that was captured, None for all of them

    Raises:
        ValueError: If there is no such monitor
    """
    if _is_mock():
        return region
    corner = CoordinateService.get_instance().to_screen(
        region.x, region.y, monitor_index
    )
    return Region(corner.x, corner.y, region.width, region.height)


def captured_areas(
    monitor_index: int | None, only_monitors: tuple[int, ...] = ()
) -> list[Region] | None:
    """What is searched of a capture, in absolute screen coordinates.

    Args:
        monitor_index: The monitor to capture, None for all of them
        only_monitors: The monitors to search on a capture of all of them, empty for
            the whole capture. It has no effect on a capture of one monitor.

    Returns:
        The areas that a match can lie in, None in mock mode

    Raises:
        ValueError: If one of these monitors does not exist, or the capture shows
            none of those to search
    """
    if _is_mock():
        return None
    if monitor_index is not None:
        return [_monitor_area(monitor_index)]
    desktop = CoordinateService.get_instance().get_virtual_desktop()
    if get_config().enable_multi_monitor:
        captured = Region(
            desktop.origin_x, desktop.origin_y, desktop.width, desktop.height
        )
    else:
        primary = desktop.get_primary_monitor()
        captured = _monitor_area(primary.index if primary is not None else 0)
    if not only_monitors:
        return [captured]
    on_capture = [shared_area(_monitor_area(m), captured) for m in only_monitors]
    shown = [area for area in on_capture if area is not None]
    if not shown:
        raise ValueError(
            f"the captured screen does not show monitors "
            f"{', '.join(map(str, only_monitors))}"
        )
    return joined_areas(shown)


def cut_to_monitors(
    regions: Sequence[Region],
    monitor_index: int | None,
    only_monitors: tuple[int, ...] = (),
) -> tuple[list[Region], list[str]]:
    """Get the part of each region that an image can be in.

    One that lies wholly on the monitors stays whole, also across the edge where two
    of them touch. Of any other, the largest rectangle on them is the part, so that one
    region never becomes several.

    Args:
        regions: Regions in absolute screen coordinates
        monitor_index: The monitor that the image is searched for on, None for all
        only_monitors: The monitors to search if that is None, empty for every one

    Returns:
        The parts, and why other regions have none. In mock mode there is no screen,
        and the regions are returned as they are.
    """
    if monitor_index is None and not only_monitors and not _is_mock():
        # The capture also shows the gaps between the monitors
        desktop = CoordinateService.get_instance().get_virtual_desktop()
        only_monitors = tuple(monitor.index for monitor in desktop.monitors)
    try:
        areas = captured_areas(monitor_index, only_monitors)
    except ValueError as e:
        return [], [str(e)]
    if areas is None:
        return list(regions), []
    kept: list[Region] = []
    causes: list[str] = []
    for region in regions:
        shared = [shared_area(region, area) for area in areas]
        parts = [part for part in shared if part is not None]
        if parts:
            kept.append(max(parts, key=lambda part: part.width * part.height))
        else:
            causes.append(
                f"the region {region} is outside of {' and '.join(map(str, areas))}, "
                "where the image is searched for"
            )
    return kept, causes


def _monitor_area(index: int) -> Region:
    """Where a monitor is, in absolute screen coordinates."""
    monitor = CoordinateService.get_instance().get_virtual_desktop().get_monitor(index)
    if monitor is None:
        raise ValueError(f"Monitor {index} does not exist")
    return Region(monitor.x, monitor.y, monitor.width, monitor.height)


def _is_mock() -> bool:
    """Whether finds are mocked, by the setting that they read."""
    return bool(FrameworkSettings.get_instance().core.mock)


def _can_hold(region: Region, pattern: Pattern, area: Region) -> bool:
    """Whether the part of a region inside the area has room for the pattern. A find
    skips a region that has not if there is another one, without saying so."""
    width = min(region.x + region.width, area.x + area.width) - max(region.x, area.x)
    height = min(region.y + region.height, area.y + area.height) - max(region.y, area.y)
    if pattern.pixel_data is None:
        return width > 0 and height > 0
    needed_height, needed_width = pattern.pixel_data.shape[:2]
    return bool(width >= needed_width and height >= needed_height)
