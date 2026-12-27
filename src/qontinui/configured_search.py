"""What the project configuration says about searching for a StateImage's images.

Shared by everything that turns a configured StateImage into runtime patterns:
action targets, the FIND_STATE action and the navigation state loader.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from . import registry
from .model.element import Region
from .model.search_regions import SearchRegions

if TYPE_CHECKING:
    from .json_executor.config_parser import Pattern, SearchRegion, StateImage

logger = logging.getLogger(__name__)

WEB_EXTRACTION_SOURCE = "web-extraction"


def first_monitor(monitors: list[int] | None) -> int | None:
    """Get the monitor a configured monitor list selects.

    Args:
        monitors: Configured monitor indices; a negative first entry means all
            monitors

    Returns:
        0-based monitor index, or None when no single monitor is selected
    """
    if not monitors or monitors[0] < 0:
        return None
    return monitors[0]


def state_image_monitors(
    state_image_id: str | None, configured: list[int] | None
) -> list[int]:
    """Get the monitors a StateImage is on: those registered for its ID, else
    those it is configured with, else none."""
    return _registered_monitors(state_image_id) or configured or []


def monitor_to_search(
    monitors: list[int], image_id: str | None, default: int | None
) -> int | None:
    """Choose the monitor to capture when looking for one image of a StateImage.

    Args:
        monitors: What state_image_monitors gives for the StateImage
        image_id: ID of the image, whose registered monitors are used if the
            StateImage names none
        default: Monitor to use if neither names one, or None for all monitors

    Returns:
        0-based monitor index, or None for all monitors, which is also what an
        image on several monitors is searched on
    """
    monitors = monitors or _registered_monitors(image_id)
    if len(set(monitors)) > 1:
        return None
    return first_monitor(monitors) if monitors else default


def _registered_monitors(image_id: str | None) -> list[int]:
    metadata = registry.get_image_metadata(image_id) if image_id else None
    return (metadata or {}).get("monitors") or []


def configured_search_regions(
    state_image: StateImage, pattern: Pattern | None
) -> SearchRegions:
    """Find the regions one image of a StateImage is configured to be searched in.

    The pattern's regions win over those of its StateImage. If the winning
    ones include a region that is linked to another image, none of them limits
    the search: a linked region's position is only the last one that was seen.
    A region without an area is ignored.

    Args:
        state_image: Configured StateImage the image belongs to
        pattern: The pattern that names the image, or None if none does

    Returns:
        The regions, empty for the whole screen. They are relative to the first
        monitor of the StateImage, or absolute if it selects no single one.
    """
    name = state_image.id or state_image.name
    boxes = _extracted_boxes(state_image)
    chosen: list[SearchRegion] = []
    for level in (pattern, state_image):
        regions = level.search_regions if level is not None else []
        regions = [r for r in regions if r.id not in boxes]
        chosen = [r for r in regions if r.reference_image_id or _has_area(r)]
        if len(chosen) < len(regions):
            logger.warning(f"Ignoring the search regions of '{name}' without an area")
        if chosen:
            break

    if len(boxes) > 0:
        logger.info(
            f"Not limiting '{name}' to the page boxes written by extraction: "
            f"{', '.join(sorted(boxes))}"
        )
    if any(r.reference_image_id for r in chosen):
        logger.warning(
            f"Searching the whole screen for '{name}': its search regions are "
            "linked to another image, which is not supported"
        )
        return SearchRegions()
    if not chosen:
        return SearchRegions()

    limits = SearchRegions([Region(r.x, r.y, r.width, r.height) for r in chosen])
    limits.monitor_index = first_monitor(state_image.monitors)
    return limits


def _has_area(region: SearchRegion) -> bool:
    return region.width > 0 and region.height > 0


def _extracted_boxes(state_image: StateImage) -> set[str]:
    """IDs of the regions web extraction wrote, which nobody asked for as a limit.

    It stores an element's place on its page both on the pattern and on the
    StateImage. A region that is on one of them only was added by a user; one that
    a user added to both looks like a page box, and is ignored as well.
    """
    if state_image.source != WEB_EXTRACTION_SOURCE:
        return set()
    on_patterns = {r.id for p in state_image.patterns for r in p.search_regions}
    return on_patterns & {r.id for r in state_image.search_regions}
