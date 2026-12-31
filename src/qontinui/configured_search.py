"""What the project configuration says about searching for a StateImage's images.

Shared by everything that turns a configured StateImage into runtime patterns:
action targets, the FIND_STATE action and the navigation state loader.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class SearchedMonitors:
    """Where one image of a StateImage is looked for."""

    capture: int | None
    """0-based index of the monitor to capture, None for all monitors."""
    only: tuple[int, ...] = ()
    """The monitors a match has to be on when all of them are captured, empty if
    it can be on any. Each is a 0-based index, and no monitor is named twice."""


def monitor_to_search(
    monitors: list[int], image_id: str | None, default: int | None
) -> SearchedMonitors:
    """Choose where to look for one image of a StateImage.

    Args:
        monitors: What state_image_monitors gives for the StateImage
        image_id: ID of the image, whose registered monitors are used if the
            StateImage names none
        default: Monitor to use if neither names one, or None for all monitors

    Returns:
        The monitor to capture and the monitors to search on it. An image on
        one monitor is searched on a capture of that monitor. One on several
        monitors is searched on a capture of all monitors, and only on its own
        ones, unless an entry is negative: that means every monitor.
    """
    monitors = monitors or _registered_monitors(image_id)
    distinct = tuple(dict.fromkeys(monitors))
    if len(distinct) > 1:
        everywhere = any(monitor < 0 for monitor in distinct)
        return SearchedMonitors(None, () if everywhere else distinct)
    return SearchedMonitors(first_monitor(monitors) if monitors else default)


def _registered_monitors(image_id: str | None) -> list[int]:
    metadata = registry.get_image_metadata(image_id) if image_id else None
    return (metadata or {}).get("monitors") or []


@dataclass(frozen=True)
class ImageSettings:
    """How one image of a StateImage is configured to be searched."""

    image_id: str

    state_image: StateImage | None
    """The configured StateImage of the image, None if it belongs to none."""

    pattern: Pattern | None
    """The pattern of the StateImage that names the image, None if none does."""

    monitors: list[int]
    """The monitors the StateImage is on, for monitor_to_search."""

    @property
    def similarity(self) -> float | None:
        """The similarity to search at: that of the pattern, else the threshold of
        the StateImage, limited to 0-1, or None if neither is configured.

        Raises:
            ValueError: If it is not a number
        """
        similarity = self.pattern.similarity if self.pattern is not None else None
        if similarity is None and self.state_image is not None:
            similarity = self.state_image.threshold
        return registry.limit_similarity(self.image_id, similarity)

    @property
    def search_regions(self) -> SearchRegions:
        """See configured_search_regions. A new object each time."""
        if self.state_image is None:
            return SearchRegions()
        return configured_search_regions(self.state_image, self.pattern)


def image_settings(
    state_image_id: str | None,
    state_image: StateImage | None,
    image_ids: Sequence[str],
) -> list[ImageSettings]:
    """Get how the images of a StateImage are configured to be searched.

    Args:
        state_image_id: The key of the StateImage in the registry, if it has one
        state_image: The configured StateImage, None if the key is of a plain image
        image_ids: IDs of the images to search for

    Returns:
        The settings of each image, in the order of the IDs
    """
    patterns = state_image.patterns if state_image is not None else []
    owners = registry.resolve_configured_patterns(
        state_image_id, list(image_ids), [(p.image_id, p) for p in patterns]
    )
    monitors = state_image_monitors(
        state_image_id, state_image.monitors if state_image is not None else None
    )
    return [
        ImageSettings(image_id, state_image, owner, monitors)
        for image_id, owner in zip(image_ids, owners, strict=True)
    ]


def configured_search_regions(
    state_image: StateImage, pattern: Pattern | None
) -> SearchRegions:
    """Find the regions one image of a StateImage is configured to be searched in.

    The pattern's regions win over those of its StateImage. A region without an
    area is ignored, unless it is linked to another StateImage: such a region is
    wherever that one is found, and its own place and size mean nothing. Only the
    link is returned, because nothing can be found when a project is loaded.

    Args:
        state_image: Configured StateImage the image belongs to
        pattern: The pattern that names the image, or None if none does

    Returns:
        The regions and links, empty for the whole screen. The regions are relative
        to the first monitor of the StateImage, or absolute if it selects no single
        one. LinkedImages.place() gives the links a place.
    """
    name = state_image.id or state_image.name
    boxes = _extracted_boxes(state_image)
    chosen, without_area = _winning_regions(state_image, pattern, boxes)
    if without_area:
        logger.warning(f"Ignoring the search regions of '{name}' without an area")
    if boxes:
        logger.info(
            f"Not limiting '{name}' to the page boxes written by extraction: "
            f"{', '.join(sorted(boxes))}"
        )
    if not chosen:
        return SearchRegions()

    limits = SearchRegions(
        [
            Region(r.x, r.y, r.width, r.height)
            for r in chosen
            if not r.reference_image_id
        ]
    )
    limits.monitor_index = first_monitor(state_image.monitors)
    limits.linked_images = _links(chosen)
    limits.linked_from = state_image.id or None
    return limits


def linked_state_images(state_image: StateImage) -> list[str]:
    """Get the IDs of the StateImages that search regions of this one are linked to.

    Only the regions that win for one of its images count.
    """
    registered = registry.get_state_image_pattern_ids(state_image.id) or []
    patterns: list[Pattern | None] = list(state_image.patterns)
    if not patterns or set(registered) - {p.image_id for p in state_image.patterns}:
        patterns.append(None)  # An image that no pattern names
    boxes = _extracted_boxes(state_image)
    return _links(
        region
        for pattern in patterns
        for region in _winning_regions(state_image, pattern, boxes)[0]
    )


def _links(regions: Iterable[SearchRegion]) -> list[str]:
    linked = (r.reference_image_id for r in regions if r.reference_image_id)
    return list(dict.fromkeys(linked))


def _winning_regions(
    state_image: StateImage, pattern: Pattern | None, boxes: set[str]
) -> tuple[list[SearchRegion], bool]:
    """The regions of the pattern, else of the StateImage, without the page boxes,
    and whether one without an area was left out."""
    without_area = False
    for level in (pattern, state_image):
        regions = level.search_regions if level is not None else []
        regions = [r for r in regions if r.id not in boxes]
        usable = [r for r in regions if r.reference_image_id or _has_area(r)]
        without_area = without_area or len(usable) < len(regions)
        if usable:
            return usable, without_area
    return [], without_area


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
