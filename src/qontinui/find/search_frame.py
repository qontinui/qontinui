"""Apply a search region to a captured frame, exactly once.

A find captures the whole screen (or the whole monitor) and crops it here.
Regions, matches and cached locations then all use the coordinates of that
frame, whether or not a search region was given.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PIL import Image as PILImage

from ..model.element import Image, Region

if TYPE_CHECKING:
    from .screenshot.pure_actions_provider import PureActionsScreenshotProvider

logger = logging.getLogger(__name__)

type Crop = tuple[np.ndarray, Region | None]
"""Image to search, and the part of the captured frame it covers (None for all)."""


def to_bgr(picture: Any) -> np.ndarray:
    """A picture as a BGR array. Arrays are BGR already, PIL images RGB(A).

    Raises:
        TypeError: If it is no picture
        ValueError: If it is an Image without pixels
    """
    if isinstance(picture, np.ndarray):
        return picture
    if isinstance(picture, Image):
        pixels = picture.get_mat_bgr()
        if pixels is None:
            raise ValueError(f"The image to search, {picture.name!r}, has no pixels")
        return pixels
    if isinstance(picture, PILImage.Image):
        return cv2.cvtColor(np.array(picture.convert("RGB")), cv2.COLOR_RGB2BGR)
    raise TypeError(f"Cannot search a {type(picture).__name__}: it is no image")


def crop_to_search_regions(
    frame: np.ndarray,
    regions: list[Region],
    screenshot_provider: PureActionsScreenshotProvider | None,
    monitor_index: int | None,
    *,
    regions_are_absolute: bool = False,
    regions_monitor: int | None = None,
    only_monitors: Sequence[int] = (),
) -> list[Crop]:
    """Crop a captured frame, or an image, to every search region that overlaps it.

    A region that has its centre on the frame, or covers the centre of the
    frame, comes before one that only reaches onto it from another monitor.

    A capture of all monitors can be limited to some of them. Each region is
    then cut to its part on each of those monitors, so that a match lies
    wholly on one of them.

    Args:
        frame: Whole captured frame, or image
        regions: Search regions. They are relative to regions_monitor if that is
            given, else to the captured monitor if there is one and
            regions_are_absolute is not set, and absolute otherwise. An image has
            no place on the screen: it stands for what the regions are relative
            to, so its top left is their origin.
        screenshot_provider: Provider that captured the frame, None for an image
        monitor_index: Monitor that was captured (None = all monitors)
        regions_are_absolute: Whether the regions are absolute on a monitor too
        regions_monitor: Monitor the regions belong to, whichever one was captured
        only_monitors: Monitors to search on a capture of all monitors, empty
            for all of them. It has no effect on a capture of one monitor, nor
            on an image.

    Returns:
        One crop per region on the frame, or the whole frame if there are
        no regions. With only_monitors, one crop per part of a region on one of
        those monitors, or one per monitor if there are no regions.

    Raises:
        ValueError: If no search region overlaps the frame, or the monitors to
            search on it, if the frame shows none of those monitors, or if the
            regions belong to a monitor that does not exist. A monitor to
            search that does not exist fails the search as well: the image is
            not looked for on the others. One that exists but is not on the
            frame is left out, as long as another one is, with a warning the
            first time.
    """
    limits: list[Region] | None = None
    on_monitors = ""
    if only_monitors and screenshot_provider and monitor_index is None:
        frame_x, frame_y = screenshot_provider.frame_origin(None)
        shown: dict[int, tuple[Any, Region]] = {}
        missing: list[int] = []
        for monitor in dict.fromkeys(only_monitors):
            area = screenshot_provider.monitor_area(monitor)
            cropped = crop_to_region(frame, area.offset(-frame_x, -frame_y))
            if cropped is None:
                missing.append(monitor)
            else:
                shown[monitor] = cropped
        if missing and not shown:
            raise ValueError(_not_shown(missing))
        if missing:
            _warn_not_shown(tuple(missing), tuple(shown))
        if not regions:
            return list(shown.values())
        limits = [area for _, area in shown.values()]
        on_monitors = f"monitors {', '.join(map(str, shown))}"

    if not regions:
        return [(frame, None)]

    if regions_monitor is None and not regions_are_absolute:
        regions_monitor = monitor_index
    # Where the frame starts, in the coordinates of the regions
    origin_x, origin_y = 0, 0
    if screenshot_provider and (
        regions_monitor is None or regions_monitor != monitor_index
    ):
        origin_x, origin_y = screenshot_provider.frame_origin(monitor_index)
        if regions_monitor is not None:
            try:
                monitor_x, monitor_y = screenshot_provider.frame_origin(regions_monitor)
            except IndexError:
                raise ValueError(
                    f"Search region {regions[0]} is on monitor {regions_monitor}, "
                    "which does not exist"
                ) from None
            origin_x, origin_y = origin_x - monitor_x, origin_y - monitor_y

    frame_height, frame_width = frame.shape[:2]

    def only_reaches_over(region: Region) -> bool:
        x = region.x + region.width / 2
        y = region.y + region.height / 2
        centred_on_frame = 0 <= x < frame_width and 0 <= y < frame_height
        covers_centre = (
            abs(x - frame_width / 2) < region.width / 2
            and abs(y - frame_height / 2) < region.height / 2
        )
        return not (centred_on_frame or covers_centre)

    on_frame = [region.offset(-origin_x, -origin_y) for region in regions]
    crops: list[Crop] = []
    for region in sorted(on_frame, key=only_reaches_over):
        for part in [region] if limits is None else _parts(region, limits):
            cropped = crop_to_region(frame, part)
            if cropped is not None:
                crops.append(cropped)
    if crops:
        return crops

    tried = " or ".join(str(region) for region in regions)
    searched = "captured screen" if screenshot_provider else "image"
    if limits is not None:
        searched = f"part of the captured screen that shows {on_monitors}"
    raise ValueError(f"Search region {tried} does not overlap the {searched}")


def _not_shown(missing: Sequence[int]) -> str:
    return f"The captured screen does not show monitors {', '.join(map(str, missing))}"


@functools.cache
def _warn_not_shown(missing: tuple[int, ...], shown: tuple[int, ...]) -> None:
    """Say once which monitors are left out. Every crop of every look would
    repeat it."""
    logger.warning(
        f"{_not_shown(missing)}: searching only monitors {', '.join(map(str, shown))}"
    )


def _parts(region: Region, limits: list[Region]) -> list[Region]:
    """The part of a region inside each of the limits that it overlaps."""
    parts: list[Region] = []
    for limit in limits:
        left, top = max(region.x, limit.x), max(region.y, limit.y)
        right = min(region.x + region.width, limit.x + limit.width)
        bottom = min(region.y + region.height, limit.y + limit.height)
        if left < right and top < bottom:
            parts.append(Region(left, top, right - left, bottom - top))
    return parts


def crop_to_region(frame: Any, region: Region) -> tuple[Any, Region] | None:
    """Crop a frame to the part of a search region that lies on it.

    Args:
        frame: Numpy array, PIL Image, or object with get_mat_bgr()
        region: Search region in frame coordinates

    Returns:
        Tuple of (cropped frame, the region it covers in frame coordinates),
        or None if the region does not overlap the frame. Add the covered
        region's x and y to a position in the crop to get frame coordinates.
    """
    if hasattr(frame, "get_mat_bgr"):
        frame = frame.get_mat_bgr()

    is_array = isinstance(frame, np.ndarray)
    frame_width, frame_height = frame.shape[1::-1] if is_array else frame.size

    left, top = max(0, region.x), max(0, region.y)
    right = min(frame_width, region.x + region.width)
    bottom = min(frame_height, region.y + region.height)
    if right <= left or bottom <= top:
        return None

    cropped = (
        frame[top:bottom, left:right]
        if is_array
        else frame.crop((left, top, right, bottom))
    )
    return cropped, Region(left, top, right - left, bottom - top)


def is_inside(inner: Region, outer: Region) -> bool:
    """Whether a region lies completely inside another one."""
    return (
        inner.x >= outer.x
        and inner.y >= outer.y
        and inner.x + inner.width <= outer.x + outer.width
        and inner.y + inner.height <= outer.y + outer.height
    )
