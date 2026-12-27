"""Apply a search region to a captured frame, exactly once.

A find captures the whole screen (or the whole monitor) and crops it here.
Regions, matches and cached locations then all use the coordinates of that
frame, whether or not a search region was given.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PIL import Image as PILImage

from ..model.element import Image, Region

if TYPE_CHECKING:
    from .screenshot.pure_actions_provider import PureActionsScreenshotProvider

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
) -> list[Crop]:
    """Crop a captured frame, or an image, to every search region that overlaps it.

    A region that has its centre on the frame, or covers the centre of the
    frame, comes before one that only reaches onto it from another monitor.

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

    Returns:
        One crop per region on the frame, or the whole frame if there are
        no regions.

    Raises:
        ValueError: If no search region overlaps the frame, or the regions
            belong to a monitor that does not exist
    """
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
        cropped = crop_to_region(frame, region)
        if cropped is not None:
            crops.append(cropped)
    if crops:
        return crops

    tried = " or ".join(str(region) for region in regions)
    searched = "captured screen" if screenshot_provider else "image"
    raise ValueError(f"Search region {tried} does not overlap the {searched}")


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
