"""Apply a search region to a captured frame, exactly once.

A find captures the whole screen (or the whole monitor) and crops it here.
Regions, matches and cached locations then all use the coordinates of that
frame, whether or not a search region was given.
"""

from typing import Any

import numpy as np

from ..model.element import Region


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
