"""Factory methods for Region creation.

Provides various ways to construct Region instances.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .location import Location
    from .region import Region

logger = logging.getLogger(__name__)

FALLBACK_SCREEN_SIZE = (1920, 1080)
# Opening a window can take seconds, but the resolution of a long-lived process
# may change
MEASUREMENT_LIFETIME_SECONDS = 60.0

_measure_lock = threading.Lock()
_measured: tuple[float, tuple[int, int]] | None = None
"""When the screen was last measured, and its size. The fallback is never kept."""


class RegionFactory:
    """Factory for creating Region instances following Single Responsibility Principle."""

    @staticmethod
    def from_xywh(x: int, y: int, w: int, h: int) -> Region:
        """Create Region from x, y, width, height.

        Args:
            x: X coordinate
            y: Y coordinate
            w: Width
            h: Height

        Returns:
            New Region instance
        """
        from .region import Region

        return Region(x=x, y=y, width=w, height=h)

    @staticmethod
    def from_bounds(x1: int, y1: int, x2: int, y2: int) -> Region:
        """Create Region from bounding coordinates.

        Args:
            x1: Left x coordinate
            y1: Top y coordinate
            x2: Right x coordinate
            y2: Bottom y coordinate

        Returns:
            New Region instance
        """
        from .region import Region

        return Region(x=x1, y=y1, width=x2 - x1, height=y2 - y1)

    @staticmethod
    def from_locations(loc1: Location, loc2: Location) -> Region:
        """Create Region as bounding box of two locations.

        Args:
            loc1: First location
            loc2: Second location

        Returns:
            New Region containing both locations
        """
        x1 = min(loc1.x, loc2.x)
        y1 = min(loc1.y, loc2.y)
        x2 = max(loc1.x, loc2.x)
        y2 = max(loc1.y, loc2.y)
        return RegionFactory.from_bounds(x1, y1, x2, y2)

    @staticmethod
    def get_screen_dimensions() -> tuple[int, int]:
        """Get screen dimensions.

        SCREEN_WIDTH and SCREEN_HEIGHT win when both are set. Otherwise the
        display is measured, at most once a minute.

        Returns:
            (width, height) tuple
        """
        global _measured

        width = int(os.environ.get("SCREEN_WIDTH", 0))
        height = int(os.environ.get("SCREEN_HEIGHT", 0))
        if width > 0 and height > 0:
            return width, height

        # Held while measuring, so threads that arrive together open one window
        with _measure_lock:
            now = time.monotonic()
            if _measured and now - _measured[0] < MEASUREMENT_LIFETIME_SECONDS:
                return _measured[1]
            size = _measure_screen()
            if size:
                _measured = (now, size)
        return size or FALLBACK_SCREEN_SIZE


def _measure_screen() -> tuple[int, int] | None:
    """Ask the display for its size through a Tk window, or None if it has none."""
    try:
        import tkinter as tk

        root = tk.Tk()
        try:
            root.withdraw()
            width, height = root.winfo_screenwidth(), root.winfo_screenheight()
        finally:
            root.destroy()
    except Exception as e:  # Without tkinter or a display there is no size
        logger.debug(f"Could not measure the screen: {e}")
        return None
    return (width, height) if width > 0 and height > 0 else None
