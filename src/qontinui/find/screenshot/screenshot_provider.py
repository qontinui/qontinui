"""Abstract base interface for screenshot capture.

Defines the contract for screenshot capture implementations.
"""

from abc import ABC, abstractmethod

from PIL import Image

from ...model.element import Region


class ScreenshotProvider(ABC):
    """Abstract base for screenshot capture implementations.

    Provides a clean interface for capturing screenshots of the entire screen
    or specific regions. Implementations may use different capture mechanisms
    or add performance optimizations like caching.
    """

    @abstractmethod
    def capture(self, region: Region | None = None) -> Image.Image:
        """Capture screenshot of entire screen or region.

        Args:
            region: Optional region to capture. If None, captures entire screen.

        Returns:
            PIL Image of the captured screenshot.

        Raises:
            RuntimeError: If screenshot capture fails.
        """
        pass

    def frame_origin(self, monitor: int | None = None) -> tuple[int, int]:
        """Get the absolute screen position of a full capture's top-left pixel.

        Subtract it from an absolute position to get the place in the frame
        that capture() returns when it is given no region.

        Args:
            monitor: Monitor index the frame was captured from, None for all

        Returns:
            Tuple of (x, y)
        """
        return 0, 0

    def monitor_area(self, monitor: int) -> Region:
        """Get the rectangle of a monitor, in absolute screen coordinates.

        Args:
            monitor: 0-based monitor index

        Raises:
            ValueError: If there is no such monitor, or the provider does not
                know where the monitors are
        """
        raise ValueError(f"{type(self).__name__} does not know where monitor {monitor} is")
