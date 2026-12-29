"""Screenshot provider implementation using PureActions.

Captures screenshots using the HAL abstraction through PureActions.
"""

from functools import cached_property

from PIL import Image

from ...hal.interfaces import IScreenCapture
from ...model.element import Region
from .screenshot_provider import ScreenshotProvider


class PureActionsScreenshotProvider(ScreenshotProvider):
    """Screenshot provider using PureActions for capture.

    Uses the HAL screen capture interface through PureActions to capture
    screenshots. Supports capturing the entire screen or specific regions.
    """

    def __init__(self, screen_capture: IScreenCapture | None = None) -> None:
        """Initialize provider with screen capture interface.

        Args:
            screen_capture: Optional screen capture interface.
                           If None, uses HAL factory default.
        """
        if screen_capture is not None:
            self.screen = screen_capture

    @cached_property
    def screen(self) -> IScreenCapture:
        """The screen capture, created when it is first needed."""
        from ...hal.factory import HALFactory

        return HALFactory.get_screen_capture()

    def capture(
        self, region: Region | None = None, monitor: int | None = None
    ) -> Image.Image:
        """Capture screenshot using PureActions.

        Args:
            region: Optional region to capture. If None, captures entire screen.
            monitor: Optional monitor index (0-based). If None, captures all monitors
                    (virtual desktop) when multi-monitor is enabled.

        Returns:
            PIL Image of the captured screenshot.

        Raises:
            RuntimeError: If screenshot capture fails.
        """
        try:
            if region is not None:
                # Capture specific region (monitor offset is applied by the HAL)
                image = self.screen.capture_region(
                    region.x, region.y, region.width, region.height, monitor=monitor
                )
            else:
                # Capture screen - specific monitor or all monitors
                image = self.screen.capture_screen(monitor=monitor)

            if image is None:
                raise RuntimeError("Screenshot capture returned None")

            return image

        except Exception as e:
            raise RuntimeError(f"Screenshot capture failed: {e}") from e

    def frame_origin(self, monitor: int | None = None) -> tuple[int, int]:
        """Get the absolute screen position of a full capture's top-left pixel.

        Without a monitor this is the top-left of all monitors, which is
        negative when a monitor lies left of or above the primary.
        """
        config = getattr(self.screen, "config", None)
        if monitor is not None:
            monitors = [self.screen.get_monitors()[monitor]]
        elif getattr(config, "enable_multi_monitor", True):
            monitors = self.screen.get_monitors()
        else:
            # The HAL then captures the primary monitor only
            monitors = [self.screen.get_primary_monitor()]
        return (
            min((m.x for m in monitors), default=0),
            min((m.y for m in monitors), default=0),
        )

    def monitor_area(self, monitor: int) -> Region:
        """Get the rectangle of a monitor, in absolute screen coordinates.

        Raises:
            ValueError: If there is no such monitor
        """
        monitors = self.screen.get_monitors()
        if not 0 <= monitor < len(monitors):
            raise ValueError(
                f"Monitor {monitor} does not exist: there are {len(monitors)}"
            )
        found = monitors[monitor]
        return Region(found.x, found.y, found.width, found.height)
