"""MSS-based screen capture implementation.

# MSS Monitor Indexing and Virtual Desktop
# =========================================
#
# MSS uses a special indexing scheme for monitors:
#
#   monitors[0] = Virtual Desktop (all monitors combined)
#   monitors[1] = First physical monitor
#   monitors[2] = Second physical monitor
#   ...
#
# The Virtual Desktop (monitors[0]) is crucial for multi-monitor automation:
# - Its origin is (min_x, min_y) across the monitors, or the root window's on X11
# - It contains the ENTIRE screen area across all monitors
# - Coordinates in the virtual desktop can be negative (for monitors left of primary)
#
# ## Example 3-Monitor Setup
#
# Physical layout:
#     Left Monitor: x=-1920, y=702, 1920x1080
#     Primary (center): x=0, y=0, 3840x2160
#     Right Monitor: x=3840, y=702, 1920x1080
#
# MSS monitors array:
#     monitors[0]: Virtual Desktop - left=-1920, top=0, width=7680, height=2160
#     monitors[1]: Left - left=-1920, top=702, width=1920, height=1080
#     monitors[2]: Primary - left=0, top=0, width=3840, height=2160
#     monitors[3]: Right - left=3840, top=702, width=1920, height=1080
#
# Note: The virtual desktop origin (monitors[0]) has top=0, NOT top=702!
# This is because the primary monitor starts at y=0, which is the minimum Y.
#
# ## Coordinate Translation for Mouse Actions
#
# When FIND captures monitors[0] (virtual desktop), match coordinates are relative
# to the virtual desktop origin (-1920, 0 in our example). To convert these to
# absolute screen coordinates for the input controllers:
#
#     absolute_x = match_x + virtual_desktop_left  # e.g., 65 + (-1920) = -1855
#     absolute_y = match_y + virtual_desktop_top   # e.g., 1372 + 0 = 1372
#
# In Python, CoordinateService (coordinates/service.py) does this calculation, through
# ActionResult.to_screen. TargetResolver (action_executors/target_resolver.py) gives the
# point that a mouse action acts on.
"""

import time
from pathlib import Path
from typing import ClassVar

import mss
import mss.base
import mss.tools
from PIL import Image

from ...exceptions import ScreenCaptureException
from ...logging import get_logger
from ...primary_monitor import marked_primary
from ..config import HALConfig
from ..interfaces.screen_capture import IScreenCapture, Monitor

logger = get_logger(__name__)


class MSSScreenCapture(IScreenCapture):
    """Fast screen capture implementation using MSS.

    MSS provides direct system-level screen capture without dependencies
    on GUI automation libraries, resulting in 10-50x faster captures.
    """

    _dpi_awareness_set: ClassVar[bool]

    def __init__(self, config: HALConfig | None = None) -> None:
        """Initialize MSS screen capture.

        Args:
            config: HAL configuration
        """
        self.config = config or HALConfig()

        # CRITICAL: Set DPI awareness BEFORE any screen operations
        # This must happen before creating mss instance or detecting monitors
        self._set_dpi_awareness_once()

        self._sct = None  # Will be lazily initialized per thread
        self._monitors = self._detect_monitors()

        # Caching
        self._cache: dict[str, Image.Image] = {}
        self._cache_timestamps: dict[str, float] = {}
        self._cache_enabled = self.config.capture_cache_enabled
        self._cache_ttl = self.config.capture_cache_ttl

        logger.info(
            "mss_capture_initialized",
            monitor_count=len(self._monitors),
            cache_enabled=self._cache_enabled,
        )

    @staticmethod
    def _create_mss_instance() -> mss.base.MSSBase:
        """Create an MSS instance without using the mss.mss() context manager.

        The mss.mss() factory deadlocks on Windows (MSS 9.0.2, Windows 11,
        125% DPI scaling). Instantiating the platform class directly avoids
        the deadlock while providing identical functionality.
        """
        import sys

        if sys.platform == "win32":
            import mss.windows

            return mss.windows.MSS()
        elif sys.platform == "darwin":
            import mss.darwin

            return mss.darwin.MSS()
        else:
            import mss.linux

            return mss.linux.MSS()

    @property
    def sct(self) -> mss.base.MSSBase:
        """Get or create thread-local mss instance.

        This ensures each thread has its own mss instance to avoid
        thread-local storage issues with Windows GDI.
        """
        import threading

        if not hasattr(self, "_thread_local"):
            self._thread_local = threading.local()

        if not hasattr(self._thread_local, "sct"):
            self._thread_local.sct = self._create_mss_instance()
            logger.debug(
                "mss_instance_created", thread_id=threading.current_thread().ident
            )

        return self._thread_local.sct

    def _detect_monitors(self) -> list[Monitor]:
        """Detect all available monitors.

        Returns:
            List of Monitor objects

        Note:
            MSS monitors[0] is the virtual desktop (all monitors combined).
            We skip it here and only return physical monitors.
            See module docstring for details on the coordinate system.
            A monitor is marked as primary only if the system marks it.
        """
        monitors = []
        mss_monitors = self.sct.monitors
        primary = marked_primary(mss_monitors)

        # Skip index 0 as it's the combined virtual monitor (see module docstring)
        # Physical monitors start at index 1
        for i, mon in enumerate(mss_monitors[1:], 1):
            monitor = Monitor(
                index=i - 1,  # 0-based index
                x=mon["left"],
                y=mon["top"],
                width=mon["width"],
                height=mon["height"],
                scale=(
                    1.0 if not self.config.enable_dpi_scaling else self._get_dpi_scale()
                ),
                is_primary=(i - 1 == primary),
                name=f"Monitor {i}",
            )
            monitors.append(monitor)

            logger.debug(
                "monitor_detected",
                index=monitor.index,
                bounds=monitor.bounds,
                scale=monitor.scale,
                is_primary=monitor.is_primary,
                raw_mss_data=mon,
            )

        return monitors

    @staticmethod
    def _set_dpi_awareness_once() -> None:
        """Set DPI awareness once per process (Windows only).

        Requires Windows 10 1703+ for Per-Monitor DPI Awareness V2.
        This prevents DPI virtualization and ensures correct multi-monitor support.
        """
        import sys

        if sys.platform != "win32":
            return

        # Skip if already set (static flag)
        if hasattr(MSSScreenCapture, "_dpi_awareness_set"):
            return

        try:
            import ctypes

            # Set Per-Monitor DPI Awareness V2 (Windows 10 1703+)
            shcore = ctypes.windll.shcore
            # PROCESS_PER_MONITOR_DPI_AWARE_V2 = 2
            result = shcore.SetProcessDpiAwareness(2)

            # S_OK = 0, E_ACCESSDENIED = -2147024891 (already set by another component)
            if result == 0 or result == -2147024891:
                MSSScreenCapture._dpi_awareness_set = True
                logger.debug("dpi_awareness_set", mode="per_monitor_v2", result=result)
            else:
                logger.warning("dpi_awareness_unexpected_result", result=result)
                MSSScreenCapture._dpi_awareness_set = True  # Mark as attempted

        except Exception as e:
            # Don't let DPI awareness failures crash the process
            logger.warning(
                "dpi_awareness_failed", error=str(e), error_type=type(e).__name__
            )
            MSSScreenCapture._dpi_awareness_set = (
                True  # Mark as attempted to avoid retry
            )

    def _get_dpi_scale(self) -> float:
        """Get DPI scaling factor for current system.

        Returns:
            DPI scale factor
        """
        try:
            # Platform-specific DPI detection
            import sys

            if sys.platform == "win32":
                import ctypes

                # Set DPI awareness if not already set
                self._set_dpi_awareness_once()

                # Get system DPI (this is just for logging, MSS handles actual coordinates)
                try:
                    user32 = ctypes.windll.user32
                    dpi = user32.GetDpiForSystem()
                    return dpi / 96.0
                except (OSError, AttributeError):
                    return 1.0
            elif sys.platform == "darwin":
                # macOS typically uses 2x for Retina displays
                # This would need proper detection via PyObjC
                return 1.0
            else:
                # Linux X11
                return 1.0
        except (OSError, RuntimeError, ValueError, AttributeError) as e:
            logger.debug(f"Could not detect DPI scale: {e}")
            return 1.0

    def capture_screen(self, monitor: int | None = None) -> Image.Image:
        """Capture entire screen or specific monitor.

        Args:
            monitor: Monitor index (0-based), None for all monitors, or for the
                primary one if multi-monitor support is off

        Returns:
            PIL Image of screenshot

        Raises:
            ScreenCaptureException: If capture fails
        """
        try:
            # Check cache
            cache_key = f"screen_{monitor}"
            if self._cache_enabled and self._is_cached(cache_key):
                return self._cache[cache_key]

            # Determine capture region
            if monitor is None:
                if self.config.enable_multi_monitor:
                    # Capture all monitors (virtual desktop)
                    # monitors[0] is the combined virtual desktop - coordinates in the
                    # resulting screenshot are relative to the virtual desktop origin.
                    # See module docstring.
                    sct_img = self.sct.grab(self.sct.monitors[0])
                else:
                    # Capture primary monitor only
                    primary = self.get_primary_monitor()
                    sct_img = self.sct.grab(self.sct.monitors[primary.index + 1])
            else:
                # Capture specific monitor
                if 0 <= monitor < len(self._monitors):
                    mon_dict = self.sct.monitors[monitor + 1]
                    sct_img = self.sct.grab(mon_dict)
                else:
                    raise ValueError(f"Invalid monitor index: {monitor}")

            # Convert to PIL Image
            image = Image.frombytes(
                "RGB", (sct_img.width, sct_img.height), sct_img.bgra, "raw", "BGRX"
            )

            # Update cache
            if self._cache_enabled:
                self._update_cache(cache_key, image)

            logger.debug(
                "screen_captured", monitor=monitor, size=(image.width, image.height)
            )

            return image

        except (OSError, RuntimeError, ValueError, MemoryError) as e:
            raise ScreenCaptureException(
                f"Failed to capture screen (monitor={monitor}): {e}"
            ) from e

    def capture_region(
        self, x: int, y: int, width: int, height: int, monitor: int | None = None
    ) -> Image.Image:
        """Capture specific region.

        Args:
            x: X coordinate of top-left corner
            y: Y coordinate of top-left corner
            width: Region width in pixels
            height: Region height in pixels
            monitor: Optional monitor index for relative coordinates

        Returns:
            PIL Image of region

        Raises:
            ScreenCaptureException: If capture fails
        """
        try:
            # Build region dict for mss
            region = {"left": x, "top": y, "width": width, "height": height}

            # Adjust for monitor offset if specified
            if monitor is not None:
                if 0 <= monitor < len(self._monitors):
                    mon = self.sct.monitors[monitor + 1]
                    region["left"] += mon["left"]
                    region["top"] += mon["top"]
                else:
                    raise ValueError(f"Invalid monitor index: {monitor}")

            # Check cache
            cache_key = f"region_{x}_{y}_{width}_{height}_{monitor}"
            if self._cache_enabled and self._is_cached(cache_key):
                return self._cache[cache_key]

            # Capture region
            sct_img = self.sct.grab(region)

            # Convert to PIL Image
            image = Image.frombytes(
                "RGB", (sct_img.width, sct_img.height), sct_img.bgra, "raw", "BGRX"
            )

            # Update cache
            if self._cache_enabled:
                self._update_cache(cache_key, image)

            logger.debug(
                "region_captured", region=(x, y, width, height), monitor=monitor
            )

            return image

        except (OSError, RuntimeError, ValueError, MemoryError) as e:
            raise ScreenCaptureException(
                f"Failed to capture region (monitor={monitor}): {e}"
            ) from e

    def get_monitors(self) -> list[Monitor]:
        """Get list of available monitors.

        Returns:
            List of Monitor objects
        """
        return self._monitors.copy()

    def get_desktop_origin(self) -> tuple[int, int]:
        """Get the screen position of a capture of all monitors."""
        desktop = self.sct.monitors[0]
        return desktop["left"], desktop["top"]

    def get_primary_monitor(self) -> Monitor:
        """Get primary monitor.

        Returns:
            The monitor that the system marks as primary, or the first one if it
            marks none

        Raises:
            RuntimeError: If no monitors are available
        """
        for monitor in self._monitors:
            if monitor.is_primary:
                return monitor
        # Fallback to first monitor
        if self._monitors:
            return self._monitors[0]
        raise RuntimeError("No monitors available")

    def get_screen_size(self) -> tuple[int, int]:
        """Get screen size.

        Returns:
            Tuple of (width, height) in pixels
        """
        primary = self.get_primary_monitor()
        return (primary.width, primary.height)

    def get_pixel_color(
        self, x: int, y: int, monitor: int | None = None
    ) -> tuple[int, int, int]:
        """Get color of pixel at coordinates.

        Args:
            x: X coordinate
            y: Y coordinate
            monitor: Optional monitor index

        Returns:
            RGB color tuple
        """
        try:
            # Adjust coordinates for monitor
            if monitor is not None:
                if 0 <= monitor < len(self._monitors):
                    mon = self._monitors[monitor]
                    x += mon.x
                    y += mon.y
                else:
                    raise ValueError(f"Invalid monitor index: {monitor}")

            # Capture single pixel
            region = {"left": x, "top": y, "width": 1, "height": 1}

            sct_img = self.sct.grab(region)

            # Extract RGB values from BGRA
            # MSS returns BGRA format
            pixel = sct_img.pixel(0, 0)  # Get pixel at (0,0) of 1x1 capture
            return pixel[:3]  # type: ignore[no-any-return]

        except (OSError, RuntimeError, ValueError) as e:
            logger.error(
                "get_pixel_color_failed", x=x, y=y, monitor=monitor, error=str(e)
            )
            return (0, 0, 0)

    def save_screenshot(
        self,
        filepath: str,
        monitor: int | None = None,
        region: tuple[int, int, int, int] | None = None,
    ) -> str:
        """Save screenshot to file.

        Args:
            filepath: Path to save screenshot
            monitor: Optional monitor to capture
            region: Optional region (x, y, width, height)

        Returns:
            Path where screenshot was saved

        Raises:
            ScreenCaptureException: If save fails
        """
        try:
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)

            # Capture image
            if region:
                image = self.capture_region(*region, monitor=monitor)
            else:
                image = self.capture_screen(monitor=monitor)

            # Save image
            image.save(path)

            logger.info(
                "screenshot_saved", path=str(path), size=(image.width, image.height)
            )

            return str(path)

        except (OSError, RuntimeError, ValueError, MemoryError) as e:
            raise ScreenCaptureException(
                f"Failed to save screenshot (monitor={monitor}): {e}"
            ) from e

    def _is_cached(self, key: str) -> bool:
        """Check if cache entry is valid.

        Args:
            key: Cache key

        Returns:
            True if cached and valid
        """
        if key not in self._cache:
            return False

        timestamp = self._cache_timestamps.get(key, 0)
        age = time.time() - timestamp

        if age > self._cache_ttl:
            # Expired, remove from cache
            del self._cache[key]
            del self._cache_timestamps[key]
            return False

        return True

    def _update_cache(self, key: str, image: Image.Image) -> None:
        """Update cache entry.

        Args:
            key: Cache key
            image: Image to cache
        """
        self._cache[key] = image
        self._cache_timestamps[key] = time.time()

        # Limit cache size
        max_cache_size = 50
        if len(self._cache) > max_cache_size:
            # Remove oldest entries
            sorted_keys = sorted(
                self._cache_timestamps.keys(), key=lambda k: self._cache_timestamps[k]
            )
            for old_key in sorted_keys[: len(self._cache) - max_cache_size]:
                del self._cache[old_key]
                del self._cache_timestamps[old_key]

    def clear_cache(self) -> None:
        """Clear screenshot cache."""
        if hasattr(self, "_cache"):
            self._cache.clear()
        if hasattr(self, "_cache_timestamps"):
            self._cache_timestamps.clear()
        logger.debug("screenshot_cache_cleared")

    def close(self) -> None:
        """Close screen capture resources."""
        if hasattr(self, "_thread_local") and hasattr(self._thread_local, "sct"):
            try:
                self._thread_local.sct.close()
            except (OSError, RuntimeError) as e:
                logger.debug(f"Error closing mss instance: {e}")
        self.clear_cache()
        logger.debug("mss_capture_closed")

    def __enter__(self) -> "MSSScreenCapture":
        """Context manager entry."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Context manager exit."""
        self.close()

    def __del__(self) -> None:
        """Destructor to ensure resources are cleaned up."""
        try:
            # Only call close if object was fully initialized
            if hasattr(self, "_cache"):
                self.close()
        except (OSError, RuntimeError):
            # OK to silently ignore cleanup errors in destructor
            pass
        # KeyboardInterrupt and SystemExit now propagate
