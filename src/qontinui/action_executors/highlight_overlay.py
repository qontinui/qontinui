"""Highlight overlay implementation for visual feedback.

This module provides a cross-platform overlay window for highlighting screen regions
using tkinter. The overlay is transparent and automatically dismisses after a
specified duration, while the caller goes on as soon as it is drawn.
"""

from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
from typing import Literal

from ..config.framework_settings import get_settings
from ..mock.mock_mode_manager import MockModeManager

logger = logging.getLogger(__name__)

DRAW_TIMEOUT_SECONDS = 30.0
UPDATE_SECONDS = 0.02


class HighlightOverlay:
    """Cross-platform transparent overlay for highlighting screen regions.

    Creates a borderless, transparent window that displays a highlight shape
    (box, circle, or arrow) at a specified screen location. The overlay
    automatically dismisses after the configured duration.

    Supports:
    - Multiple shapes: box, circle, arrow
    - Configurable color, thickness, and duration
    - Thread-safe operation
    - Automatic cleanup
    """

    def __init__(
        self,
        x: int,
        y: int,
        duration_ms: int = 2000,
        color: str = "#FF0000",
        thickness: int = 3,
        style: Literal["box", "circle", "arrow"] = "box",
        size: int = 100,
    ):
        """Initialize highlight overlay.

        Args:
            x: X coordinate of highlight center
            y: Y coordinate of highlight center
            duration_ms: Display duration in milliseconds
            color: Hex color code (e.g., "#FF0000")
            thickness: Border thickness in pixels
            style: Highlight style - "box", "circle", or "arrow"
            size: Size of the highlight shape in pixels
        """
        self.x = x
        self.y = y
        self.duration_ms = duration_ms
        self.color = color
        self.thickness = thickness
        self.style = style
        self.size = size
        self._settled = threading.Event()
        """Set once the overlay is drawn or has failed."""
        self._error: Exception | None = None

    def show(self) -> None:
        """Draw the overlay; it is removed after its duration without waiting for it.

        In mock mode nothing is drawn.

        Raises:
            RuntimeError: If the overlay was not drawn, as in headless mode
        """
        if MockModeManager.is_mock_mode():
            logger.debug("[MOCK] Highlighted at (%s, %s)", self.x, self.y)
            return
        if get_settings().core.headless:
            raise RuntimeError("Nothing can be highlighted in headless mode")
        _request(self)
        if not self._settled.wait(DRAW_TIMEOUT_SECONDS):
            raise RuntimeError(
                f"The highlight was not drawn within {DRAW_TIMEOUT_SECONDS} seconds"
            )
        if self._error is not None:
            raise RuntimeError(
                f"The highlight could not be drawn: {self._error}"
            ) from self._error

    def _draw(self, root: tk.Tk) -> None:
        """Open the window with the shape, to be closed after the duration."""
        window = tk.Toplevel(root)
        try:
            # Transparent, always on top and without decorations
            window.attributes("-topmost", True)
            window.attributes("-alpha", 0.7)
            window.overrideredirect(True)
            try:
                # Click-through; not supported on all platforms
                window.wm_attributes("-transparentcolor", "white")
            except tk.TclError:
                pass

            window_size = self.size + 40  # Add padding
            left = self.x - window_size // 2
            top = self.y - window_size // 2
            window.geometry(f"{window_size}x{window_size}+{left}+{top}")
            canvas = tk.Canvas(
                window,
                width=window_size,
                height=window_size,
                bg="white",
                highlightthickness=0,
            )
            canvas.pack()
            self._draw_shape(canvas)
            window.update()
        except BaseException:
            window.destroy()
            raise
        window.after(self.duration_ms, window.destroy)

    def _draw_shape(self, canvas: tk.Canvas) -> None:
        """Draw the highlight shape on the canvas."""
        center = self.size // 2 + 20  # Center point with padding
        half_size = self.size // 2

        if self.style == "box":
            self._draw_box(canvas, center, half_size)
        elif self.style == "circle":
            self._draw_circle(canvas, center, half_size)
        elif self.style == "arrow":
            self._draw_arrow(canvas, center, half_size)
        else:
            logger.warning(f"Unknown highlight style: {self.style}, using box")
            self._draw_box(canvas, center, half_size)

    def _draw_box(self, canvas: tk.Canvas, center: int, half_size: int) -> None:
        """Draw a rectangular box.

        Args:
            canvas: Canvas to draw on
            center: Center coordinate
            half_size: Half the size of the box
        """
        x1 = center - half_size
        y1 = center - half_size
        x2 = center + half_size
        y2 = center + half_size

        canvas.create_rectangle(
            x1,
            y1,
            x2,
            y2,
            outline=self.color,
            width=self.thickness,
        )

    def _draw_circle(self, canvas: tk.Canvas, center: int, half_size: int) -> None:
        """Draw a circle.

        Args:
            canvas: Canvas to draw on
            center: Center coordinate
            half_size: Radius of the circle
        """
        x1 = center - half_size
        y1 = center - half_size
        x2 = center + half_size
        y2 = center + half_size

        canvas.create_oval(
            x1,
            y1,
            x2,
            y2,
            outline=self.color,
            width=self.thickness,
        )

    def _draw_arrow(self, canvas: tk.Canvas, center: int, half_size: int) -> None:
        """Draw a downward-pointing arrow.

        Args:
            canvas: Canvas to draw on
            center: Center coordinate
            half_size: Half the size of the arrow
        """
        # Arrow shaft (vertical line)
        shaft_top_y = center - half_size
        shaft_bottom_y = center + half_size // 2

        canvas.create_line(
            center,
            shaft_top_y,
            center,
            shaft_bottom_y,
            fill=self.color,
            width=self.thickness,
        )

        # Arrow head (triangle pointing down)
        arrow_width = half_size // 2

        # Triangle points
        points = [
            center - arrow_width,
            shaft_bottom_y,  # Left point
            center + arrow_width,
            shaft_bottom_y,  # Right point
            center,
            center + half_size,  # Bottom point
        ]

        canvas.create_polygon(
            points,
            fill=self.color,
            outline=self.color,
            width=self.thickness,
        )


_requests: queue.SimpleQueue[HighlightOverlay] = queue.SimpleQueue()
_drawer: threading.Thread | None = None
_drawer_lock = threading.Lock()


def _request(overlay: HighlightOverlay) -> None:
    """Have the drawing thread draw the overlay."""
    global _drawer
    with _drawer_lock:
        if _drawer is None or not _drawer.is_alive():
            _drawer = threading.Thread(
                target=_draw_requests,
                args=(_requests,),
                name="highlight-overlay",
                daemon=True,
            )
            _drawer.start()
    _requests.put(overlay)


def _draw_requests(requests: queue.SimpleQueue[HighlightOverlay]) -> None:
    """Draw every requested overlay and keep the open ones up to date.

    One thread does this as long as the process runs: Tk crashes the process when
    it is started in a second thread.
    """
    root: tk.Tk | None = None
    showing = False
    while True:
        try:
            overlay = requests.get(timeout=UPDATE_SECONDS if showing else None)
        except queue.Empty:
            overlay = None
        try:
            if root is None:
                root = tk.Tk()
                root.withdraw()
            if overlay is not None:
                overlay._draw(root)
            root.update()
        except Exception as e:
            logger.error(f"Error drawing a highlight: {e}")
            if overlay is not None:
                overlay._error = e
        showing = root is not None and bool(root.winfo_children())
        if overlay is not None:
            overlay._settled.set()
