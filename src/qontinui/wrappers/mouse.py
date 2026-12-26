"""Mouse wrapper for mock/live automation switching.

Based on Brobot's wrapper pattern - provides stable API that routes
to mock or live implementation based on execution mode.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..hal.interfaces.input_controller import IInputController

from ..hal.interfaces.input_controller import MouseButton, MousePosition
from ..mock.mock_input import MockInput
from ..mock.mock_mode_manager import MockModeManager
from ..reporting import EventType, emit_event

logger = logging.getLogger(__name__)


class Mouse:
    """Wrapper for mouse operations that routes to mock or live implementation.

    This wrapper provides a stable API for mouse operations while allowing
    the underlying implementation to switch between mock and live modes.

    In mock mode:
    - All operations complete instantly (no real mouse movement)
    - State tracked for testing verification

    In live mode:
    - Uses HAL input controller for real mouse operations
    - Actual system mouse control

    Example usage:
        Mouse.move(100, 200)  # Move to coordinates (real or simulated)
        Mouse.click(300, 400)  # Click at coordinates
    """

    _mock_input = MockInput()
    _controller: IInputController | None = None
    _controller_lock = threading.Lock()

    @classmethod
    def _get_controller(cls) -> IInputController:
        """Lazy initialization of input controller.

        Uses double-check locking pattern for thread-safe singleton.
        """
        if cls._controller is None:
            with cls._controller_lock:
                if cls._controller is None:
                    from ..hal.factory import HALFactory

                    cls._controller = HALFactory.get_input_controller()
        return cls._controller

    @classmethod
    def move(cls, x: int, y: int, duration: float = 0.0) -> bool:
        """Move mouse to absolute position.

        In mock mode: Updates mock position instantly
        In live mode: Moves actual mouse cursor

        Args:
            x: Target X coordinate
            y: Target Y coordinate
            duration: Movement duration in seconds (0 for instant)

        Returns:
            True if successful
        """
        is_mock = MockModeManager.is_mock_mode()

        logger.debug(
            f"Mouse.move() called: x={x}, y={y}, duration={duration}, is_mock={is_mock}"
        )

        if is_mock:
            result = cls._mock_input.mouse_move(x, y, duration)
            logger.debug(f"[MOCK] Mouse moved to ({x}, {y})")
        else:
            controller = cls._get_controller()
            # Debug: log controller info
            logger.debug(
                f"Mouse.move() calling controller.mouse_move(), controller type: {type(controller).__name__}"
            )
            result = controller.mouse_move(x, y, duration)
            logger.debug(f"Mouse.move() controller.mouse_move() returned: {result}")
            logger.debug(f"[LIVE] Mouse moved to ({x}, {y})")

        # Emit event after successful move
        if result:
            emit_event(
                EventType.MOUSE_MOVED,
                data={
                    "x": x,
                    "y": y,
                    "duration": duration,
                    "mode": "mock" if is_mock else "live",
                },
            )

        return result

    @classmethod
    def move_relative(cls, dx: int, dy: int, duration: float = 0.0) -> bool:
        """Move mouse relative to current position.

        Args:
            dx: X offset
            dy: Y offset
            duration: Movement duration in seconds

        Returns:
            True if successful
        """
        if MockModeManager.is_mock_mode():
            return cls._mock_input.mouse_move_relative(dx, dy, duration)
        else:
            controller = cls._get_controller()
            return controller.mouse_move_relative(dx, dy, duration)

    @classmethod
    def _emit_mouse_clicked(
        cls,
        x: int | None,
        y: int | None,
        button: MouseButton,
        clicks: int,
        is_mock: bool,
    ) -> None:
        """Emit a MOUSE_CLICKED event with standard metadata.

        Shared by all public click entrypoints so every click path is
        equally observable over the WebSocket event bridge.
        """
        emit_event(
            EventType.MOUSE_CLICKED,
            data={
                "x": x,
                "y": y,
                "button": button.value,
                "clicks": clicks,
                "click_type": "double" if clicks > 1 else "single",
                "target_type": "coordinates",
                "timestamp": time.time(),
                "mode": "mock" if is_mock else "live",
            },
        )

    @classmethod
    def click(
        cls,
        x: int | None = None,
        y: int | None = None,
        button: MouseButton = MouseButton.LEFT,
        clicks: int = 1,
    ) -> bool:
        """Click mouse button.

        Args:
            x: X coordinate (None for current position)
            y: Y coordinate (None for current position)
            button: Mouse button to click
            clicks: Number of clicks

        Returns:
            True if successful
        """
        is_mock = MockModeManager.is_mock_mode()

        if is_mock:
            result = cls._mock_input.mouse_click(x, y, button, clicks)
            logger.debug(f"[MOCK] Mouse clicked {button.value} at ({x}, {y}) x{clicks}")
        else:
            controller = cls._get_controller()
            result = controller.mouse_click(x, y, button, clicks)
            logger.debug(f"[LIVE] Mouse clicked {button.value} at ({x}, {y}) x{clicks}")

        # Emit event after successful click
        if result:
            cls._emit_mouse_clicked(x, y, button, clicks, is_mock)

        return result

    @classmethod
    def click_at(cls, x: int, y: int, button: MouseButton = MouseButton.LEFT) -> bool:
        """Click at specific coordinates.

        Args:
            x: X coordinate
            y: Y coordinate
            button: Mouse button to click

        Returns:
            True if successful
        """
        is_mock = MockModeManager.is_mock_mode()

        if is_mock:
            result = cls._mock_input.click_at(x, y, button)
        else:
            controller = cls._get_controller()
            result = controller.click_at(x, y, button)

        # Emit event after successful click (parity with click())
        if result:
            cls._emit_mouse_clicked(x, y, button, clicks=1, is_mock=is_mock)

        return result

    @classmethod
    def double_click_at(
        cls, x: int, y: int, button: MouseButton = MouseButton.LEFT
    ) -> bool:
        """Double click at specific coordinates.

        Args:
            x: X coordinate
            y: Y coordinate
            button: Mouse button to click

        Returns:
            True if successful
        """
        if MockModeManager.is_mock_mode():
            return cls._mock_input.double_click_at(x, y, button)
        else:
            controller = cls._get_controller()
            return controller.double_click_at(x, y, button)

    @classmethod
    def down(
        cls,
        x: int | None = None,
        y: int | None = None,
        button: MouseButton = MouseButton.LEFT,
    ) -> bool:
        """Press and hold mouse button.

        Args:
            x: X coordinate (None for current position)
            y: Y coordinate (None for current position)
            button: Mouse button to press

        Returns:
            True if successful
        """
        is_mock = MockModeManager.is_mock_mode()
        logger.debug(
            f"Mouse.down() called: x={x}, y={y}, button={button}, is_mock={is_mock}"
        )

        if is_mock:
            return cls._mock_input.mouse_down(x, y, button)
        else:
            controller = cls._get_controller()
            # Debug: log controller info
            logger.debug(
                f"Mouse.down() calling controller.mouse_down(), controller type: {type(controller).__name__}"
            )
            result = controller.mouse_down(x, y, button)
            logger.debug(f"Mouse.down() controller.mouse_down() returned: {result}")
            return result

    @classmethod
    def up(
        cls,
        x: int | None = None,
        y: int | None = None,
        button: MouseButton = MouseButton.LEFT,
    ) -> bool:
        """Release mouse button.

        Args:
            x: X coordinate (None for current position)
            y: Y coordinate (None for current position)
            button: Mouse button to release

        Returns:
            True if successful
        """
        is_mock = MockModeManager.is_mock_mode()
        logger.debug(
            f"Mouse.up() called: x={x}, y={y}, button={button}, is_mock={is_mock}"
        )

        if is_mock:
            return cls._mock_input.mouse_up(x, y, button)
        else:
            controller = cls._get_controller()
            # Debug: log controller info
            logger.debug(
                f"Mouse.up() calling controller.mouse_up(), controller type: {type(controller).__name__}"
            )
            result = controller.mouse_up(x, y, button)
            logger.debug(f"Mouse.up() controller.mouse_up() returned: {result}")
            return result

    @classmethod
    def drag(
        cls,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        button: MouseButton = MouseButton.LEFT,
        duration: float = 0.5,
    ) -> bool:
        """Drag mouse from start to end position.

        Args:
            start_x: Starting X coordinate
            start_y: Starting Y coordinate
            end_x: Ending X coordinate
            end_y: Ending Y coordinate
            button: Mouse button to hold during drag
            duration: Drag duration in seconds

        Returns:
            True if successful
        """
        is_mock = MockModeManager.is_mock_mode()

        if is_mock:
            result = cls._mock_input.mouse_drag(
                start_x, start_y, end_x, end_y, button, duration
            )
            logger.debug(
                f"[MOCK] Mouse dragged from ({start_x}, {start_y}) to ({end_x}, {end_y})"
            )
        else:
            controller = cls._get_controller()
            result = controller.mouse_drag(
                start_x, start_y, end_x, end_y, button, duration
            )
            logger.debug(
                f"[LIVE] Mouse dragged from ({start_x}, {start_y}) to ({end_x}, {end_y})"
            )

        # Emit event after successful drag
        if result:
            emit_event(
                EventType.MOUSE_DRAGGED,
                data={
                    "from_x": start_x,
                    "from_y": start_y,
                    "to_x": end_x,
                    "to_y": end_y,
                    "button": button.value,
                    "duration": duration,
                    "mode": "mock" if is_mock else "live",
                },
            )

        return result

    @classmethod
    def scroll(
        cls,
        clicks: int,
        x: int | None = None,
        y: int | None = None,
        horizontal_clicks: int = 0,
    ) -> bool:
        """Scroll mouse wheel.

        Args:
            clicks: Number of vertical scroll clicks (positive=up, negative=down)
            x: X coordinate (None for current position)
            y: Y coordinate (None for current position)
            horizontal_clicks: Number of horizontal scroll clicks
                (positive=right, negative=left)

        Returns:
            True if successful
        """
        if MockModeManager.is_mock_mode():
            result = cls._mock_input.mouse_scroll(
                clicks, x, y, horizontal_clicks=horizontal_clicks
            )
            logger.debug(
                f"[MOCK] Mouse scrolled {clicks} vertical, "
                f"{horizontal_clicks} horizontal clicks"
            )
            return result
        else:
            controller = cls._get_controller()
            result = controller.mouse_scroll(
                clicks, x, y, horizontal_clicks=horizontal_clicks
            )
            logger.debug(
                f"[LIVE] Mouse scrolled {clicks} vertical, "
                f"{horizontal_clicks} horizontal clicks"
            )
            return result

    @classmethod
    def position(cls) -> MousePosition:
        """Get current mouse position.

        Returns:
            Current mouse position
        """
        if MockModeManager.is_mock_mode():
            return cls._mock_input.get_mouse_position()
        else:
            controller = cls._get_controller()
            return controller.get_mouse_position()

    @classmethod
    def reset_mock(cls) -> None:
        """Reset mock mouse state (for test cleanup).

        Only affects mock mode.
        """
        cls._mock_input.reset()
        logger.debug("Mock mouse reset")
