"""Keys and mouse buttons held down while something else is done."""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from ..exceptions import InputControlError
from ..hal.interfaces import MouseButton
from ..model.element.location import Location
from ..wrappers.keyboard import Keyboard
from ..wrappers.mouse import Mouse

logger = logging.getLogger(__name__)


def require(done: bool, operation: str, what: str) -> None:
    """Raise InputControlError if a device returned False instead of raising.

    Args:
        done: What the device returned
        operation: Name of the operation, as the devices name it
        what: What it was asked to act on
    """
    if not done:
        raise InputControlError(operation, f"the device refused {what}")


@contextmanager
def hold_key(key: str) -> Iterator[None]:
    """Hold a key for the length of the block.

    Raises:
        InputControlError: If the key was not pressed or, after a block that
            worked, not released
    """
    require(Keyboard.down(key), "key_down", key)
    with released(lambda: require(Keyboard.up(key), "key_up", key)):
        yield


@contextmanager
def hold_button(button: MouseButton, point: Location) -> Iterator[None]:
    """Press a mouse button at a point, and release it where the block left the mouse.

    Raises:
        InputControlError: If the button was not pressed or, after a block that
            worked, not released
    """
    name = f"{button.value} button"
    require(Mouse.down(point.x, point.y, button), "mouse_down", name)
    with released(lambda: require(Mouse.up(button=button), "mouse_up", name)):
        yield


@contextmanager
def released(release: Callable[[], None]) -> Iterator[None]:
    """Release whatever happens in the block, whose own error comes first."""
    try:
        yield
    except BaseException:
        try:
            release()
        except Exception as e:
            logger.warning(f"Releasing after a failure failed too: {e}")
        raise
    release()
