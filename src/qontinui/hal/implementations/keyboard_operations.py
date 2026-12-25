"""Keyboard input operations."""

from typing import Any, cast

from pynput import keyboard
from pynput.keyboard import Key as PynputKey

from ...exceptions import InputControlError
from ...logging import get_logger
from ...wrappers.time_wrapper import TimeWrapper
from ..interfaces.keyboard_controller import IKeyboardController, Key

logger = get_logger(__name__)

#: Key names pyautogui's ``KEYBOARD_KEYS`` accepts (and UI-TARS emits) mapped
#: to pynput ``Key`` attribute names, for names the ``Key``-enum map below does
#: not already cover. Resolved with ``getattr`` because some pynput keys exist
#: only on some platforms (``insert``, ``menu``, ``num_lock``, ... are absent on
#: macOS); an alias whose key the platform lacks falls through to the raw name.
#:
#: Deliberately absent:
#:
#: * ``print``: on Windows pyautogui sends ``VK_PRINT`` (the legacy Print key),
#:   not ``VK_SNAPSHOT`` (Print Screen), so aliasing it to ``print_screen``
#:   would press a different key.
#: * The numeric keypad (``num0``-``num9``, ``add``, ``subtract``,
#:   ``multiply``, ``divide``, ``decimal``, ``separator``): pynput's ``Key``
#:   has no keypad keys, and the top-row digits / ``+-*/.`` characters are
#:   different keys to many applications. These names fall through, and
#:   pynput rejects a multi-character name with ``ValueError``, so a hotkey
#:   using one fails loudly (``InputControlError``) instead of pressing a
#:   look-alike key.
PYAUTOGUI_KEY_ALIASES: dict[str, str] = {
    "esc": "esc",
    "return": "enter",
    "pgdn": "page_down",
    "pgup": "page_up",
    "del": "delete",
    "command": "cmd",
    "winleft": "cmd_l",
    "winright": "cmd_r",
    "option": "alt",
    "optionleft": "alt_l",
    "optionright": "alt_r",
    "control": "ctrl",
    "insert": "insert",
    "capslock": "caps_lock",
    "numlock": "num_lock",
    "scrolllock": "scroll_lock",
    "printscreen": "print_screen",
    "prtsc": "print_screen",
    "prtscr": "print_screen",
    "prntscrn": "print_screen",
    "pause": "pause",
    "apps": "menu",
    "volumemute": "media_volume_mute",
    "volumedown": "media_volume_down",
    "volumeup": "media_volume_up",
    "playpause": "media_play_pause",
    "nexttrack": "media_next",
    "prevtrack": "media_previous",
    **{f"f{n}": f"f{n}" for n in range(13, 21)},
}


class KeyboardOperations(IKeyboardController):
    """Handles all keyboard input operations.

    This class encapsulates keyboard-specific functionality, separating
    it from mouse operations and following the Single Responsibility Principle.
    """

    def __init__(self, keyboard_controller: keyboard.Controller) -> None:
        """Initialize keyboard operations.

        Args:
            keyboard_controller: Pynput keyboard controller instance
        """
        self._keyboard = keyboard_controller
        self._key_map = self._build_key_map()

    def _build_key_map(self) -> dict[Key, Any]:
        """Build mapping from Key enum to Pynput keys.

        Returns:
            Mapping dictionary
        """
        return {
            # Modifier keys
            Key.ALT: PynputKey.alt,
            Key.ALT_L: PynputKey.alt_l,
            Key.ALT_R: PynputKey.alt_r,
            Key.SHIFT: PynputKey.shift,
            Key.SHIFT_L: PynputKey.shift_l,
            Key.SHIFT_R: PynputKey.shift_r,
            Key.CTRL: PynputKey.ctrl,
            Key.CTRL_L: PynputKey.ctrl_l,
            Key.CTRL_R: PynputKey.ctrl_r,
            Key.CMD: PynputKey.cmd,
            Key.WIN: PynputKey.cmd,  # Windows key maps to cmd
            # Navigation keys
            Key.UP: PynputKey.up,
            Key.DOWN: PynputKey.down,
            Key.LEFT: PynputKey.left,
            Key.RIGHT: PynputKey.right,
            Key.HOME: PynputKey.home,
            Key.END: PynputKey.end,
            Key.PAGE_UP: PynputKey.page_up,
            Key.PAGE_DOWN: PynputKey.page_down,
            # Action keys
            Key.ENTER: PynputKey.enter,
            Key.TAB: PynputKey.tab,
            Key.SPACE: PynputKey.space,
            Key.BACKSPACE: PynputKey.backspace,
            Key.DELETE: PynputKey.delete,
            Key.ESCAPE: PynputKey.esc,
            # Function keys
            Key.F1: PynputKey.f1,
            Key.F2: PynputKey.f2,
            Key.F3: PynputKey.f3,
            Key.F4: PynputKey.f4,
            Key.F5: PynputKey.f5,
            Key.F6: PynputKey.f6,
            Key.F7: PynputKey.f7,
            Key.F8: PynputKey.f8,
            Key.F9: PynputKey.f9,
            Key.F10: PynputKey.f10,
            Key.F11: PynputKey.f11,
            Key.F12: PynputKey.f12,
        }

    def _get_pynput_key(self, key: str | Key) -> PynputKey | str:
        """Convert key to Pynput key.

        Args:
            key: Key to convert

        Returns:
            Pynput key or string
        """
        if isinstance(key, Key):
            return cast(PynputKey | str, self._key_map.get(key, str(key.value)))
        elif isinstance(key, str):
            # Check if it's a special key name
            key_lower = key.lower()
            for enum_key, pynput_key in self._key_map.items():
                if enum_key.value == key_lower:  # type: ignore[attr-defined]
                    return cast(PynputKey | str, pynput_key)
            # pyautogui-style key names (esc, return, pgdn, command, ...)
            alias = PYAUTOGUI_KEY_ALIASES.get(key_lower)
            if alias is not None:
                aliased = getattr(PynputKey, alias, None)
                if aliased is not None:
                    return cast(PynputKey, aliased)
            # Return as regular character
            return key
        return key

    def key_press(
        self, key: str | Key, presses: int = 1, interval: float = 0.0
    ) -> bool:
        """Press key (down and up).

        Args:
            key: Key to press (string or Key enum)
            presses: Number of key presses
            interval: Interval between presses in seconds

        Returns:
            True if successful

        Raises:
            InputControlError: If key press fails
        """
        try:
            pynput_key = self._get_pynput_key(key)

            for i in range(presses):
                self._tap(pynput_key)
                if i < presses - 1 and interval > 0:
                    TimeWrapper().wait(seconds=interval)

            logger.debug(f"Key '{key}' pressed {presses} time(s)")
            return True

        except (OSError, RuntimeError, ValueError, TypeError) as e:
            logger.error(f"Key press failed: {e}")
            raise InputControlError("key_press", str(e)) from e

    def key_down(self, key: str | Key) -> bool:
        """Press and hold key.

        Args:
            key: Key to press down

        Returns:
            True if successful

        Raises:
            InputControlError: If key down fails
        """
        try:
            pynput_key = self._get_pynput_key(key)
            self._keyboard.press(pynput_key)

            logger.debug(f"Key '{key}' pressed down")
            return True

        except (OSError, RuntimeError, ValueError, TypeError) as e:
            logger.error(f"Key down failed: {e}")
            raise InputControlError("key_down", str(e)) from e

    def key_up(self, key: str | Key) -> bool:
        """Release key.

        Args:
            key: Key to release

        Returns:
            True if successful

        Raises:
            InputControlError: If key up fails
        """
        try:
            pynput_key = self._get_pynput_key(key)
            self._keyboard.release(pynput_key)

            logger.debug(f"Key '{key}' released")
            return True

        except (OSError, RuntimeError, ValueError, TypeError) as e:
            logger.error(f"Key up failed: {e}")
            raise InputControlError("key_up", str(e)) from e

    def type_text(self, text: str, interval: float = 0.0) -> bool:
        """Type text string.

        Handles special characters like newlines by using key_press() for them.
        Pynput's type() method may not properly simulate Enter key for \n,
        so we handle special characters explicitly.

        Args:
            text: Text to type
            interval: Interval between characters in seconds

        Returns:
            True if successful

        Raises:
            InputControlError: If type text fails
        """
        try:
            # Map of special characters to their key names
            special_chars = {
                "\n": Key.ENTER,
                "\r": Key.ENTER,
                "\t": Key.TAB,
            }

            # Process text character by character to handle special chars
            buffer = ""
            for char in text:
                if char in special_chars:
                    # First, type any buffered regular text
                    if buffer:
                        if interval > 0:
                            for c in buffer:
                                self._keyboard.type(c)
                                TimeWrapper().wait(seconds=interval)
                        else:
                            self._keyboard.type(buffer)
                        buffer = ""
                    # Then press the special key
                    pynput_key = self._get_pynput_key(special_chars[char])
                    self._tap(pynput_key)
                    if interval > 0:
                        TimeWrapper().wait(seconds=interval)
                else:
                    buffer += char

            # Type any remaining buffered text
            if buffer:
                if interval > 0:
                    for c in buffer:
                        self._keyboard.type(c)
                        TimeWrapper().wait(seconds=interval)
                else:
                    self._keyboard.type(buffer)

            logger.debug(f"Typed text: '{text[:20]}...' ({len(text)} chars)")
            return True

        except (OSError, RuntimeError, ValueError, TypeError) as e:
            logger.error(f"Type text failed: {e}")
            raise InputControlError("type_text", str(e)) from e

    def hotkey(self, *keys: str | Key) -> bool:
        """Press key combination.

        Args:
            *keys: Keys to press together (e.g., 'ctrl', 'a')

        Returns:
            True if successful

        Raises:
            InputControlError: If hotkey fails
        """
        pressed: list[PynputKey | str] = []
        try:
            try:
                pynput_keys = [self._get_pynput_key(k) for k in keys]
                for key in pynput_keys:
                    # Noted before the press: one that raises may have
                    # reached the system first.
                    pressed.append(key)
                    self._keyboard.press(key)
                TimeWrapper().wait(seconds=0.05)
            finally:
                # Whatever happened above, release every key that may have
                # gone down, in reverse order, so none is left held.
                release_error = self._release_in_reverse(pressed)
            if release_error is not None:
                raise release_error

            logger.debug(f"Hotkey pressed: {'+'.join(str(k) for k in keys)}")
            return True

        except Exception as e:
            # Any failure, including pynput exceptions outside the builtin
            # hierarchy (e.g. InvalidKeyException), is reported uniformly.
            logger.error(f"Hotkey failed: {e}")
            raise InputControlError("hotkey", str(e)) from e

    def _tap(self, key: PynputKey | str) -> None:
        """Press and release ``key``, releasing it (again) if either raises."""
        try:
            self._keyboard.press(key)
            self._keyboard.release(key)
        except BaseException:
            # The press may have reached the system before it raised, and a
            # release that raised may not have. An error from this release
            # must not hide the first one.
            self._release_in_reverse([key])
            raise

    def _release_in_reverse(self, pressed: list[PynputKey | str]) -> Exception | None:
        """Release ``pressed`` in reverse order, attempting every key.

        An interrupt during one release is raised once every key was attempted.

        Returns:
            The first release error, or None if every release succeeded
        """
        first_error: Exception | None = None
        interrupt: BaseException | None = None
        for key in reversed(pressed):
            try:
                self._keyboard.release(key)
            except Exception as e:
                logger.warning(f"Releasing {key} failed: {e}")
                if first_error is None:
                    first_error = e
            except BaseException as e:
                interrupt = e
        if interrupt is not None:
            raise interrupt
        return first_error

    def is_key_pressed(self, key: str | Key) -> bool:
        """Check if key is currently pressed.

        Note: Pynput doesn't provide direct key state checking,
        so this is a best-effort implementation.

        Args:
            key: Key to check

        Returns:
            True if key is pressed (not fully reliable)
        """
        try:
            # This is a limitation of pynput - it doesn't provide
            # a way to check current key state without listening
            logger.debug("Key state checking not fully supported by pynput")
            return False

        except (OSError, RuntimeError, ValueError, TypeError) as e:
            logger.error(f"Key state check failed: {e}")
            return False
