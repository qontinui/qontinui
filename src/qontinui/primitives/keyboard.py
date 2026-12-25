"""Keyboard primitives - ported from Qontinui framework.

Each primitive keyboard action does exactly one thing and extends Action
to get lifecycle management capabilities.
"""

import sys

from ..actions import Action, ActionConfig, TypeOptions
from ..actions.action_options import KeyDownOptions as KeyDownOptionsLegacy
from ..actions.basic.type.key_up_options import KeyUpOptions, KeyUpOptionsBuilder
from ..actions.pure import ActionResult, PureActions


class KeyPress(Action):
    """Primitive key press action.

    Port of KeyPress from Qontinui framework primitive.
    Presses and releases a single key.
    """

    def __init__(self, config: ActionConfig | None = None) -> None:
        """Initialize with optional ActionConfig.

        Args:
            config: ActionConfig instance or None for defaults
        """
        super().__init__()
        self._config = config or ActionConfig()
        self._pure = PureActions()

    def execute_key(self, key: str) -> ActionResult:
        """Execute key press.

        Args:
            key: Key to press

        Returns:
            ActionResult
        """
        return self.execute(lambda: self._pure.key_press(key), target=key)  # type: ignore[return-value]


class KeyDown(Action):
    """Primitive key down action.

    Port of KeyDown from Qontinui framework primitive.
    Presses and holds a key.
    """

    def __init__(self, config: KeyDownOptionsLegacy | None = None) -> None:
        """Initialize with optional KeyDownOptions.

        Args:
            config: KeyDownOptions instance or None for defaults
        """
        super().__init__()
        self._config = config or KeyDownOptionsLegacy()
        self._pure = PureActions()

    def execute_key(self, key: str) -> ActionResult:
        """Execute key down.

        Args:
            key: Key to press down

        Returns:
            ActionResult
        """
        hold_duration = getattr(self._config, "_hold_duration", 0.0)
        modifiers = getattr(self._config, "_modifiers", [])

        def key_down_action():
            pressed = []
            keep_held = False
            try:
                # Modifiers first, then the main key
                for name in [*(m.value for m in modifiers), key]:
                    # Noted before the press: one that fails may have
                    # reached the system first.
                    pressed.append(name)
                    result = self._pure.key_down(name)
                    if not result.success:
                        return result

                if hold_duration <= 0:
                    keep_held = True
                    return result

                self._pure.wait(hold_duration)
                failures = self._release_all(pressed)
                # Set only now: an interrupted release is retried below
                keep_held = True
                return failures[0] if failures else result
            finally:
                # Only a completed press without a hold duration stays down
                if not keep_held:
                    self._release_all(pressed)

        return self.execute(key_down_action, target=key)  # type: ignore[return-value]

    def _release_all(self, pressed: list[str]) -> list[ActionResult]:
        """Release ``pressed`` in reverse order; return the failed releases."""
        results = [self._pure.key_up(name) for name in reversed(pressed)]
        return [r for r in results if not r.success]


class KeyUp(Action):
    """Primitive key up action.

    Port of KeyUp from Qontinui framework primitive.
    Releases a held key.
    """

    def __init__(self, config: KeyUpOptions | None = None) -> None:
        """Initialize with optional KeyUpOptions.

        Args:
            config: KeyUpOptions instance or None for defaults
        """
        super().__init__()
        self._config = config or KeyUpOptionsBuilder().build()
        self._pure = PureActions()

    def execute_key(self, key: str) -> ActionResult:
        """Execute key up.

        Args:
            key: Key to release

        Returns:
            ActionResult
        """
        release_modifiers = getattr(self._config, "_release_modifiers", True)

        def key_up_action():
            # Release the main key
            result = self._pure.key_up(key)

            # Release modifiers if configured
            if release_modifiers:
                # Common modifiers to check and release
                for mod in ["ctrl", "alt", "shift", "meta", "cmd", "win"]:
                    try:
                        self._pure.key_up(mod)
                    except (OSError, RuntimeError, ValueError):
                        # OK to ignore if modifier wasn't pressed
                        pass

            return result

        return self.execute(key_up_action, target=key)  # type: ignore[return-value]


class TypeText(Action):
    """Primitive text typing action.

    Port of TypeText from Qontinui framework primitive.
    Types a string of text character by character.
    """

    def __init__(
        self,
        config: TypeOptions | None = None,
        pure_actions: "PureActions | None" = None,
    ) -> None:
        """Initialize with optional TypeOptions and PureActions.

        Args:
            config: TypeOptions instance or None for defaults
            pure_actions: PureActions instance or None to create default (for testing)
        """
        super().__init__()
        if config is None:
            from ..actions.basic.type import TypeOptionsBuilder

            config = TypeOptionsBuilder().build()
        self._config = config
        self._pure = pure_actions if pure_actions is not None else PureActions()

    def execute_text(self, text: str) -> ActionResult:
        """Execute text typing.

        Args:
            text: Text to type

        Returns:
            ActionResult
        """
        typing_delay = getattr(self._config, "_typing_delay", 0.05)
        clear_before = getattr(self._config, "_clear_before", False)
        press_enter = getattr(self._config, "_press_enter", False)
        modifiers = getattr(self._config, "_modifiers", [])

        def type_action():
            held: list[str] = []

            def hold(name):
                # Noted before the press: one that fails may have landed
                held.append(name)
                return self._pure.key_down(name)

            def release():
                failed = None
                while held:
                    released = self._pure.key_up(held[-1])
                    # Popped only now: an interrupted release is retried
                    held.pop()
                    if not released.success:
                        failed = failed or released
                return failed

            try:
                # Clear field if configured
                if clear_before:
                    # Select all (Ctrl+A, Cmd+A on macOS) and delete
                    result = hold("cmd" if sys.platform == "darwin" else "ctrl")
                    if result.success:
                        result = self._pure.key_press("a")
                    failed = release()
                    if not result.success or failed:
                        return failed or result
                    result = self._pure.key_press("delete")
                    if not result.success:
                        return result

                # Press modifiers if any
                for modifier in modifiers:
                    result = hold(modifier.value)
                    if not result.success:
                        return result

                # Type each character
                for index, char in enumerate(text):
                    result = self._pure.type_character(char)
                    if not result.success:
                        return result

                    # Delay between characters
                    if typing_delay > 0 and index < len(text) - 1:
                        self._pure.wait(typing_delay)

                failed = release()
                if failed:
                    return failed

                # Press enter if configured
                if press_enter:
                    result = self._pure.key_press("enter")
                    if not result.success:
                        return result

                return ActionResult(
                    success=True, data={"text": text, "length": len(text)}
                )
            finally:
                # A failure or interrupt leaves nothing held
                release()

        return self.execute(type_action, target=text)  # type: ignore[return-value]
