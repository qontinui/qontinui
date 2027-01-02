"""Specific Options classes - ported from Qontinui framework.

Each action type has its own Options class that inherits directly from ActionConfig.
These control the specific behavior and timing of each action type.
Note: ActionOptions was deprecated and removed from Brobot.
"""

from enum import Enum

from .action_config import ActionConfig


class KeyModifier(Enum):
    """Keyboard modifiers."""

    CTRL = "ctrl"
    ALT = "alt"
    SHIFT = "shift"
    META = "meta"  # Windows/Command key


class TypeOptions(ActionConfig):
    """Options for typing/text input actions.

    Port of TypeOptions from Qontinui framework.
    Inherits directly from ActionConfig.
    """

    def __init__(self) -> None:
        """Initialize with type-specific defaults."""
        super().__init__()
        self._action_name = "type"
        self._typing_delay: float = 0.05  # Delay between keystrokes
        self._clear_before: bool = False  # Clear field before typing
        self._press_enter: bool = False  # Press enter after typing
        self._modifiers: list[KeyModifier] = []

    def typing_delay(self, seconds: float) -> "TypeOptions":
        """Set delay between keystrokes (fluent)."""
        self._typing_delay = seconds
        return self

    def clear_before(self, clear: bool = True) -> "TypeOptions":
        """Clear field before typing (fluent)."""
        self._clear_before = clear
        return self

    def press_enter(self, press: bool = True) -> "TypeOptions":
        """Press enter after typing (fluent)."""
        self._press_enter = press
        return self

    def with_modifiers(self, *modifiers: KeyModifier) -> "TypeOptions":
        """Add keyboard modifiers (fluent)."""
        self._modifiers = list(modifiers)
        return self


class KeyDownOptions(ActionConfig):
    """Options for key down actions.

    Port of KeyDownOptions from Qontinui framework.
    Inherits directly from ActionConfig.
    """

    def __init__(self) -> None:
        """Initialize with key down defaults."""
        super().__init__()
        self._action_name = "key_down"
        self._hold_duration: float = 0.0  # 0 = hold until key_up
        self._modifiers: list[KeyModifier] = []

    def hold_duration(self, seconds: float) -> "KeyDownOptions":
        """Set how long to hold key (fluent)."""
        self._hold_duration = seconds
        return self

    def with_modifiers(self, *modifiers: KeyModifier) -> "KeyDownOptions":
        """Add keyboard modifiers (fluent)."""
        self._modifiers = list(modifiers)
        return self


class KeyUpOptions(ActionConfig):
    """Options for key up actions.

    Port of KeyUpOptions from Qontinui framework.
    Inherits directly from ActionConfig.
    """

    def __init__(self) -> None:
        """Initialize with key up defaults."""
        super().__init__()
        self._action_name = "key_up"
        self._release_modifiers: bool = True

    def release_modifiers(self, release: bool = True) -> "KeyUpOptions":
        """Release modifiers with key (fluent)."""
        self._release_modifiers = release
        return self
