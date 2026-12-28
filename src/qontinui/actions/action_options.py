"""Specific Options classes - ported from Qontinui framework.

Each action type has its own Options class that inherits directly from ActionConfig.
These control the specific behavior and timing of each action type.
Note: ActionOptions was deprecated and removed from Brobot.
"""

from enum import Enum

from .action_config import ActionConfig


class ClickType(Enum):
    """Types of mouse clicks."""

    LEFT = "left"
    RIGHT = "right"
    MIDDLE = "middle"
    DOUBLE = "double"
    TRIPLE = "triple"


class ScrollDirection(Enum):
    """Scroll directions."""

    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"


class KeyModifier(Enum):
    """Keyboard modifiers."""

    CTRL = "ctrl"
    ALT = "alt"
    SHIFT = "shift"
    META = "meta"  # Windows/Command key


class ClickOptions(ActionConfig):
    """Options for click actions.

    Port of ClickOptions from Qontinui framework.
    Inherits directly from ActionConfig.
    """

    def __init__(self) -> None:
        """Initialize with click-specific defaults."""
        super().__init__()
        self._action_name = "click"
        self._click_type: ClickType = ClickType.LEFT
        self._click_count: int = 1
        self._pause_between_clicks: float = 0.05
        self._hold_duration: float = 0.0  # For click-and-hold

    def click_type(self, click_type: ClickType) -> "ClickOptions":
        """Set click type (fluent)."""
        self._click_type = click_type
        return self

    def click_count(self, count: int) -> "ClickOptions":
        """Set number of clicks (fluent)."""
        self._click_count = count
        return self

    def double_click(self) -> "ClickOptions":
        """Configure for double click (fluent)."""
        self._click_type = ClickType.DOUBLE
        self._click_count = 2
        return self

    def right_click(self) -> "ClickOptions":
        """Configure for right click (fluent)."""
        self._click_type = ClickType.RIGHT
        return self

    def pause_between_clicks(self, seconds: float) -> "ClickOptions":
        """Set pause between multiple clicks (fluent)."""
        self._pause_between_clicks = seconds
        return self

    def hold_duration(self, seconds: float) -> "ClickOptions":
        """Set hold duration for click-and-hold (fluent)."""
        self._hold_duration = seconds
        return self


class DragOptions(ActionConfig):
    """Options for drag actions.

    Port of DragOptions from Qontinui framework.
    Inherits directly from ActionConfig.
    """

    def __init__(self) -> None:
        """Initialize with drag-specific defaults."""
        super().__init__()
        self._action_name = "drag"
        self._drag_duration: float = 1.0
        self._button: str = "left"
        self._pause_before_drag: float = 0.1
        self._pause_after_drag: float = 0.1
        self._smooth_movement: bool = True

    def drag_duration(self, seconds: float) -> "DragOptions":
        """Set drag duration (fluent)."""
        self._drag_duration = seconds
        return self

    def button(self, button: str) -> "DragOptions":
        """Set mouse button for drag (fluent)."""
        self._button = button
        return self

    def pause_before_drag(self, seconds: float) -> "DragOptions":
        """Set pause before starting drag (fluent)."""
        self._pause_before_drag = seconds
        return self

    def pause_after_drag(self, seconds: float) -> "DragOptions":
        """Set pause after completing drag (fluent)."""
        self._pause_after_drag = seconds
        return self

    def smooth_movement(self, smooth: bool = True) -> "DragOptions":
        """Enable/disable smooth movement (fluent)."""
        self._smooth_movement = smooth
        return self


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


class ScrollOptions(ActionConfig):
    """Options for scroll actions.

    Port of ScrollOptions from Qontinui framework.
    Inherits directly from ActionConfig.
    """

    def __init__(self) -> None:
        """Initialize with scroll defaults."""
        super().__init__()
        self._action_name = "scroll"
        self._scroll_direction: ScrollDirection = ScrollDirection.DOWN
        self._scroll_amount: int = 3  # Number of scroll units
        self._smooth_scroll: bool = True
        self._scroll_duration: float = 0.5

    def scroll_direction(self, direction: ScrollDirection) -> "ScrollOptions":
        """Set scroll direction (fluent)."""
        self._scroll_direction = direction
        return self

    def scroll_amount(self, amount: int) -> "ScrollOptions":
        """Set scroll amount (fluent)."""
        self._scroll_amount = amount
        return self

    def smooth_scroll(self, smooth: bool = True) -> "ScrollOptions":
        """Enable/disable smooth scrolling (fluent)."""
        self._smooth_scroll = smooth
        return self

    def scroll_duration(self, seconds: float) -> "ScrollOptions":
        """Set scroll animation duration (fluent)."""
        self._scroll_duration = seconds
        return self


class GetTextOptions(ActionConfig):
    """Options for text extraction/OCR actions.

    Port of GetTextOptions from Qontinui framework.
    Inherits directly from ActionConfig.
    """

    def __init__(self) -> None:
        """Initialize with text extraction defaults."""
        super().__init__()
        self._action_name = "get_text"
        self._language: str = "eng"  # OCR language
        self._preprocess: bool = True  # Preprocess image for OCR
        self._whitelist: str | None = None  # Character whitelist
        self._blacklist: str | None = None  # Character blacklist
        self._min_confidence: float = 0.6

    def language(self, lang: str) -> "GetTextOptions":
        """Set OCR language (fluent)."""
        self._language = lang
        return self

    def preprocess(self, preprocess: bool = True) -> "GetTextOptions":
        """Enable/disable image preprocessing (fluent)."""
        self._preprocess = preprocess
        return self

    def whitelist(self, chars: str) -> "GetTextOptions":
        """Set character whitelist (fluent)."""
        self._whitelist = chars
        return self

    def blacklist(self, chars: str) -> "GetTextOptions":
        """Set character blacklist (fluent)."""
        self._blacklist = chars
        return self

    def min_confidence(self, confidence: float) -> "GetTextOptions":
        """Set minimum OCR confidence (fluent)."""
        self._min_confidence = confidence
        return self
