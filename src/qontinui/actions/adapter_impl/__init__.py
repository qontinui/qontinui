"""Adapter implementations following Single Responsibility Principle.

Provides specialized adapters for different action types:
- MouseAdapter: Mouse-specific actions
- KeyboardAdapter: Keyboard-specific actions
- ScreenAdapter: Screen-specific actions
- AdapterResult: Common result type

Also exports the main facade adapters from parent module.
"""

from .adapter_result import AdapterResult
from .keyboard_adapter import HALKeyboardAdapter, KeyboardAdapter
from .mouse_adapter import HALMouseAdapter, MouseAdapter
from .screen_adapter import HALScreenAdapter, ScreenAdapter

__all__ = [
    "AdapterResult",
    "MouseAdapter",
    "HALMouseAdapter",
    "KeyboardAdapter",
    "HALKeyboardAdapter",
    "ScreenAdapter",
    "HALScreenAdapter",
]
