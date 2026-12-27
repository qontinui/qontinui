"""Keyboard action adapters following Single Responsibility Principle.

Separates keyboard-specific functionality from other adapter concerns.
"""

from abc import ABC, abstractmethod

from .adapter_result import AdapterResult


class KeyboardAdapter(ABC):
    """Abstract base for keyboard-specific actions."""

    @abstractmethod
    def key_down(self, key: str) -> AdapterResult:
        """Press and hold key."""
        pass

    @abstractmethod
    def key_up(self, key: str) -> AdapterResult:
        """Release key."""
        pass

    @abstractmethod
    def key_press(self, key: str) -> AdapterResult:
        """Press key (down + up)."""
        pass

    @abstractmethod
    def type_character(self, char: str) -> AdapterResult:
        """Type single character."""
        pass


class HALKeyboardAdapter(KeyboardAdapter):
    """HAL implementation of keyboard actions."""

    def __init__(self, input_controller) -> None:
        """Initialize HAL keyboard adapter.

        Args:
            input_controller: HAL input controller
        """
        self.input_controller = input_controller

    def key_down(self, key: str) -> AdapterResult:
        """Press and hold key."""
        try:
            success = self.input_controller.key_down(key)
            if success:
                return AdapterResult(success=True, data=key)
            return AdapterResult(success=False, error="Key down failed")
        except Exception as e:
            return AdapterResult(success=False, error=str(e))

    def key_up(self, key: str) -> AdapterResult:
        """Release key."""
        try:
            success = self.input_controller.key_up(key)
            if success:
                return AdapterResult(success=True, data=key)
            return AdapterResult(success=False, error="Key up failed")
        except Exception as e:
            return AdapterResult(success=False, error=str(e))

    def key_press(self, key: str) -> AdapterResult:
        """Press key (down + up)."""
        try:
            success = self.input_controller.key_press(key)
            if success:
                return AdapterResult(success=True, data=key)
            return AdapterResult(success=False, error="Key press failed")
        except Exception as e:
            return AdapterResult(success=False, error=str(e))

    def type_character(self, char: str) -> AdapterResult:
        """Type single character."""
        try:
            if len(char) != 1:
                return AdapterResult(success=False, error="Must be single character")
            success = self.input_controller.type_text(char)
            if success:
                return AdapterResult(success=True, data=char)
            return AdapterResult(success=False, error="Type character failed")
        except Exception as e:
            return AdapterResult(success=False, error=str(e))
