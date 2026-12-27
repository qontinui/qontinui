"""Fluent API for action chaining following Brobot principles."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from .pure import ActionResult, PureActions


@dataclass
class ActionChain:
    """Represents a chain of actions to be executed."""

    actions: list[tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any]]] = field(
        default_factory=list
    )
    results: list[ActionResult] = field(default_factory=list)
    stop_on_failure: bool = True

    def add(self, action: Callable[..., Any], *args, **kwargs) -> "ActionChain":
        """Add an action to the chain.

        Args:
            action: Action method to execute
            *args: Positional arguments for the action
            **kwargs: Keyword arguments for the action

        Returns:
            Self for chaining
        """
        self.actions.append((action, args, kwargs))
        return self

    def execute(self) -> list[ActionResult]:
        """Execute all actions in the chain.

        Returns:
            List of ActionResult objects
        """

        self.results = []

        for action, args, kwargs in self.actions:
            result = action(*args, **kwargs)
            self.results.append(result)

            if not result.success and self.stop_on_failure:
                break

        return self.results

    def clear(self) -> "ActionChain":
        """Clear the action chain.

        Returns:
            Self for chaining
        """
        self.actions = []
        self.results = []
        return self

    @property
    def success(self) -> bool:
        """Check if every action of the chain ran and succeeded.

        Returns:
            False if one failed or did not run, or there is nothing in the chain
        """

        return (
            bool(self.actions)
            and len(self.results) == len(self.actions)
            and all(result.success for result in self.results)
        )

    @property
    def last_result(self) -> ActionResult | None:
        """Get the last action result.

        Returns:
            Last ActionResult or None
        """
        return self.results[-1] if self.results else None


class FluentActions:
    """Fluent API for chaining pure actions.

    Following Brobot principles:
    - Composite actions are built from pure actions
    - Fluent interface for readability
    - Clear separation between atomic and composite actions
    """

    def __init__(self) -> None:
        """Initialize fluent actions."""
        self.pure = PureActions()
        self.chain = ActionChain()
        self._current_position: tuple[int, int] | None = None

    # Fluent API Methods

    def at(self, x: int, y: int) -> "FluentActions":
        """Set position for next action.

        Args:
            x: X coordinate
            y: Y coordinate

        Returns:
            Self for chaining
        """
        self._current_position = (x, y)
        return self

    def move_to(self, x: int, y: int, duration: float = 0.0) -> "FluentActions":
        """Add mouse move to chain.

        Args:
            x: Target X coordinate
            y: Target Y coordinate
            duration: Duration of movement

        Returns:
            Self for chaining
        """
        self.chain.add(self.pure.mouse_move, x, y, duration)
        self._current_position = (x, y)
        return self

    def click(self, button: str = "left") -> "FluentActions":
        """Add click at current position to chain.

        Args:
            button: Mouse button to click

        Returns:
            Self for chaining

        Raises:
            ValueError: If at() or move_to() gave no position
        """
        x, y = self._click_position()
        self.chain.add(self.pure.mouse_click, x, y, button)
        return self

    def double_click(self, button: str = "left") -> "FluentActions":
        """Add double click to chain.

        Args:
            button: Mouse button to click

        Returns:
            Self for chaining

        Raises:
            ValueError: If at() or move_to() gave no position
        """
        x, y = self._click_position()
        self.chain.add(self.pure.mouse_click, x, y, button)
        self.chain.add(self.pure.wait, 0.05)  # Small delay between clicks
        self.chain.add(self.pure.mouse_click, x, y, button)
        return self

    def right_click(self) -> "FluentActions":
        """Add right click to chain.

        Returns:
            Self for chaining

        Raises:
            ValueError: If at() or move_to() gave no position
        """
        return self.click("right")

    def _click_position(self) -> tuple[int, int]:
        if self._current_position is None:
            raise ValueError("No position to click: call at() or move_to() first")
        return self._current_position

    def mouse_down(self, button: str = "left") -> "FluentActions":
        """Add mouse down to chain.

        Args:
            button: Mouse button

        Returns:
            Self for chaining
        """
        if self._current_position:
            x, y = self._current_position
            self.chain.add(self.pure.mouse_down, x, y, button)
        else:
            self.chain.add(self.pure.mouse_down, None, None, button)
        return self

    def mouse_up(self, button: str = "left") -> "FluentActions":
        """Add mouse up to chain.

        Args:
            button: Mouse button

        Returns:
            Self for chaining
        """
        if self._current_position:
            x, y = self._current_position
            self.chain.add(self.pure.mouse_up, x, y, button)
        else:
            self.chain.add(self.pure.mouse_up, None, None, button)
        return self

    def drag_to(
        self, x: int, y: int, duration: float = 1.0, button: str = "left"
    ) -> "FluentActions":
        """Add drag operation to chain (mouseDown + move + mouseUp).

        This is a composite action built from pure actions.

        Args:
            x: Target X coordinate
            y: Target Y coordinate
            duration: Duration of drag
            button: Mouse button

        Returns:
            Self for chaining
        """
        start_x, start_y = self._current_position or (None, None)
        self.chain.add(
            self._while_held,
            [lambda: self.pure.mouse_down(start_x, start_y, button)],
            lambda: self.pure.mouse_move(x, y, duration),
            [lambda: self.pure.mouse_up(button=button)],
        )
        self._current_position = (x, y)
        return self

    def scroll(self, clicks: int) -> "FluentActions":
        """Add scroll to chain.

        Args:
            clicks: Number of scroll clicks

        Returns:
            Self for chaining
        """
        if self._current_position:
            x, y = self._current_position
            self.chain.add(self.pure.mouse_scroll, clicks, x, y)
        else:
            self.chain.add(self.pure.mouse_scroll, clicks)
        return self

    def type_text(self, text: str, interval: float = 0.0) -> "FluentActions":
        """Add text typing to chain.

        Args:
            text: Text to type
            interval: Delay between characters

        Returns:
            Self for chaining
        """
        for char in text:
            self.chain.add(self.pure.type_character, char)
            if interval > 0:
                self.chain.add(self.pure.wait, interval)
        return self

    def key(self, key: str) -> "FluentActions":
        """Add key press to chain.

        Args:
            key: Key to press

        Returns:
            Self for chaining
        """
        self.chain.add(self.pure.key_press, key)
        return self

    def hotkey(self, *keys: str) -> "FluentActions":
        """Add hotkey combination to chain.

        Args:
            *keys: Keys to press together

        Returns:
            Self for chaining
        """
        self.chain.add(
            self._while_held,
            [partial(self.pure.key_down, key) for key in keys],
            lambda: ActionResult(success=True, data=keys),
            [partial(self.pure.key_up, key) for key in keys],
        )
        return self

    @staticmethod
    def _while_held(
        presses: list[Callable[[], ActionResult]],
        act: Callable[[], ActionResult],
        releases: list[Callable[[], ActionResult]],
    ) -> ActionResult:
        """Press everything, act, and release in reverse order what was pressed.

        Args:
            presses: Presses a key or button each
            act: What to do once all of them are down
            releases: The release for each press

        Returns:
            The first failure, or the result of the action
        """
        held: list[Callable[[], ActionResult]] = []
        result = ActionResult(success=True)
        released: list[ActionResult] = []
        try:
            for press, release in zip(presses, releases, strict=True):
                result = press()
                if not result.success:
                    break
                held.append(release)
            else:
                result = act()
        finally:
            released = [release() for release in reversed(held)]
        return next((r for r in (result, *released) if not r.success), result)

    def wait(self, seconds: float) -> "FluentActions":
        """Add wait to chain.

        Args:
            seconds: Seconds to wait

        Returns:
            Self for chaining
        """
        self.chain.add(self.pure.wait, seconds)
        return self

    def pause(self, milliseconds: int) -> "FluentActions":
        """Add pause to chain.

        Args:
            milliseconds: Milliseconds to pause

        Returns:
            Self for chaining
        """
        self.chain.add(self.pure.wait, milliseconds / 1000)
        return self

    def screenshot(
        self, region: tuple[int, int, int, int] | None = None
    ) -> "FluentActions":
        """Add screenshot to chain.

        Args:
            region: Optional (x, y, width, height) to capture

        Returns:
            Self for chaining
        """
        self.chain.add(self.pure.screenshot, region)
        return self

    def execute(self) -> list[ActionResult]:
        """Execute the action chain.

        Returns:
            List of ActionResult objects
        """

        return self.chain.execute()

    def clear(self) -> "FluentActions":
        """Clear the action chain.

        Returns:
            Self for chaining
        """
        self.chain.clear()
        self._current_position = None
        return self

    @property
    def success(self) -> bool:
        """Check if every action of the chain ran and succeeded.

        Returns:
            False if one failed or did not run, or there is nothing in the chain
        """

        return self.chain.success

    @property
    def results(self) -> list[ActionResult]:
        """Get all action results.

        Returns:
            List of ActionResult objects
        """
        return self.chain.results


# Example usage following Brobot patterns:
#
# actions = FluentActions()
#
# # Simple click
# actions.at(100, 200).click().execute()
#
# # Drag operation (composite)
# actions.at(100, 200).drag_to(300, 400).execute()
#
# # Complex chain
# results = (actions
#     .at(100, 200)
#     .click()
#     .wait(0.5)
#     .type_text("Hello")
#     .key("enter")
#     .execute())
#
# if actions.success:
#     print("All actions succeeded")
# else:
#     print("Some actions failed")
