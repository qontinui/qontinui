"""Unified Actions class that handles both mock and live execution.

This is the main entry point for all actions in Qontinui applications.
Mock vs live execution is determined by FrameworkSettings configuration.
"""

from typing import Any

from ..find.match import Match
from ..mock.mock_mode_manager import MockModeManager
from ..model.element import Location, Pattern, Region
from ..wrappers.keyboard import Keyboard
from ..wrappers.time_wrapper import TimeWrapper
from .action import Action
from .action_result import ActionResult, ActionResultBuilder
from .basic.click.click_options import ClickOptionsBuilder
from .basic.mouse.mouse_press_options import MouseButton, MousePressOptions
from .find import FindAction, FindOptions
from .find.find_options_builder import (
    CascadeContext,
    CascadedRegions,
    cascade_search_regions,
)
from .object_collection import ObjectCollection, ObjectCollectionBuilder

POLL_SECONDS = 0.5


class Actions:
    """Finds, clicks, types and drags, on the screen or in mock mode.

    The finds and the input devices pick mock or live themselves, so an action does
    the same steps in both, and in mock mode it also fails when its target is not
    found.
    """

    def __init__(self) -> None:
        """Initialize Actions."""
        self.find_action = FindAction()
        self._action = Action()

    async def find(self, target: Pattern, region: Region | None = None) -> ActionResult:
        """Find a pattern on screen.

        Args:
            target: Pattern to find
            region: Region to search instead of those the pattern is configured with.
                One of those that is linked to a StateImage of the loaded
                configuration is where that one is found

        Returns:
            ActionResult with matches, or with the reason if the search could not run
        """
        causes: list[str] = []
        if region is None and target.search_regions.unplaced_links:
            from ..navigation_visibility import ImageSearcher

            placed = await ImageSearcher(find_action=self.find_action).place(
                target.search_regions, target
            )
            causes = placed.causes
            if placed.regions.is_empty():
                builder = ActionResultBuilder().with_success(False)
                return builder.with_output_text("; ".join(causes)).build()
            regions = CascadedRegions.stored(placed.regions)
        else:
            regions = cascade_search_regions(CascadeContext(pattern=target), region)
        options = regions.apply_to(FindOptions(find_all=False))
        found = await self.find_action.find(target, options)

        builder = ActionResultBuilder().with_success(found.found)
        for match in found.matches:
            builder.add_match(Match(match_object=match))
        if found.debug_data and found.debug_data.get("error"):
            causes.append(found.debug_data["error"])
        if causes and not found.found:
            builder.with_output_text("; ".join(causes))
        return builder.build()

    async def click(self, target: Any, button: str = "left") -> ActionResult:
        """Click on a target.

        Args:
            target: Pattern, Location, Region, or coordinates to click
            button: Mouse button to use: 'left', 'right' or 'middle'

        Returns:
            ActionResult

        Raises:
            ValueError: If there is no such button
        """
        press = MousePressOptions.builder().set_button(_button(button)).build()
        options = ClickOptionsBuilder().set_press_options(press).build()
        place, reason = await self._place(target)
        if place is None:
            return _failure(reason)
        return await self._action.perform(options, place)

    async def type(self, text: str, target: Any | None = None) -> ActionResult:
        """Type text, optionally at a target location.

        Args:
            text: Text to type
            target: Optional target to click before typing

        Returns:
            ActionResult
        """
        if target is not None:
            click_result = await self.click(target)
            if not click_result.success:
                return click_result
        return await self._action.type_text(text)

    def key(self, key_name: str) -> ActionResult:
        """Press a key.

        Args:
            key_name: Name of key to press (e.g., "ENTER", "ESC")

        Returns:
            ActionResult
        """
        try:
            pressed = Keyboard.press(key_name.lower())
        except Exception as e:
            return _failure(f"Could not press {key_name}: {e}")
        if not pressed:
            return _failure(f"The keyboard did not press {key_name}")
        return _success()

    def wait(self, seconds: float) -> ActionResult:
        """Wait for specified time. Mock mode only moves its own clock on.

        Args:
            seconds: Seconds to wait

        Returns:
            ActionResult
        """
        TimeWrapper().wait(seconds)
        return _success()

    async def wait_for(self, target: Pattern, timeout: float = 5.0) -> ActionResult:
        """Wait for a pattern to appear.

        Args:
            target: Pattern to wait for
            timeout: Timeout in seconds

        Returns:
            ActionResult
        """
        return await self._wait_until(target, True, timeout)

    async def wait_vanish(self, target: Pattern, timeout: float = 30.0) -> ActionResult:
        """Wait for a pattern to disappear.

        Args:
            target: Pattern to wait to vanish
            timeout: Timeout in seconds

        Returns:
            ActionResult that also fails if the pattern could not be searched for
        """
        return await self._wait_until(target, False, timeout)

    async def drag(
        self, from_target: Any, to_target: Any, duration: float = 1.0
    ) -> ActionResult:
        """Drag from one target to another.

        Args:
            from_target: Starting point
            to_target: Ending point
            duration: Duration of drag

        Returns:
            ActionResult
        """
        from .composite.drag import DragOptionsBuilder

        places = []
        for target in (from_target, to_target):
            place, reason = await self._place(target)
            if place is None:
                return _failure(reason)
            places.append(place)
        options = DragOptionsBuilder().set_move_duration(duration).build()
        return await self._action.perform(options, *places)

    async def _wait_until(
        self, target: Pattern, visible: bool, timeout: float
    ) -> ActionResult:
        """Look for the pattern until it is, or is not, on the screen.

        Mock mode looks once: its screen does not change while an action waits.
        """
        clock = TimeWrapper()
        deadline = clock.timestamp() + timeout
        while True:
            found = await self.find(target)
            if not found.success and found.output_text:
                reason = f"Could not search for {target.name}: {found.output_text}"
            elif found.success is visible:
                return _success()
            else:
                state = "not found" if visible else "still visible"
                reason = f"Pattern {target.name} {state} after {timeout}s"
            if MockModeManager.is_mock_mode() or clock.timestamp() >= deadline:
                return _failure(reason)
            clock.wait(POLL_SECONDS)

    async def _place(self, target: Any) -> tuple[ObjectCollection | None, str]:
        """Get the collection with the screen point of a target.

        Args:
            target: Pattern, Location, Region, or coordinates

        Returns:
            The collection, or None and the reason why there is no such point
        """
        if isinstance(target, Location):
            point = target
        elif isinstance(target, Region):
            point = target.get_center()
        elif isinstance(target, Pattern):
            found = await self.find(target)
            if not found.success:
                limited = not target.search_regions.is_empty()
                absent = "not in its search regions" if limited else "not on the screen"
                reason = found.output_text or absent
                return None, f"Could not find {target.name}: {reason}"
            point = found.matches[0].screen_point()
        elif isinstance(target, tuple | list) and len(target) == 2:
            point = Location(target[0], target[1])
        else:
            return None, f"Unsupported target type: {type(target).__name__}"
        return ObjectCollectionBuilder().with_locations(point).build(), ""


def _button(name: str) -> MouseButton:
    try:
        return MouseButton[name.upper()]
    except KeyError:
        raise ValueError(f"Invalid button: {name}") from None


def _success() -> ActionResult:
    return ActionResultBuilder().with_success(True).build()


def _failure(reason: str) -> ActionResult:
    return ActionResultBuilder().with_success(False).with_output_text(reason).build()
