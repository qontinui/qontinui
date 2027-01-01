"""Mouse action executor for all mouse-related actions.

This module provides the MouseActionExecutor class that handles all mouse operations
including movement, clicking, dragging, and scrolling. TargetResolver tells which
point of the screen a target leads to.
"""

import logging
import time
from collections.abc import Awaitable, Callable
from functools import cached_property
from typing import Any

from ..actions.action_result import ActionResult
from ..actions.held_input import released, require
from ..config.schema import (
    Action,
    ClickActionConfig,
    Coordinates,
    CoordinatesTarget,
    DragActionConfig,
    HighlightActionConfig,
    MouseDownActionConfig,
    MouseMoveActionConfig,
    MouseUpActionConfig,
    Region,
    RegionTarget,
    ScrollActionConfig,
    TargetConfig,
)
from ..exceptions import ActionExecutionError
from ..hal.interfaces.input_controller import MouseButton as HALMouseButton
from .accessibility_action import click_element, first_element
from .base import (
    ActionExecutorBase,
    ActionOutcome,
    TargetNotFoundError,
    failure_reason,
)
from .registry import register_executor
from .target_resolver import TargetResolver

logger = logging.getLogger(__name__)


@register_executor
class MouseActionExecutor(ActionExecutorBase):
    """Executor for mouse-related actions.

    Handles all mouse operations including:
    - MOUSE_MOVE: Move cursor to position
    - MOUSE_DOWN: Press and hold button
    - MOUSE_UP: Release button
    - MOUSE_SCROLL / SCROLL: Scroll wheel
    - CLICK: Combined move + down + up with timing
    - DOUBLE_CLICK: Click with count=2
    - RIGHT_CLICK: Click with button=right
    - DRAG: Move + down + move + up

    All actions support coordinate, image, text, state (stateImage, stateRegion,
    stateLocation, stateString), accessibility and previous-result targets. A
    target that cannot be located fails the action; it never falls back to the
    current mouse position.
    """

    def get_supported_action_types(self) -> list[str]:
        """Get list of mouse action types this executor handles.

        Returns:
            List of action type strings
        """
        return [
            "MOUSE_MOVE",
            "MOUSE_DOWN",
            "MOUSE_UP",
            "MOUSE_SCROLL",
            "SCROLL",
            "CLICK",
            "DOUBLE_CLICK",
            "RIGHT_CLICK",
            "DRAG",
            "HIGHLIGHT",
        ]

    async def execute(self, action: Action, typed_config: Any) -> bool | ActionOutcome:
        """Execute mouse action with validated configuration.

        Args:
            action: Pydantic Action model
            typed_config: Type-specific validated configuration object

        Returns:
            True if the action succeeded, or how it failed

        Raises:
            ActionExecutionError: If action execution fails critically
        """
        logger.debug(
            f"MouseActionExecutor.execute() called for {action.type} (ID: {action.id}); "
            f"typed config type: {type(typed_config).__name__}"
        )

        action_type = action.type
        logger.debug(f"Executing mouse action: {action_type}")

        try:
            if action_type == "MOUSE_MOVE":
                return await self._execute_mouse_move(action, typed_config)
            elif action_type == "MOUSE_DOWN":
                return await self._execute_mouse_down(action, typed_config)
            elif action_type == "MOUSE_UP":
                return await self._execute_mouse_up(action, typed_config)
            elif action_type in ("MOUSE_SCROLL", "SCROLL"):
                return await self._execute_scroll(action, typed_config)
            elif action_type == "CLICK":
                return await self._execute_click(action, typed_config)
            elif action_type == "DOUBLE_CLICK":
                return await self._execute_double_click(action, typed_config)
            elif action_type == "RIGHT_CLICK":
                return await self._execute_right_click(action, typed_config)
            elif action_type == "DRAG":
                return await self._execute_drag(action, typed_config)
            elif action_type == "HIGHLIGHT":
                return await self._execute_highlight(action, typed_config)
            else:
                raise ActionExecutionError(
                    action_type=action_type,
                    reason=f"Unsupported action type: {action_type}",
                )

        except ActionExecutionError:
            raise
        except TargetNotFoundError as e:
            logger.error(f"{action_type}: {e}")
            return ActionOutcome(success=False, error=e, did_nothing=True)
        except Exception as e:
            logger.error(f"Error executing {action_type}: {e}")
            raise ActionExecutionError(
                action_type=action_type, reason=f"Failed to execute {action_type}: {e}"
            ) from e

    async def click_target(self, target: TargetConfig) -> None:
        """Left-click ``target`` once, for an action that needs it focused.

        Args:
            target: Target configuration; currentPosition clicks where the
                mouse already is

        Raises:
            TargetNotFoundError: If the target was not found, so nothing was clicked
            InputControlError: If the click failed
        """
        if target.type == "currentPosition":
            self.context.note_press()
            require(self.context.mouse.click(), "mouse_click", "a click")
            return
        element = await self._targets.element_result(target)
        if element is not None:
            await self.click_result(element)
            return
        location = await self._targets.point(target)
        if location is None:
            raise self._targets.not_found(target)
        self.context.note_press()
        require(self.context.mouse.click(*location), "mouse_click", f"{location}")

    async def click_result(self, element: ActionResult) -> None:
        """Left-click once the accessibility element behind a result.

        Args:
            element: Result from TargetResolver.element_result()

        Raises:
            InputControlError: If the click failed
        """
        clicked = await self._click_itself(element)
        if clicked is not None:
            require(clicked, "accessibility_click", "the element")
            return
        self.context.note_press(element)
        point = await self._targets.screen_point(element, element.matches[0])
        location = (point.x, point.y)
        require(self.context.mouse.click(*location), "mouse_click", f"{location}")

    async def _click_itself(self, element: ActionResult) -> bool | None:
        """Click an element through its capture; None when nothing was sent."""
        if element.has_screen_position:
            # Refuses one the mouse cannot reach: the capture may use the mouse too
            await self._targets.screen_point(element, element.matches[0])
        else:
            # Before the click, which may have reached the page even if it fails
            self.context.note_press(element)
        clicked = await click_element(self.context, element)
        if clicked:
            self.context.note_press(element)
        return clicked

    # Helper methods

    @cached_property
    def _targets(self) -> TargetResolver:
        return TargetResolver(self.context)

    def _move(self, point: tuple[int, int], duration: float = 0.0) -> None:
        """Move the mouse, or raise InputControlError."""
        require(self.context.mouse.move(*point, duration), "mouse_move", f"{point}")

    def _press(self, button: HALMouseButton) -> None:
        """Press a button where the mouse is, or raise InputControlError."""
        pressed = self.context.mouse.down(button=button)
        require(pressed, "mouse_down", f"{button.value} button")

    def _release(self, button: HALMouseButton) -> None:
        """Release a button where the mouse is, or raise InputControlError."""
        done = self.context.mouse.up(button=button)
        require(done, "mouse_up", f"{button.value} button")

    def _convert_mouse_button(self, button_str: str | None) -> HALMouseButton:
        """Convert button string to HAL MouseButton enum.

        Args:
            button_str: Button name ("LEFT", "RIGHT", "MIDDLE") or None

        Returns:
            HAL MouseButton enum value
        """
        if button_str is None:
            return HALMouseButton.LEFT

        button_map = {
            "LEFT": HALMouseButton.LEFT,
            "RIGHT": HALMouseButton.RIGHT,
            "MIDDLE": HALMouseButton.MIDDLE,
        }
        return button_map.get(button_str.upper(), HALMouseButton.LEFT)

    @staticmethod
    def _names_a_place(target: TargetConfig) -> bool:
        """Whether the action must happen at the target, not where the mouse is."""
        return target.type != "currentPosition"

    # Pure action executors

    async def _execute_mouse_move(
        self, action: Action, typed_config: MouseMoveActionConfig
    ) -> bool:
        """Execute MOUSE_MOVE action (pure) - move mouse to position.

        Args:
            action: Action model
            typed_config: Validated MouseMoveActionConfig

        Returns:
            True if successful
        """
        location = await self._targets.point(typed_config.target)
        if not location:
            raise self._targets.not_found(typed_config.target)

        # Get duration from config (convert milliseconds to seconds)
        duration_ms = typed_config.move_duration or 0
        duration_seconds = duration_ms / 1000.0 if duration_ms else 0.0

        # If moveInstantly is True, override duration
        if typed_config.move_instantly:
            duration_seconds = 0.0
            logger.debug("moveInstantly=True, duration set to 0")

        logger.debug(
            f"Moving mouse to {location} (duration: {duration_ms}ms = {duration_seconds}s)"
        )
        logger.info(f"Moving mouse to {location} (duration: {duration_ms}ms)")
        self.context.pointed_at = None
        self._move(location, duration_seconds)
        return True

    async def _execute_mouse_down(
        self, action: Action, typed_config: MouseDownActionConfig
    ) -> bool:
        """Execute MOUSE_DOWN action (pure) - press and hold mouse button.

        Args:
            action: Action model
            typed_config: Validated MouseDownActionConfig

        Returns:
            True if successful
        """
        # Convert button type
        button = self._convert_mouse_button(
            typed_config.mouse_button.value if typed_config.mouse_button else None
        )

        # Get optional position
        location = None
        if typed_config.target:
            location = await self._targets.point(typed_config.target)
            if location is None and self._names_a_place(typed_config.target):
                raise self._targets.not_found(typed_config.target)
        elif typed_config.coordinates:
            location = (typed_config.coordinates.x, typed_config.coordinates.y)

        self.context.note_press()
        if location:
            logger.info(f"Pressing {button.value} button at {location}")
            pressed = self.context.mouse.down(location[0], location[1], button)
        else:
            logger.info(f"Pressing {button.value} button at current position")
            pressed = self.context.mouse.down(button=button)
        require(pressed, "mouse_down", f"{button.value} button")
        return True

    async def _execute_mouse_up(
        self, action: Action, typed_config: MouseUpActionConfig
    ) -> bool | ActionOutcome:
        """Execute MOUSE_UP action (pure) - release mouse button.

        Args:
            action: Action model
            typed_config: Validated MouseUpActionConfig

        Returns:
            True, or a failure if the button was not released at its target
        """
        # Convert button type
        button = self._convert_mouse_button(
            typed_config.mouse_button.value if typed_config.mouse_button else None
        )

        # Get optional position
        location = None
        if typed_config.target:
            try:
                location = await self._targets.point(typed_config.target)
            except Exception:
                # Never leave the button held down
                self.context.mouse.up(button=button)
                raise
            if location is None and self._names_a_place(typed_config.target):
                self._release(button)
                # Not raised, which would say that nothing was done
                error = self._targets.not_found(typed_config.target)
                logger.error(f"MOUSE_UP at the current position: {error}")
                return ActionOutcome(success=False, error=error)
        elif typed_config.coordinates:
            location = (typed_config.coordinates.x, typed_config.coordinates.y)

        if location:
            self.context.pointed_at = None
            logger.info(f"Releasing {button.value} button at {location}")
            released_there = self.context.mouse.up(location[0], location[1], button)
            require(released_there, "mouse_up", f"{button.value} button")
        else:
            logger.info(f"Releasing {button.value} button at current position")
            self._release(button)
        return True

    async def _execute_scroll(
        self, action: Action, typed_config: ScrollActionConfig
    ) -> bool:
        """Execute SCROLL/MOUSE_SCROLL action - scroll mouse wheel.

        Args:
            action: Action model
            typed_config: Validated ScrollActionConfig

        Returns:
            True if successful
        """
        # Get scroll direction and distance
        direction = typed_config.direction
        clicks = typed_config.clicks or 3  # Default to 3 clicks

        # Get optional target location
        location = None
        if typed_config.target:
            location = await self._targets.point(typed_config.target)
            if location:
                # Move to location before scrolling
                self.context.pointed_at = None
                self._move(location)
            elif self._names_a_place(typed_config.target):
                raise self._targets.not_found(typed_config.target)

        logger.info(f"Scrolling {direction} by {clicks} clicks")
        amount = clicks if direction in ("up", "right") else -clicks
        if direction in ("left", "right"):
            scrolled = self.context.mouse.scroll(0, horizontal_clicks=amount)
        else:
            scrolled = self.context.mouse.scroll(amount)
        require(scrolled, "mouse_scroll", f"scrolling {direction}")
        return True

    # Combined action executors

    async def _execute_click(
        self, action: Action, typed_config: ClickActionConfig
    ) -> bool:
        """Execute CLICK action - combined move + down + up with timing.

        This is a COMBINED action that orchestrates pure actions. It clicks every
        match of an allResults target, and as many of another one as its
        maxMatchesToActOn says, the best first. It ends with a click that fails.

        Args:
            action: Action model
            typed_config: Validated ClickActionConfig

        Returns:
            True if successful

        Raises:
            ActionExecutionError: If some matches were clicked, but not all
        """
        acted = await self._act_on_several(
            action,
            typed_config.target,
            "clicked",
            lambda result: self._click_once(action, typed_config, result),
        )
        if not acted:
            await self._click_once(action, typed_config, None)
        return True

    async def _act_on_several(
        self,
        action: Action,
        target: Any,
        done: str,
        act: Callable[[ActionResult], Awaitable[None]],
    ) -> bool:
        """Act on each match of a target of which several are meant.

        Another attempt goes on with the match that failed, without a new search. It
        does all of the action to that match: a double click whose second press failed
        presses there three times.

        Args:
            action: Action model
            target: Target configuration
            done: What was done to a match, for the error
            act: Acts on the one match of a result

        Returns:
            False, without doing anything, if the action acts on one match only

        Raises:
            ActionExecutionError: If some matches were acted on, but not all
        """
        several: list[ActionResult] | None
        several, before = self.context.partly_done or (
            await self._targets.several_results(target),
            0,
        )
        if several is None:
            return False
        for count, result in enumerate(several[before:], before):
            try:
                if count and (halted := self.context.halt_reason()):
                    raise halted
                await act(result)
            except Exception as e:
                if not count:
                    raise
                self.context.partly_done = several, count
                # Without the error as cause, which would be reported in its place
                raise ActionExecutionError(
                    action_type=action.type,
                    reason=f"{count} of {len(several)} matches were {done}, then: "
                    + failure_reason(e),
                    action_id=action.id,
                ) from None
        return True

    async def _click_once(
        self,
        action: Action,
        typed_config: ClickActionConfig,
        found: ActionResult | None,
    ) -> None:
        """Click the target, or one match of it, as often as numberOfClicks says.

        Args:
            action: Action model
            typed_config: Validated ClickActionConfig
            found: Result with only the match to click, None to look for the target
        """
        # DEBUG: Write to file to confirm this method is called

        logger.debug(f"_execute_click() called for action {action.id}")
        logger.debug(f"Target: {typed_config.target}")
        logger.debug(f"Mouse button: {typed_config.mouse_button}")

        logger.info("[COMBINED ACTION: CLICK] Starting click action")
        logger.debug("Starting click action")

        # An accessibility element is clicked itself, by a single left click
        target = typed_config.target
        single_left = (
            typed_config.mouse_button is None
            or str(typed_config.mouse_button.value).upper() == "LEFT"
        ) and (typed_config.number_of_clicks or 1) == 1
        if found is None:
            element = await self._targets.element_result(target)
        else:
            element = found if first_element(found) is not None else None
        if element is not None and single_left:
            clicked = await self._click_itself(element)
            if clicked is not None:
                require(clicked, "accessibility_click", "the element")
                # No mouse.clicked event: no coordinate was clicked
                if typed_config.pause_after_release:
                    self.context.time.wait(typed_config.pause_after_release / 1000.0)
                return

        # Check if target is None or currentPosition (pure action)
        location = None
        if (result := element or found) is not None:
            screen_point = await self._targets.screen_point(result, result.matches[0])
            location = (screen_point.x, screen_point.y)
        elif typed_config.target and typed_config.target.type != "currentPosition":
            logger.debug(f"Getting target location for: {typed_config.target}")
            location = await self._targets.point(typed_config.target)
            logger.debug(f"Got location: {location}")
            if not location:
                raise self._targets.not_found(typed_config.target)
        else:
            logger.debug(
                "No target specified - clicking at current position (pure action)"
            )
            logger.debug("No target - clicking at current position")

        # Kept for a retry, which would click where the mouse is without it
        self.context.note_press(element)

        # Get button
        button_value = (
            typed_config.mouse_button.value if typed_config.mouse_button else None
        )
        logger.info(
            f"[CLICK DEBUG] Raw mouse_button from config: {typed_config.mouse_button}, value: {button_value}"
        )
        button = self._convert_mouse_button(button_value)
        logger.info(f"[CLICK DEBUG] Converted button: {button}, type: {type(button)}")
        logger.debug(f"Button converted: {button}")

        # Get click count
        click_count = typed_config.number_of_clicks or 1
        logger.debug(f"Click count: {click_count}")

        # Get timing values (convert milliseconds to seconds)
        hold_duration = (
            typed_config.press_duration
            or self._get_default_timing("mouse", "click_hold_duration", 100)
        ) / 1000.0
        release_delay = (
            typed_config.pause_after_release
            or self._get_default_timing("mouse", "click_release_delay", 0)
        ) / 1000.0

        # Safety settings
        safety_release = self._get_default_timing("mouse", "click_safety_release", True)
        safety_delay = self._get_default_timing("mouse", "safety_release_delay", 0.1)

        # Get current position for logging
        logger.debug("Getting current mouse position...")
        current_pos = self.context.mouse.position()
        logger.debug(f"Current position: ({current_pos.x}, {current_pos.y})")
        logger.debug(
            f"Target: {location}, Button: {button.value}, Count: {click_count}"
        )
        logger.debug(f"Timing: hold={hold_duration}s, release={release_delay}s")

        # Step 1: Safety - Release all buttons first (if enabled)
        if safety_release:
            logger.debug("Step 1: Release all mouse buttons")
            logger.debug("Step 1: Safety release - calling mouse.up() 3 times")
            self.context.mouse.up(button=HALMouseButton.LEFT)
            logger.debug("  - Released LEFT")
            self.context.mouse.up(button=HALMouseButton.RIGHT)
            logger.debug("  - Released RIGHT")
            self.context.mouse.up(button=HALMouseButton.MIDDLE)
            logger.debug("  - Released MIDDLE")
            self.context.time.wait(safety_delay)
            logger.debug("  - Safety delay completed")

        # Step 1.5: Move to target location if specified
        if location:
            logger.debug(f"Step 1.5: Moving to target location: {location}")
            logger.debug(f"Step 1.5: Moving mouse to ({location[0]}, {location[1]})")
            self._move(location)
            logger.debug("  - Move command issued")
            # Small delay after move to ensure GUI registers position
            self.context.time.wait(0.05)
            logger.debug("  - Post-move delay completed")

        # Step 2: Perform clicks at target/current position
        click_location = location if location else "current position"
        logger.info(
            f"[CLICK DEBUG] Step 2: Perform {click_count} click(s) at {click_location} with button {button}"
        )
        logger.debug(f"Step 2: Starting {click_count} click(s) at {click_location}")
        for i in range(click_count):
            logger.info(
                f"[CLICK DEBUG] Click {i + 1}/{click_count} - Pressing {button}"
            )
            logger.debug(f"  Click {i + 1}/{click_count}")

            # Sub-action: MOUSE_DOWN
            logger.info(f"[CLICK DEBUG] Calling mouse.down with button={button}")
            logger.debug(f"    - Calling mouse.down(button={button})")
            self._press(button)
            with released(lambda: self._release(button)):
                self.context.time.wait(hold_duration)
            logger.debug("    - released")

            if i < click_count - 1:
                self.context.time.wait(release_delay)
                logger.debug("    - inter-click delay completed")

        # Step 3: Final safety release
        self.context.time.wait(release_delay)
        self.context.mouse.up(button=button)
        logger.debug("Step 3: Final safety release")
        logger.debug("Step 3: Final safety release completed")

        # Step 4: Emit MOUSE_CLICKED event with actual click coordinates
        # This enables coordinate validation by comparing with FIND results
        if location:
            from ..reporting import EventType, emit_event

            emit_event(
                EventType.MOUSE_CLICKED,
                data={
                    "x": location[0],
                    "y": location[1],
                    "button": button.value,
                    "clicks": click_count,
                    "click_type": "double" if click_count > 1 else "single",
                    "target_type": (
                        typed_config.target.type if typed_config.target else "unknown"
                    ),
                    "timestamp": time.time(),
                    "action_id": action.id,
                },
            )
            logger.debug(
                f"Step 4: Emitted MOUSE_CLICKED event with location={location}"
            )

        logger.info(
            f"[COMBINED ACTION: CLICK] Completed {click_count} {button.value}-click(s)"
        )
        logger.debug(f"SUCCESS: Completed {click_count} {button.value}-click(s)")

    async def _execute_double_click(
        self, action: Action, typed_config: ClickActionConfig
    ) -> bool:
        """Execute DOUBLE_CLICK action - convenience wrapper for CLICK with count=2.

        Args:
            action: Action model
            typed_config: Validated ClickActionConfig

        Returns:
            True if successful
        """
        logger.info("[COMBINED ACTION: DOUBLE_CLICK] Delegating to CLICK with count=2")

        # Create modified config with count=2
        from ..config.schema import ClickActionConfig

        double_click_config = ClickActionConfig(
            target=typed_config.target if typed_config else None,
            number_of_clicks=2,
            mouse_button=typed_config.mouse_button if typed_config else None,
            press_duration=typed_config.press_duration if typed_config else None,
            pause_after_press=typed_config.pause_after_press if typed_config else None,
            pause_after_release=(
                typed_config.pause_after_release if typed_config else None
            ),
        )

        return await self._execute_click(action, double_click_config)

    async def _execute_right_click(
        self, action: Action, typed_config: ClickActionConfig
    ) -> bool:
        """Execute RIGHT_CLICK action - convenience wrapper for CLICK with button=right.

        Args:
            action: Action model
            typed_config: Validated ClickActionConfig

        Returns:
            True if successful
        """
        logger.info(
            "[COMBINED ACTION: RIGHT_CLICK] Delegating to CLICK with button=right"
        )

        # Create modified config with button=right
        from ..config.schema import ClickActionConfig, MouseButton

        right_click_config = ClickActionConfig(
            target=typed_config.target if typed_config else None,
            number_of_clicks=typed_config.number_of_clicks if typed_config else 1,
            mouse_button=MouseButton.RIGHT,
            press_duration=typed_config.press_duration if typed_config else None,
            pause_after_press=typed_config.pause_after_press if typed_config else None,
            pause_after_release=(
                typed_config.pause_after_release if typed_config else None
            ),
        )

        return await self._execute_click(action, right_click_config)

    async def _execute_drag(
        self, action: Action, typed_config: DragActionConfig
    ) -> bool:
        """Execute DRAG action - move + down + move + up.

        This is a COMBINED action using pure actions:
        1. Move to start position
        2. Press button
        3. Move to end position (with button held)
        4. Release button

        Args:
            action: Action model
            typed_config: Validated DragActionConfig

        Returns:
            True if successful
        """
        logger.info("[COMBINED ACTION: DRAG] Starting drag action")

        # Get start location
        start = await self._targets.point(typed_config.source)
        if not start:
            raise self._targets.not_found(typed_config.source)

        # Get destination - can be TargetConfig, Coordinates, or Region
        destination = typed_config.destination
        if isinstance(destination, Coordinates):
            destination = CoordinatesTarget(coordinates=destination)
        elif isinstance(destination, Region):
            destination = RegionTarget(region=destination)
        end = await self._targets.point(destination)
        if not end:
            raise self._targets.not_found(typed_config.destination)

        # Get timing values (convert milliseconds to seconds)
        duration = (
            typed_config.drag_duration
            or self._get_default_timing("mouse", "drag_default_duration", 500)
        ) / 1000.0
        start_delay = (
            typed_config.delay_before_move
            or self._get_default_timing("mouse", "drag_start_delay", 100)
        ) / 1000.0
        end_delay = (
            typed_config.delay_after_drag
            or self._get_default_timing("mouse", "drag_end_delay", 100)
        ) / 1000.0

        logger.debug(f"From {start} to {end}")
        logger.debug(
            f"Timing: duration={duration}s, start_delay={start_delay}s, end_delay={end_delay}s"
        )

        # Step 1: Move to start position
        logger.debug("Step 1: Move to start")
        self._move(start)

        # Step 2: Press button
        self.context.time.wait(start_delay)
        logger.debug("Step 2: Press left button")
        self.context.note_press()
        self._press(HALMouseButton.LEFT)
        with released(lambda: self._release(HALMouseButton.LEFT)):
            # Step 3: Move to end position (dragging)
            self.context.time.wait(start_delay)
            logger.debug("Step 3: Move to end (dragging)")
            self._move(end, duration)
            self.context.time.wait(end_delay)

        logger.info("[COMBINED ACTION: DRAG] Completed")
        return True

    async def _execute_highlight(
        self, action: Action, typed_config: HighlightActionConfig
    ) -> bool:
        """Execute HIGHLIGHT action - visually highlight a screen region.

        It highlights every match of an allResults target, and as many of another one
        as its maxMatchesToActOn says.

        Args:
            action: Action model
            typed_config: Validated HighlightActionConfig

        Returns:
            True if successful
        """
        from .highlight_overlay import HighlightOverlay

        # Extract configuration with defaults
        duration = typed_config.duration or 2000  # Default 2 seconds
        color = typed_config.color or "#FF0000"  # Default red
        thickness = typed_config.thickness or 3  # Default 3px
        style = typed_config.style or "box"  # Default box style

        def show(x: int, y: int) -> None:
            logger.info(
                f"Highlighting at ({x}, {y}) - duration={duration}ms, color={color}, "
                f"thickness={thickness}px, style={style}"
            )
            HighlightOverlay(
                x=x,
                y=y,
                duration_ms=duration,
                color=color,
                thickness=thickness,
                style=style,
            ).show()

        async def show_match(result: ActionResult) -> None:
            point = await self._targets.screen_point(result, result.matches[0])
            show(point.x, point.y)

        target = typed_config.target
        if not await self._act_on_several(action, target, "highlighted", show_match):
            location = await self._targets.point(target)
            if not location:
                raise self._targets.not_found(target)
            show(*location)
        return True
