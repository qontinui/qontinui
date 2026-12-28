"""Mouse action executor for all mouse-related actions.

This module provides the MouseActionExecutor class that handles all mouse operations
including movement, clicking, dragging, and scrolling.

# Multi-Monitor Coordinate System
# ===============================
#
# When targeting FIND results on multi-monitor setups, coordinate translation is critical.
#
# ## The Problem
#
# FIND can capture screenshots in two modes:
# 1. Virtual Desktop (monitor_index=None): Captures all monitors combined
# 2. Specific Monitor (monitor_index=N): Captures only that monitor
#
# The coordinate system of match results differs based on capture mode:
# - Virtual desktop capture: Coordinates are relative to (0,0) of combined screenshot
# - Specific monitor capture: Coordinates are relative to (0,0) of that monitor
#
# ## The Solution
#
# This module uses CoordinateService with proper coordinate translation based on
# the coordinate space the ActionResult carries:
#
# - If in_screen_coordinates is set: Use the point as is (configured positions)
# - If monitor_index is None: Use match_to_screen() to add virtual desktop origin
# - If monitor_index is set: Use monitor_to_screen() to add that monitor's offset
#
# ## Example: Virtual Desktop Capture
#
# Monitor layout:
#     Left: (-1920, 702), 1920x1080
#     Primary: (0, 0), 3840x2160
#
# Virtual desktop origin: (-1920, 0)
# FIND captures virtual desktop, finds image at (65, 1372)
# After conversion: match_to_screen(65, 1372) -> ScreenPoint(-1855, 1372)
#
# ## Example: Specific Monitor Capture
#
# FIND captures monitor 1 (primary at 0,0), finds image at (1126, 141)
# After conversion: monitor_to_screen(1126, 141, monitor=1) -> ScreenPoint(1126, 141)
# (No offset needed since primary monitor is at 0,0)
"""

import logging
import time
from dataclasses import replace
from typing import Any

from ..actions.action_result import ActionResult
from ..actions.held_input import released, require
from ..config.models.targets import ResultIndexTarget
from ..config.schema import (
    AccessibilityTarget,
    Action,
    ClickActionConfig,
    Coordinates,
    DragActionConfig,
    HighlightActionConfig,
    MouseDownActionConfig,
    MouseMoveActionConfig,
    MouseUpActionConfig,
    Region,
    ScrollActionConfig,
    TargetConfig,
)
from ..coordinates import CoordinateService, ScreenPoint
from ..exceptions import ActionExecutionError
from ..find.match import Match
from ..hal.interfaces.input_controller import MouseButton as HALMouseButton
from .accessibility_action import click_element, first_element
from .base import ActionExecutorBase, ActionOutcome, TargetNotFoundError
from .registry import register_executor
from .search_options import matches_to_act_on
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
        element = await self.element_result(target)
        if element is not None:
            await self.click_result(element)
            return
        location = await self._get_target_location(target)
        if location is None:
            raise TargetNotFoundError(target)
        self.context.note_press()
        require(self.context.mouse.click(*location), "mouse_click", f"{location}")

    async def click_result(self, element: ActionResult) -> None:
        """Left-click once the accessibility element behind a result.

        Args:
            element: Result from element_result()

        Raises:
            InputControlError: If the click failed
        """
        clicked = await self._click_itself(element)
        if clicked is not None:
            require(clicked, "accessibility_click", "the element")
            return
        self.context.note_press(element)
        point = await self._match_to_screen_point(element, element.matches[0])
        location = (point.x, point.y)
        require(self.context.mouse.click(*location), "mouse_click", f"{location}")

    async def _click_itself(self, element: ActionResult) -> bool | None:
        """Click an element through its capture; None when nothing was sent."""
        if element.has_screen_position:
            # Refuses one the mouse cannot reach: the capture may use the mouse too
            await self._match_to_screen_point(element, element.matches[0])
        else:
            # Before the click, which may have reached the page even if it fails
            self.context.note_press(element)
        clicked = await click_element(self.context, element)
        if clicked:
            self.context.note_press(element)
        return clicked

    async def element_result(self, target: TargetConfig | None) -> ActionResult | None:
        """Get the result whose first match is the accessibility element meant.

        Args:
            target: Target configuration; None means the element last found or
                clicked, until the mouse goes elsewhere

        Returns:
            The result, or None when the target names no accessibility element

        Raises:
            TargetNotFoundError: If an accessibility target is not on screen
        """
        if isinstance(target, AccessibilityTarget):
            located = await TargetResolver(self.context).wait_for(target)
            if located is None:
                raise TargetNotFoundError(target)
            return located
        index = 0
        last: ActionResult | None = self.context.last_action_result
        if target is None:
            last = self.context.pointed_at
        elif isinstance(target, ResultIndexTarget):
            index = target.index
        elif target.type not in ("lastFindResult", "allResults"):
            return None
        if last is None or not 0 <= index < len(last.matches):
            return None
        meant = replace(last, matches=(last.matches[index],)) if index else last
        return meant if first_element(meant) is not None else None

    async def _several_results(
        self, target: TargetConfig | None
    ) -> list[ActionResult] | None:
        """Look for a target of which the action is to act on several matches.

        Args:
            target: Target configuration

        Returns:
            A result for each match to act on, the best first, or None if the action
            acts on one match only

        Raises:
            TargetNotFoundError: If the target was not found
            ValueError: If more matches are to be acted on than a search returns, and
                there are more
        """
        options = getattr(target, "search_options", None)
        limit = matches_to_act_on(options)
        if target is None or options is None or limit == 1:
            return None
        found = await TargetResolver(self.context).wait_for(
            target, find_all=True, acts_on_several=True
        )
        if found is None:
            raise TargetNotFoundError(target)
        count = len(found.matches)
        most = options.max_matches
        if (
            (limit is None or limit > count)
            and found.limit_reached
            and (not most or most > count)
        ):
            raise ValueError(
                f"the target has more than the {count} matches that a search returns; "
                f"raise its similarity or limit maxMatchesToActOn to {count}"
            )
        return [replace(found, matches=(match,)) for match in found.matches[:limit]]

    # Helper methods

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

    async def _get_target_location(
        self, target: TargetConfig | None
    ) -> tuple[int, int] | None:
        """Get target location from TargetConfig.

        Handles different target types:
        - CoordinatesTarget: Use specified coordinates
        - RegionTarget: Use center of region
        - CurrentPositionTarget: Return None (use current position)
        - LastFindResultTarget: Use first match from last action result
        - ResultIndexTarget: Use specific match from last action result by index
        - ResultByImageTarget: Use match from specific image in last action result
        - ImageTarget, StateImageTarget, StateRegionTarget, StateLocationTarget,
          StateStringTarget, TextTarget, AccessibilityTarget: Locate through
          TargetResolver, waiting as long as the target's search options say and
          leaving the last action result unchanged
        - None: Return None (no target specified)

        Args:
            target: Target configuration or None

        Returns:
            Tuple of (x, y) coordinates or None if not found or current position
        """

        from ..config.models.targets import (
            AllResultsTarget,
            CoordinatesTarget,
            ImageTarget,
            LastFindResultTarget,
            RegionTarget,
            ResultByImageTarget,
            StateImageTarget,
            StateLocationTarget,
            StateRegionTarget,
            StateStringTarget,
            TextTarget,
        )

        logger.debug("_get_target_location() called")
        logger.debug(f"  target: {target}")
        logger.debug(f"  target type: {type(target).__name__ if target else 'None'}")
        logger.debug(f"  target is None: {target is None}")

        if target:
            logger.debug(f"  hasattr(target, 'type'): {hasattr(target, 'type')}")
            if hasattr(target, "type"):
                logger.debug(f"  target.type: {target.type}")
            logger.debug(
                f"  isinstance(target, LastFindResultTarget): {isinstance(target, LastFindResultTarget)}"
            )
            logger.debug(
                f"  isinstance(target, ImageTarget): {isinstance(target, ImageTarget)}"
            )
            logger.debug(
                f"  isinstance(target, CoordinatesTarget): {isinstance(target, CoordinatesTarget)}"
            )
            logger.debug(
                f"  isinstance(target, RegionTarget): {isinstance(target, RegionTarget)}"
            )

        logger.debug(f"_get_target_location() called with target={target}")
        logger.debug(f"Target type: {type(target).__name__ if target else 'None'}")

        # When target is None, no target specified
        if target is None:
            logger.debug("Target is None - no target specified")
            return None

        # Handle typed targets
        if isinstance(target, CoordinatesTarget):
            coords = target.coordinates
            logger.debug(f"Using coordinates: ({coords.x}, {coords.y})")
            return (coords.x, coords.y)

        elif isinstance(target, RegionTarget):
            region = target.region
            # Return center of region
            x = region.x + region.width // 2
            y = region.y + region.height // 2
            logger.debug(f"Using region center: ({x}, {y})")
            return (x, y)

        elif isinstance(target, LastFindResultTarget):
            logger.debug("Target is LastFindResultTarget")
            logger.debug(f"self.context type: {type(self.context)}")
            logger.debug(
                f"self.context has 'last_action_result': {hasattr(self.context, 'last_action_result')}"
            )

            if hasattr(self.context, "last_action_result"):
                logger.debug(
                    f"self.context.last_action_result: {self.context.last_action_result}"
                )
                logger.debug(
                    f"self.context.last_action_result type: {type(self.context.last_action_result)}"
                )
                logger.debug(
                    f"self.context.last_action_result is None: {self.context.last_action_result is None}"
                )

                if self.context.last_action_result:
                    logger.debug(
                        f"matches count: {len(self.context.last_action_result.matches) if self.context.last_action_result.matches else 0}"
                    )
            else:
                logger.debug(
                    "ERROR: context does not have 'last_action_result' attribute"
                )

            # Use first match from last action result
            if (
                self.context.last_action_result
                and self.context.last_action_result.matches
            ):
                match = self.context.last_action_result.matches[0]
                # Convert FIND match coordinates to absolute screen coordinates
                # using the CoordinateService singleton
                screen_point = await self._match_to_screen_point(
                    self.context.last_action_result, match
                )
                location = (screen_point.x, screen_point.y)
                logger.debug(
                    f"Using last action result match[0]: raw=({match.x}, {match.y}), "
                    f"screen={location}"
                )
                logger.debug(
                    f"Using last action result match[0]: raw=({match.x}, {match.y}), "
                    f"screen={location} (via CoordinateService)"
                )
                return location
            else:
                logger.debug(
                    "ERROR: LastFindResultTarget requested but no matches in last_action_result"
                )
                logger.error(
                    "LastFindResultTarget requested but no matches in last_action_result"
                )
                return None

        elif isinstance(target, ResultIndexTarget):
            logger.debug(f"Target is ResultIndexTarget with index={target.index}")
            # Access specific match by index
            if not self.context.last_action_result:
                logger.error(
                    "ResultIndexTarget requested but no last_action_result available"
                )
                return None

            matches = self.context.last_action_result.matches
            if not matches:
                logger.error(
                    "ResultIndexTarget requested but no matches in last_action_result"
                )
                return None

            if target.index < 0 or target.index >= len(matches):
                logger.error(
                    f"ResultIndexTarget index {target.index} out of bounds "
                    f"(available: 0-{len(matches) - 1})"
                )
                return None

            match = matches[target.index]
            # Convert FIND match coordinates to absolute screen coordinates
            screen_point = await self._match_to_screen_point(
                self.context.last_action_result, match
            )
            location = (screen_point.x, screen_point.y)
            logger.debug(
                f"Using match[{target.index}]: raw=({match.x}, {match.y}), "
                f"screen={location} (via CoordinateService)"
            )
            return location

        elif isinstance(target, AllResultsTarget):
            logger.debug("Target is AllResultsTarget")
            # AllResultsTarget is not supported for single-location actions
            # Return first match location as fallback
            if (
                self.context.last_action_result
                and self.context.last_action_result.matches
            ):
                match = self.context.last_action_result.matches[0]
                # Convert FIND match coordinates to absolute screen coordinates
                screen_point = await self._match_to_screen_point(
                    self.context.last_action_result, match
                )
                location = (screen_point.x, screen_point.y)
                logger.warning(
                    "AllResultsTarget not supported for single-location actions, "
                    f"using first match: raw=({match.x}, {match.y}), "
                    f"screen={location} (via CoordinateService)"
                )
                return location
            else:
                logger.error(
                    "AllResultsTarget requested but no matches in last_action_result"
                )
                return None

        elif isinstance(target, ResultByImageTarget):
            logger.debug(
                f"Target is ResultByImageTarget with image_id={target.image_id}"
            )
            # Find match from specific source image
            if not self.context.last_action_result:
                logger.error(
                    "ResultByImageTarget requested but no last_action_result available"
                )
                return None

            matches = self.context.last_action_result.matches
            if not matches:
                logger.error(
                    "ResultByImageTarget requested but no matches in last_action_result"
                )
                return None

            # Search for match with matching source_image_id in metadata
            for match in matches:
                # Check if match has metadata with source_image_id
                if hasattr(match, "match_object") and hasattr(
                    match.match_object, "metadata"
                ):
                    metadata = match.match_object.metadata
                    # Check both as attribute and dict key for flexibility
                    source_id = getattr(metadata, "source_image_id", None)
                    if source_id is None and hasattr(metadata, "__dict__"):
                        source_id = metadata.__dict__.get("source_image_id")

                    if source_id == target.image_id:
                        # Convert FIND match coordinates to absolute screen coordinates
                        screen_point = await self._match_to_screen_point(
                            self.context.last_action_result, match
                        )
                        location = (screen_point.x, screen_point.y)
                        logger.debug(
                            f"Found match from source image '{target.image_id}': "
                            f"raw=({match.x}, {match.y}), screen={location} "
                            f"(via CoordinateService)"
                        )
                        return location

            logger.error(
                f"ResultByImageTarget: no match found with source_image_id='{target.image_id}'"
            )
            return None

        elif isinstance(
            target,
            (
                ImageTarget,
                StateImageTarget,
                StateRegionTarget,
                StateLocationTarget,
                StateStringTarget,
                TextTarget,
                AccessibilityTarget,
            ),
        ):
            located = await TargetResolver(self.context).wait_for(target)
            if located is None or not located.matches:
                logger.error(f"{target.type} target was not found")
                return None
            screen_point = await self._match_to_screen_point(
                located, located.matches[0]
            )
            return (screen_point.x, screen_point.y)

        elif hasattr(target, "type") and target.type == "currentPosition":
            # CurrentPositionTarget - use current mouse position
            logger.debug("Using current position (pure action)")
            return None

        logger.error(f"Unsupported target type: {type(target)}")
        return None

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

    async def _match_to_screen_point(
        self, result: ActionResult, match: Match
    ) -> ScreenPoint:
        """Convert a match to absolute screen coordinates.

        The coordinate space belongs to the result the match came from:
        - in_screen_coordinates: the match is already an absolute screen point
        - monitor_index set: the match is relative to that monitor
        - otherwise: the match is relative to the virtual desktop

        An accessibility element is where it is now, when its capture can tell.

        Args:
            result: ActionResult that holds the match
            match: Match to convert

        Returns:
            ScreenPoint with absolute screen coordinates

        Raises:
            ValueError: If the result names a monitor that does not exist
            RuntimeError: If the match is an element in a browser page, on no
                monitor, gone, or covered by another window
        """
        point = result.to_screen(match)
        element = first_element(replace(result, matches=(match,)))
        if element is None or not result.in_screen_coordinates:
            logger.debug(
                f"Translated ({match.x}, {match.y}) with "
                f"monitor_index={result.monitor_index} to screen {point}"
            )
            return point
        # The mouse would stop at the edge of the desktop and click there
        monitor_at = CoordinateService.get_instance().get_monitor_at_point
        if monitor_at(point.x, point.y) is not None:
            if self.context.accessibility is not None:
                now = await self.context.accessibility.point(element)
                if now is not None:
                    point = ScreenPoint(*now)
        if monitor_at(point.x, point.y) is None:
            raise RuntimeError(
                f"The element at ({point.x}, {point.y}) is on no monitor; "
                "its window may be minimized"
            )
        return point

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

        logger.debug(f"_execute_mouse_move() called for action {action.id}")
        logger.debug(f"Target config: {typed_config.target}")
        logger.debug(f"Target type: {type(typed_config.target).__name__}")

        try:
            logger.debug("About to call _get_target_location()")
            location = await self._get_target_location(typed_config.target)
            logger.debug(f"_get_target_location() returned: {location}")
        except Exception as e:
            logger.debug(
                f"EXCEPTION in _get_target_location(): {type(e).__name__}: {e}"
            )
            import traceback

            logger.debug(f"Traceback: {traceback.format_exc()}")
            raise

        if not location:
            raise TargetNotFoundError(typed_config.target)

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
            location = await self._get_target_location(typed_config.target)
            if location is None and self._names_a_place(typed_config.target):
                raise TargetNotFoundError(typed_config.target)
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
                location = await self._get_target_location(typed_config.target)
            except Exception:
                # Never leave the button held down
                self.context.mouse.up(button=button)
                raise
            if location is None and self._names_a_place(typed_config.target):
                self._release(button)
                # Not raised, which would say that nothing was done
                error = TargetNotFoundError(typed_config.target)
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
            location = await self._get_target_location(typed_config.target)
            if location:
                # Move to location before scrolling
                self.context.pointed_at = None
                self._move(location)
            elif self._names_a_place(typed_config.target):
                raise TargetNotFoundError(typed_config.target)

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

        This is a COMBINED action that orchestrates pure actions. With the
        maxMatchesToActOn of its target it clicks that many matches, the best first.

        Args:
            action: Action model
            typed_config: Validated ClickActionConfig

        Returns:
            True if successful
        """
        several = await self._several_results(typed_config.target)
        for result in [None] if several is None else several:
            await self._click_once(action, typed_config, result)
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
            element = await self.element_result(target)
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
            screen_point = await self._match_to_screen_point(result, result.matches[0])
            location = (screen_point.x, screen_point.y)
        elif typed_config.target and typed_config.target.type != "currentPosition":
            logger.debug(f"Getting target location for: {typed_config.target}")
            location = await self._get_target_location(typed_config.target)
            logger.debug(f"Got location: {location}")
            if not location:
                raise TargetNotFoundError(typed_config.target)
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
        start = await self._get_target_location(typed_config.source)
        if not start:
            raise TargetNotFoundError(typed_config.source)

        # Get destination - can be TargetConfig, Coordinates, or Region
        destination = typed_config.destination
        end: tuple[int, int] | None
        if isinstance(destination, Coordinates):
            end = (destination.x, destination.y)
        elif isinstance(destination, Region):
            end = (
                destination.x + destination.width // 2,
                destination.y + destination.height // 2,
            )
        else:
            end = await self._get_target_location(destination)

        if not end:
            raise TargetNotFoundError(typed_config.destination)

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

        With the maxMatchesToActOn of its target it highlights that many matches.

        Args:
            action: Action model
            typed_config: Validated HighlightActionConfig

        Returns:
            True if successful
        """
        from .highlight_overlay import HighlightOverlay

        several = await self._several_results(typed_config.target)
        locations: list[tuple[int, int]] = []
        for result in several or []:
            point = await self._match_to_screen_point(result, result.matches[0])
            locations.append((point.x, point.y))
        if several is None:
            location = await self._get_target_location(typed_config.target)
            if not location:
                raise TargetNotFoundError(typed_config.target)
            locations = [location]

        # Extract configuration with defaults
        duration = typed_config.duration or 2000  # Default 2 seconds
        color = typed_config.color or "#FF0000"  # Default red
        thickness = typed_config.thickness or 3  # Default 3px
        style = typed_config.style or "box"  # Default box style

        for x, y in locations:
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
        return True
