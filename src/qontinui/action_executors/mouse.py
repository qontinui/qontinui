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
from typing import Any

from ..actions.action_result import ActionResult
from ..config.schema import (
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
from .base import ActionExecutorBase
from .registry import register_executor
from .target_resolver import TargetResolver, first_monitor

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

    All actions support coordinate, image, state (stateImage, stateRegion,
    stateLocation) and previous-result targets. A target that cannot be located
    fails the action; it never falls back to the current mouse position.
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

    async def execute(self, action: Action, typed_config: Any) -> bool:
        """Execute mouse action with validated configuration.

        Args:
            action: Pydantic Action model
            typed_config: Type-specific validated configuration object

        Returns:
            bool: True if action succeeded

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
        except Exception as e:
            logger.error(f"Error executing {action_type}: {e}")
            raise ActionExecutionError(
                action_type=action_type, reason=f"Failed to execute {action_type}: {e}"
            ) from e

    async def click_target(self, target: TargetConfig) -> bool:
        """Left-click ``target`` once, for an action that needs it focused.

        Args:
            target: Target configuration; currentPosition clicks where the
                mouse already is

        Returns:
            True if clicked, False if the target was not found or the click
            failed
        """
        if target.type == "currentPosition":
            return bool(self.context.mouse.click())
        location = await self._get_target_location(target)
        if location is None:
            return False
        return bool(self.context.mouse.click(*location))

    # Helper methods

    async def _get_target_location(
        self, target: TargetConfig | None
    ) -> tuple[int, int] | None:
        """Get target location from TargetConfig.

        Handles different target types:
        - ImageTarget: Find image on screen
        - CoordinatesTarget: Use specified coordinates
        - RegionTarget: Use center of region
        - CurrentPositionTarget: Return None (use current position)
        - LastFindResultTarget: Use first match from last action result
        - ResultIndexTarget: Use specific match from last action result by index
        - ResultByImageTarget: Use match from specific image in last action result
        - StateImageTarget, StateRegionTarget, StateLocationTarget: Locate through
          TargetResolver, leaving the last action result unchanged
        - TextTarget, StateStringTarget: Not supported by any action yet; logs an
          error and returns None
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
            ResultIndexTarget,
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
        if isinstance(target, ImageTarget):
            # Use find wrapper to locate image
            # Note: ImageTarget now supports multiple image_ids, but for mouse actions
            # we use the first image_id for backward compatibility
            image_ids = target.image_ids
            if not image_ids:
                logger.error("ImageTarget has no image_ids")
                return None

            image_id = image_ids[0]  # Use first image for single target
            similarity = 0.8  # Default similarity

            if target.search_options and target.search_options.similarity is not None:
                similarity = target.search_options.similarity

            logger.debug(f"Finding image {image_id} with similarity {similarity}")

            # Get monitor setting from StateImage registry (if this is a StateImage)
            from .. import registry

            monitor_index: int | None = None
            state_image_meta = registry.get_image_metadata(image_id)
            if state_image_meta and state_image_meta.get("monitors"):
                monitors = state_image_meta.get("monitors")
                monitor_index = first_monitor(monitors)
                logger.debug(f"Using monitor {monitor_index} from StateImage config")
            else:
                # Fall back to context monitor_index if not set from StateImage
                monitor_index = getattr(self.context, "monitor_index", None)
                logger.debug(f"Using monitor {monitor_index} from ExecutionContext")

            image = self.context.config.image_map.get(image_id)
            if image and image.file_path:
                # Use FindAction to locate image on screen
                from ..actions.find import FindAction, FindOptions
                from ..model.element import Pattern

                # Create pattern from image file
                pattern = Pattern.from_file(image.file_path)
                options = FindOptions(
                    similarity=similarity, monitor_index=monitor_index
                )

                # Use FindAction to find the pattern
                find_action = FindAction()
                result = await find_action.find(pattern, options)

                if result.found and result.best_match:
                    # Get raw match coordinates (relative to capture context)
                    match_x = result.best_match.center.x
                    match_y = result.best_match.center.y

                    # Translate to absolute screen coordinates using CoordinateService
                    service = CoordinateService.get_instance()
                    screen_point = service.to_screen(match_x, match_y, monitor_index)
                    logger.debug(
                        f"ImageTarget: Translated ({match_x}, {match_y}) with "
                        f"monitor_index={monitor_index} to screen ({screen_point.x}, {screen_point.y})"
                    )

                    return (screen_point.x, screen_point.y)
                else:
                    logger.warning(f"Image {image_id} not found on screen")
                    return None
            else:
                if not image:
                    logger.error(f"Image ID not found in image_map: {image_id}")
                else:
                    logger.error(f"Image file_path is None for image: {image_id}")
                return None

        elif isinstance(target, CoordinatesTarget):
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
                        f"self.context.last_action_result.matches: {self.context.last_action_result.matches}"
                    )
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
                screen_point = self._match_to_screen_point(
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
            screen_point = self._match_to_screen_point(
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
                screen_point = self._match_to_screen_point(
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
                        screen_point = self._match_to_screen_point(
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
            target, (StateImageTarget, StateRegionTarget, StateLocationTarget)
        ):
            located = await TargetResolver(self.context).locate(target)
            if located is None or not located.matches:
                logger.error(f"{target.type} target was not found")
                return None
            screen_point = self._match_to_screen_point(located, located.matches[0])
            return (screen_point.x, screen_point.y)

        elif isinstance(target, (TextTarget, StateStringTarget)):
            logger.error(
                f"No action can locate a '{target.type}' target yet; "
                "use an image, region or location target"
            )
            return None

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

    def _match_to_screen_point(self, result: ActionResult, match: Match) -> ScreenPoint:
        """Convert a match to absolute screen coordinates.

        The coordinate space belongs to the result the match came from:
        - in_screen_coordinates: the match is already an absolute screen point
        - monitor_index set: the match is relative to that monitor
        - otherwise: the match is relative to the virtual desktop

        Args:
            result: ActionResult that holds the match
            match: Match to convert

        Returns:
            ScreenPoint with absolute screen coordinates

        Raises:
            ValueError: If the result names a monitor that does not exist
        """
        if result.in_screen_coordinates:
            return ScreenPoint(match.x, match.y)

        service = CoordinateService.get_instance()
        screen_point = service.to_screen(match.x, match.y, result.monitor_index)
        logger.debug(
            f"Translated ({match.x}, {match.y}) with "
            f"monitor_index={result.monitor_index} "
            f"to screen ({screen_point.x}, {screen_point.y})"
        )
        return screen_point

    @staticmethod
    def _targets_first_match(target: TargetConfig | None) -> bool:
        """Whether a click on the target acts on the last result's first match."""
        if target is None or target.type in ("lastFindResult", "allResults"):
            return True
        return target.type == "resultIndex" and target.index == 0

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
            logger.debug("ERROR: Failed to get target location for MOUSE_MOVE")
            logger.error("Failed to get target location for MOUSE_MOVE")
            return False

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
        success = self.context.mouse.move(location[0], location[1], duration_seconds)
        logger.debug(f"context.mouse.move() returned: {success}")

        if success:
            logger.debug(f"SUCCESS: Mouse moved to {location}")
            logger.debug(f"[PURE ACTION] Mouse moved to {location}")
        else:
            logger.debug("FAILED: Mouse move failed")
            logger.error(f"Failed to move mouse to {location}")

        return success  # type: ignore[no-any-return]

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
                logger.error("Failed to get target location for MOUSE_DOWN")
                return False
        elif typed_config.coordinates:
            location = (typed_config.coordinates.x, typed_config.coordinates.y)

        if location:
            logger.info(f"Pressing {button.value} button at {location}")
            success = self.context.mouse.down(location[0], location[1], button)
        else:
            logger.info(f"Pressing {button.value} button at current position")
            success = self.context.mouse.down(button=button)

        if success:
            logger.debug(f"[PURE ACTION] Mouse {button.value} button pressed")
        else:
            logger.error(f"Failed to press {button.value} button")

        return success  # type: ignore[no-any-return]

    async def _execute_mouse_up(
        self, action: Action, typed_config: MouseUpActionConfig
    ) -> bool:
        """Execute MOUSE_UP action (pure) - release mouse button.

        Args:
            action: Action model
            typed_config: Validated MouseUpActionConfig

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
            try:
                location = await self._get_target_location(typed_config.target)
            except Exception:
                # Never leave the button held down
                self.context.mouse.up(button=button)
                raise
            if location is None and self._names_a_place(typed_config.target):
                logger.error(
                    "Failed to get target location for MOUSE_UP; "
                    "releasing at current position"
                )
                self.context.mouse.up(button=button)
                return False
        elif typed_config.coordinates:
            location = (typed_config.coordinates.x, typed_config.coordinates.y)

        if location:
            logger.info(f"Releasing {button.value} button at {location}")
            success = self.context.mouse.up(location[0], location[1], button)
        else:
            logger.info(f"Releasing {button.value} button at current position")
            success = self.context.mouse.up(button=button)

        if success:
            logger.debug(f"[PURE ACTION] Mouse {button.value} button released")
        else:
            logger.error(f"Failed to release {button.value} button")

        return success  # type: ignore[no-any-return]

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

        # Convert direction to scroll amount (positive for up, negative for down)
        scroll_amount = clicks if direction == "up" else -clicks

        # Get optional target location
        location = None
        if typed_config.target:
            location = await self._get_target_location(typed_config.target)
            if location:
                # Move to location before scrolling
                self.context.mouse.move(location[0], location[1], 0.0)
            elif self._names_a_place(typed_config.target):
                logger.error("Failed to get target location for SCROLL")
                return False

        logger.info(f"Scrolling {direction} by {clicks} clicks")
        success = self.context.mouse.scroll(scroll_amount)

        if success:
            logger.debug(f"[PURE ACTION] Scrolled {direction} by {clicks}")
        else:
            logger.error(f"Failed to scroll {direction}")

        return success  # type: ignore[no-any-return]

    # Combined action executors

    async def _execute_click(
        self, action: Action, typed_config: ClickActionConfig
    ) -> bool:
        """Execute CLICK action - combined move + down + up with timing.

        This is a COMBINED action that orchestrates pure actions.

        Args:
            action: Action model
            typed_config: Validated ClickActionConfig

        Returns:
            True if successful
        """
        # DEBUG: Write to file to confirm this method is called

        logger.debug(f"_execute_click() called for action {action.id}")
        logger.debug(f"Target: {typed_config.target}")
        logger.debug(f"Mouse button: {typed_config.mouse_button}")

        logger.info("[COMBINED ACTION: CLICK] Starting click action")
        logger.debug("Starting click action")

        # Try accessibility-pattern click first when the last FIND came from
        # an accessibility backend (metadata contains a 'ref').
        # Only attempt this for left-button single clicks whose target is that
        # FIND's first match: no target, lastFindResult, allResults or
        # resultIndex 0. Any other target names a different place.
        _should_try_a11y = (
            (
                typed_config.mouse_button is None
                or str(typed_config.mouse_button.value).upper() == "LEFT"
            )
            and (typed_config.number_of_clicks or 1) == 1
            and self.context.hal_container is not None
            and self.context.last_action_result is not None
            and self._targets_first_match(typed_config.target)
        )
        if _should_try_a11y:
            import asyncio as _asyncio

            from .accessibility_action import try_accessibility_click

            a11y_result = await try_accessibility_click(
                self.context.last_action_result,
                self.context.hal_container,
            )
            if a11y_result.handled:
                if a11y_result.wait_after_s > 0:
                    await _asyncio.sleep(a11y_result.wait_after_s)
                logger.debug(
                    f"Accessibility click handled: success={a11y_result.success}, "
                    f"wait={a11y_result.wait_after_s}s"
                )
                return a11y_result.success

        # Check if target is None or currentPosition (pure action)
        location = None
        if typed_config.target and typed_config.target.type != "currentPosition":
            logger.debug(f"Getting target location for: {typed_config.target}")
            location = await self._get_target_location(typed_config.target)
            logger.debug(f"Got location: {location}")
            if not location:
                logger.error("Failed to get target location for CLICK")
                logger.debug("ERROR: Failed to get target location - returning False")
                return False
        else:
            logger.debug(
                "No target specified - clicking at current position (pure action)"
            )
            logger.debug("No target - clicking at current position")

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
            self.context.mouse.move(location[0], location[1])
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
            self.context.mouse.down(button=button)
            logger.debug("    - mouse.down returned")
            self.context.time.wait(hold_duration)
            logger.debug("    - hold delay completed")

            # Sub-action: MOUSE_UP
            logger.info(f"[CLICK DEBUG] Calling mouse.up with button={button}")
            logger.debug(f"    - Calling mouse.up(button={button})")
            self.context.mouse.up(button=button)
            logger.debug("    - mouse.up returned")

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
        return True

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
            logger.error("Failed to get start location for DRAG")
            return False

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
            logger.error("Failed to get destination location for DRAG")
            return False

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
        self.context.mouse.move(start[0], start[1], 0.0)

        # Step 2: Press button
        self.context.time.wait(start_delay)
        logger.debug("Step 2: Press left button")
        self.context.mouse.down(button=HALMouseButton.LEFT)

        # Step 3: Move to end position (dragging)
        self.context.time.wait(start_delay)
        logger.debug("Step 3: Move to end (dragging)")
        self.context.mouse.move(end[0], end[1], duration)

        # Step 4: Release button
        self.context.time.wait(end_delay)
        logger.debug("Step 4: Release left button")
        self.context.mouse.up(button=HALMouseButton.LEFT)

        logger.info("[COMBINED ACTION: DRAG] Completed")
        return True

    async def _execute_highlight(
        self, action: Action, typed_config: HighlightActionConfig
    ) -> bool:
        """Execute HIGHLIGHT action - visually highlight a screen region.

        Args:
            action: Action model
            typed_config: Validated HighlightActionConfig

        Returns:
            True if successful
        """
        from .highlight_overlay import HighlightOverlay

        # Get target location
        location = await self._get_target_location(typed_config.target)
        if not location:
            logger.error("Failed to get target location for HIGHLIGHT")
            return False

        # Extract configuration with defaults
        duration = typed_config.duration or 2000  # Default 2 seconds
        color = typed_config.color or "#FF0000"  # Default red
        thickness = typed_config.thickness or 3  # Default 3px
        style = typed_config.style or "box"  # Default box style

        logger.info(
            f"Highlighting at ({location[0]}, {location[1]}) - "
            f"duration={duration}ms, color={color}, thickness={thickness}px, style={style}"
        )

        try:
            # Create and show the highlight overlay
            overlay = HighlightOverlay(
                x=location[0],
                y=location[1],
                duration_ms=duration,
                color=color,
                thickness=thickness,
                style=style,
            )
            overlay.show()

            logger.debug(
                f"[HIGHLIGHT] Displaying {style} at {location} "
                f"with color {color}, thickness {thickness}px for {duration}ms"
            )

            return True

        except Exception as e:
            logger.error(f"Failed to create highlight overlay: {e}")
            return False
