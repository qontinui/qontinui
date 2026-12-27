"""Action class - ported from Qontinui framework.

Entry point for executing GUI automation actions.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from ..model.state.state_image import StateImage

from ..model.element import Location, Region
from .action_config import ActionConfig

logger = logging.getLogger(__name__)
from .action_execution import ActionExecution
from .action_result import ActionResult, ActionResultBuilder
from .action_service import ActionService
from .object_collection import ObjectCollection


class Action:
    """Entry point for executing GUI automation actions in the Qontinui model-based framework.

    Port of Action from Qontinui framework class.

    The Action class serves as the central dispatcher for all GUI operations, implementing
    the Action Model (α) described in the theoretical foundations. It processes
    ActionConfig to determine what operation to perform and delegates execution to the
    appropriate action implementation using the action function f_α.

    Key responsibilities:
    - Parse ActionConfig to identify the requested action type
    - Route execution to Basic or Composite action implementations
    - Manage the action lifecycle and error handling
    - Return comprehensive results via ActionResult objects

    Action types supported:
    - Basic Actions: Atomic operations like Find, Click, Type, Drag
    - Composite Actions: Complex operations that combine multiple basic actions

    This class abstracts the complexity of GUI interaction, allowing automation code to
    focus on what to do rather than how to do it. The model-based approach ensures actions
    are executed in the context of the current State, making them more reliable and robust.
    """

    def __init__(
        self,
        action_execution: ActionExecution | None = None,
        action_service: ActionService | None = None,
    ) -> None:
        """Construct an Action instance with required dependencies.

        ActionExecution handles the lifecycle and ActionService provides the
        registered actions.

        If dependencies are not provided, creates default instances to ensure
        all actions go through proper lifecycle management.

        Args:
            action_execution: Handles action lifecycle, timing, and cross-cutting concerns
            action_service: Provides access to registered action implementations
        """
        # Use provided instances or create defaults
        self.action_execution = action_execution or ActionExecution()
        self.action_service = action_service or ActionService()

    async def perform(
        self, action_config: ActionConfig, *object_collections: ObjectCollection
    ) -> ActionResult:
        """Execute a GUI automation action with the specified configuration and target objects.

        This method uses the ActionConfig approach for type-safe action configuration.

        Args:
            action_config: Configuration specifying the action type and parameters
            object_collections: Target GUI elements to act upon (images, regions, locations, etc.)

        Returns:
            An ActionResult containing all results from the action execution
        """
        return await self.perform_with_description(
            "", action_config, *object_collections
        )

    async def perform_with_description(
        self,
        action_description: str,
        action_config: ActionConfig,
        *object_collections: ObjectCollection,
    ) -> ActionResult:
        """Execute a GUI automation action with a descriptive label using ActionConfig.

        This method uses the ActionConfig approach for type-safe action configuration,
        while still providing human-readable descriptions for debugging and logging.

        Args:
            action_description: Human-readable description of what this action accomplishes
            action_config: Configuration specifying the action type and parameters
            object_collections: Target GUI elements to act upon

        Returns:
            An ActionResult containing all results from the action execution
        """
        # Reset times acted on for all objects
        for obj_coll in object_collections:
            obj_coll.reset_times_acted_on()

        action = self.action_service.get_action(action_config)
        if action is None:
            logger.warning(
                "Not a valid Action for %s", action_config.__class__.__name__
            )
            return _failure(
                f"No action is registered for {action_config.__class__.__name__}"
            )

        # Always use action execution for lifecycle management
        return await self.action_execution.perform(
            action, action_description, action_config, object_collections
        )

    async def find(self, *state_images: StateImage) -> ActionResult:
        """Perform a Find action with default options on the specified images.

        This convenience method simplifies the common case of searching for images
        on screen. The images are automatically wrapped in an ObjectCollection and
        searched using default Find parameters.

        Args:
            state_images: Variable number of StateImage objects to search for

        Returns:
            ActionResult containing found matches
        """
        from .basic.find.pattern_find_options import PatternFindOptionsBuilder
        from .object_collection import ObjectCollectionBuilder

        collection = ObjectCollectionBuilder().with_images(*state_images).build()
        config = PatternFindOptionsBuilder().build()
        return await self.perform(config, collection)

    async def click(self, *targets: StateImage | Region | Location) -> ActionResult:
        """Click on every target: on the best match of a StateImage, at the centre
        of a Region, at a Location.

        Nothing is clicked unless every StateImage was found.

        Args:
            targets: What to click on

        Returns:
            ActionResult with a match for each click, or the reason of the failure
        """
        from ..model.state.state_image import StateImage
        from .basic.click.click_options import ClickOptionsBuilder
        from .object_collection import ObjectCollectionBuilder

        builder = ObjectCollectionBuilder()
        for target in targets:
            if isinstance(target, StateImage):
                found = await self.find(target)
                if not found.matches:
                    reason = found.output_text or "not on the screen"
                    return _failure(f"Could not find {target.name!r}: {reason}")
                best = max(found.matches, key=lambda match: match.similarity)
                point = found.to_screen(best)
                builder.with_locations(Location(point.x, point.y))
            elif isinstance(target, Region):
                builder.with_locations(target.get_center())
            elif isinstance(target, Location):
                builder.with_locations(target)
            else:
                return _failure(f"Cannot click on a {type(target).__name__}")
        return await self.perform(ClickOptionsBuilder().build(), builder.build())

    async def type_text(self, text: str) -> ActionResult:
        """Type the specified text to the window in focus.

        Args:
            text: Text to type

        Returns:
            ActionResult indicating typing success/failure
        """
        from .basic.type.type_options import TypeOptionsBuilder
        from .object_collection import ObjectCollectionBuilder

        collection = ObjectCollectionBuilder().with_strings(text).build()
        return await self.perform(TypeOptionsBuilder().build(), collection)

    def execute(
        self, action_func: Callable[[], Any], target: Any | None = None
    ) -> ActionResult:
        """Execute a primitive action function with lifecycle management.

        Used by primitive actions (mouse, keyboard) to wrap their operations
        with proper lifecycle management, timing, and error handling.

        Args:
            action_func: Callable that performs the actual action and returns
                        either pure.ActionResult or action_result.ActionResult
            target: Optional target information for logging/tracking

        Returns:
            ActionResult from the action function (action_result.ActionResult type)
        """
        # Execute the function
        result = action_func()

        # If it's a pure.ActionResult, convert it to action_result.ActionResult
        if (
            hasattr(result, "success")
            and hasattr(result, "data")
            and not hasattr(result, "match_list")
        ):
            # This is a pure.ActionResult, convert to action_result.ActionResult
            from .result_builder import ActionResultBuilder

            builder = ActionResultBuilder()
            builder.with_success(result.success)
            if hasattr(result, "error") and result.error:
                builder.with_output_text(result.error)
            return builder.build()

        # Already an action_result.ActionResult
        return cast(ActionResult, result)


def _failure(reason: str) -> ActionResult:
    return ActionResultBuilder().with_success(False).with_output_text(reason).build()
