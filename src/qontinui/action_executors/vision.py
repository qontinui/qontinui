"""Vision/image recognition action executor.

This module provides the VisionActionExecutor for handling image recognition
actions (FIND, FIND_STATE_IMAGE, EXISTS, VANISH) using template matching with mask support.
"""

import logging
from typing import Any

from ..config import (
    ExistsActionConfig,
    FindStateImageActionConfig,
    SearchOptions,
    StateImageTarget,
    VanishActionConfig,
)
from ..config.schema import Action
from ..exceptions import ActionExecutionError
from ..hal.services.accessibility_session import TreeUnsettledError
from ..linked_regions import UnplacedRegionError
from .base import ActionExecutorBase, ActionOutcome
from .registry import register_executor
from .target_resolver import TargetResolver

logger = logging.getLogger(__name__)


@register_executor
class VisionActionExecutor(ActionExecutorBase):
    """Executor for vision/image recognition actions.

    Handles:
        - FIND: Locate image on screen, store complete ActionResult with all matches
        - FIND_STATE_IMAGE: The same for images of one state
        - EXISTS: Look once, and answer whether the target is on screen
        - VANISH: Wait for image to disappear

    Uses OpenCV template matching with configurable similarity thresholds.
    What is found is stored in context.last_action_result for subsequent targeting,
    except by EXISTS.
    """

    def __init__(self, context: Any):
        """Initialize executor with context.

        Args:
            context: Execution context with time, actions, and result storage
        """
        super().__init__(context)

        self.target_resolver = TargetResolver(context)

    def get_supported_action_types(self) -> list[str]:
        """Get list of vision action types this executor handles.

        Returns:
            List containing FIND, FIND_STATE_IMAGE, EXISTS and VANISH
        """
        return ["FIND", "FIND_STATE_IMAGE", "EXISTS", "VANISH"]

    async def execute(self, action: Action, typed_config: Any) -> bool | ActionOutcome:
        """Execute vision action with validated configuration.

        Args:
            action: Pydantic Action model
            typed_config: Type-specific config, such as FindActionConfig

        Returns:
            True if the action succeeded, or how it failed

        Raises:
            ActionExecutionError: If action execution fails critically
        """
        logger.debug(f"Executing vision action: {action.type}")

        if action.type == "FIND":
            return await self._execute_find(
                action, typed_config.target, typed_config.search_options
            )
        elif action.type == "FIND_STATE_IMAGE":
            return await self._execute_find_state_image(action, typed_config)
        elif action.type == "EXISTS":
            return await self._execute_exists(action, typed_config)
        elif action.type == "VANISH":
            return await self._execute_vanish(action, typed_config)
        else:
            raise ActionExecutionError(
                action_type=action.type,
                reason=f"Unknown vision action type: {action.type}",
            )

    async def _execute_find(
        self, action: Action, target: Any, search_options: SearchOptions | None
    ) -> bool | ActionOutcome:
        """Locate a target as FIND does, and store the ActionResult.

        Args:
            action: Pydantic Action model
            target: Target configuration
            search_options: The action's own search options

        Returns:
            True if the target was found, or a failure that names it
        """
        logger.debug(f"Executing {action.type} action: {action.id}, target: {target}")

        try:
            result = await self.target_resolver.resolve(
                target, wait=True, search_options=search_options
            )
        except Exception as e:
            return self._failed(action, e)

        if result is None or not result.success:
            error = self.target_resolver.not_found(target)
            logger.warning(f"{action.type} action failed: {error}")
            return ActionOutcome(success=False, error=error, did_nothing=True)

        for i, match in enumerate(result.matches):
            # Not the match: its text can hold the values of variables
            logger.debug(f"  Match {i}: {match.region}, score {match.score}")
        logger.info(f"{action.type} action succeeded: found {len(result.matches)} matches")
        return True

    async def _execute_find_state_image(
        self, action: Action, typed_config: FindStateImageActionConfig
    ) -> bool | ActionOutcome:
        """Execute FIND_STATE_IMAGE action - a FIND of images of one state.

        Args:
            action: Pydantic Action model
            typed_config: Pre-validated FindStateImageActionConfig

        Returns:
            True if an image was found, or a failure that names them or says that the
            state or an image of it is not configured
        """
        state_id, image_ids = typed_config.state_id, typed_config.image_ids
        states = getattr(self.context.config, "state_map", None) or {}
        state = states.get(state_id)
        if state is None:
            return self._failed(action, ValueError(f"there is no state '{state_id}'"))
        known = {image.id for image in state.identifying_images}
        known |= {p.image_id for i in state.identifying_images for p in i.patterns}
        if unknown := [image_id for image_id in image_ids if image_id not in known]:
            reason = f"state '{state.name}' has no image {', '.join(unknown)}"
            return self._failed(action, ValueError(reason))
        target = StateImageTarget(
            state_id=state_id,
            image_ids=image_ids,
            state_name=state.name,
            search_options=typed_config.search_options,
        )
        return await self._execute_find(action, target, typed_config.search_options)

    async def _execute_exists(
        self, action: Action, typed_config: ExistsActionConfig
    ) -> bool:
        """Execute EXISTS action - look once whether a target is on screen.

        The answer goes into the output variable. As a condition does, the action leaves
        the last action result as it is.

        Args:
            action: Pydantic Action model
            typed_config: Pre-validated ExistsActionConfig

        Returns:
            True with either answer, False if there is none because the search failed
        """
        try:
            result = await self.target_resolver.look_once(typed_config.target)
        except Exception as e:
            return self._failed(action, e)

        exists = result is not None and result.success
        logger.info(f"EXISTS action {action.id}: {exists}")
        if typed_config.output_variable:
            self.context.variable_context.set(typed_config.output_variable, exists)
        self._emit_action_success(action, {"exists": exists})
        return True

    def _failed(self, action: Action, error: Exception) -> bool:
        """Report what kept an action from its answer. Returns False."""
        message = f"{action.type} action failed: {error}"
        logger.error(message, exc_info=error)
        self._emit_action_failure(action, message)
        return False

    async def _execute_vanish(
        self, action: Action, typed_config: VanishActionConfig
    ) -> bool:
        """Execute VANISH action - wait for image to disappear.

        Args:
            action: Pydantic Action model
            typed_config: Pre-validated VanishActionConfig

        Returns:
            bool: True if element vanished within timeout
        """
        logger.debug(f"Executing VANISH action: {action.id}")

        # Get timeout from config
        max_wait_time = typed_config.max_wait_time
        if max_wait_time is None:
            max_wait_time = 30000
        poll_interval = typed_config.poll_interval
        if poll_interval is None:
            poll_interval = 500

        timeout_seconds = self.context.time_allowed(max_wait_time / 1000.0)
        poll_seconds = poll_interval / 1000.0

        logger.debug(
            f"VANISH timeout: {timeout_seconds}s, poll interval: {poll_seconds}s"
        )

        try:
            start_time = self.context.time.now()
            elapsed = 0.0
            undecided: TreeUnsettledError | UnplacedRegionError | None = None

            while True:
                # Check if target still exists
                undecided = None
                try:
                    result = await self.target_resolver.resolve(
                        typed_config.target, vanishing=True
                    )
                except (TreeUnsettledError, UnplacedRegionError) as e:
                    # As while an element collapses or a page loads, or while the
                    # image that a search region is linked to is not on screen
                    undecided = e
                    logger.debug(f"VANISH cannot tell yet: {e}")
                    result = None

                if undecided is None and (result is None or not result.success):
                    logger.info(
                        f"VANISH action succeeded: element vanished after {elapsed:.2f}s"
                    )
                    return True

                # Wait before next poll, unless this was to be the only look
                if timeout_seconds:
                    self.context.wait(self.context.within_action_timeout(poll_seconds))
                elapsed = (self.context.time.now() - start_time).total_seconds()
                if elapsed >= timeout_seconds:
                    break

            if timeout_seconds < max_wait_time / 1000.0:
                self.context.times_cut_short += 1
            if undecided is not None:
                raise undecided
            error_msg = f"the target is still there after {round(timeout_seconds, 3)}s"
            logger.warning(f"VANISH action failed: {error_msg}")
            self._emit_action_failure(action, error_msg)
            return False

        except Exception as e:
            return self._failed(action, e)
