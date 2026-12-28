"""Vision/image recognition action executor.

This module provides the VisionActionExecutor for handling image recognition
actions (FIND, VANISH) using template matching with mask support.
"""

import logging
from typing import Any

from ..config import FindActionConfig, VanishActionConfig
from ..config.schema import Action
from ..exceptions import ActionExecutionError
from ..hal.services.accessibility_session import TreeUnsettledError
from ..linked_regions import UnplacedRegionError
from .base import ActionExecutorBase, ActionOutcome, TargetNotFoundError
from .registry import register_executor
from .target_resolver import TargetResolver

logger = logging.getLogger(__name__)


@register_executor
class VisionActionExecutor(ActionExecutorBase):
    """Executor for vision/image recognition actions.

    Handles:
        - FIND: Locate image on screen, store complete ActionResult with all matches
        - VANISH: Wait for image to disappear

    Uses OpenCV template matching with configurable similarity thresholds.
    Results are stored in context.last_action_result for subsequent targeting.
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
            List containing ["FIND", "VANISH"]
        """
        return ["FIND", "VANISH"]

    async def execute(self, action: Action, typed_config: Any) -> bool | ActionOutcome:
        """Execute vision action with validated configuration.

        Args:
            action: Pydantic Action model
            typed_config: Type-specific config (FindActionConfig, VanishActionConfig)

        Returns:
            True if the action succeeded, or how it failed

        Raises:
            ActionExecutionError: If action execution fails critically
        """
        logger.debug(f"Executing vision action: {action.type}")

        if action.type == "FIND":
            return await self._execute_find(action, typed_config)
        elif action.type == "VANISH":
            return await self._execute_vanish(action, typed_config)
        else:
            raise ActionExecutionError(
                action_type=action.type,
                reason=f"Unknown vision action type: {action.type}",
            )

    async def _execute_find(
        self, action: Action, typed_config: FindActionConfig
    ) -> bool | ActionOutcome:
        """Execute FIND action - locate image and store ActionResult.

        Args:
            action: Pydantic Action model
            typed_config: Pre-validated FindActionConfig

        Returns:
            True if the target was found, or a failure that names it
        """

        logger.debug(f"FIND ACTION EXECUTION START: {action.id}")
        logger.debug(f"  Action type: {action.type}")
        logger.debug(f"  Action config type: {type(typed_config)}")
        logger.debug(f"  Target type: {type(typed_config.target)}")
        logger.debug(f"  Target config: {typed_config.target}")

        logger.debug(f"Executing FIND action: {action.id}")

        try:
            logger.debug("STEP 1: Calling target_resolver.resolve()")
            logger.debug(f"  Target resolver type: {type(self.target_resolver)}")
            logger.debug(f"  Target config being passed: {typed_config.target}")

            # Resolve target to ActionResult
            result = await self.target_resolver.resolve(
                typed_config.target,
                wait=True,
                search_options=typed_config.search_options,
            )

            logger.debug("STEP 2: Target resolution completed")
            logger.debug(f"  Result is None: {result is None}")

            if result:
                logger.debug(f"  Result type: {type(result)}")
                logger.debug(f"  Result.success: {result.success}")
                logger.debug(
                    f"  Result.matches count: {len(result.matches) if result.matches else 0}"
                )

                if result.matches:
                    for i, match in enumerate(result.matches):
                        # Not the match: its text can hold the values of variables
                        logger.debug(f"  Match {i}: {match.region}")
                        if hasattr(match, "score"):
                            logger.debug(f"    Score: {match.score}")
                        if hasattr(match, "location"):
                            logger.debug(f"    Location: {match.location}")
            else:
                logger.debug("  Result is None - no matches found")

            if result and result.success:
                logger.debug("STEP 3: SUCCESS - Result has matches")
                logger.info(
                    f"FIND action succeeded: found {len(result.matches)} matches"
                )
                logger.debug("FIND ACTION RETURNING: True")
                return True
            else:
                error = TargetNotFoundError(typed_config.target)
                logger.warning(f"FIND action failed: {error}")
                return ActionOutcome(success=False, error=error, did_nothing=True)

        except Exception as e:
            logger.debug("STEP X: EXCEPTION occurred")
            logger.debug(f"  Exception type: {type(e)}")
            logger.debug(f"  Exception message: {str(e)}")

            error_msg = f"FIND action failed: {e}"
            logger.error(error_msg, exc_info=True)

            logger.debug("  Full traceback:", exc_info=True)

            self._emit_action_failure(action, error_msg)
            logger.debug("FIND ACTION RETURNING: False (exception)")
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

        timeout_seconds = max_wait_time / 1000.0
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
                    self.context.wait(poll_seconds)
                elapsed = (self.context.time.now() - start_time).total_seconds()
                if elapsed >= timeout_seconds:
                    break

            if undecided is not None:
                raise undecided
            error_msg = f"the target is still there after {timeout_seconds}s"
            logger.warning(f"VANISH action failed: {error_msg}")
            self._emit_action_failure(action, error_msg)
            return False

        except Exception as e:
            error_msg = f"VANISH action failed: {e}"
            logger.error(error_msg, exc_info=True)
            self._emit_action_failure(action, error_msg)
            return False
