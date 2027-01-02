"""Find State action executor.

This module provides the FindStateExecutor for checking which states
are currently active on screen by finding their associated images.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from ..config import FindStateActionConfig
from ..config.schema import Action
from ..exceptions import ActionExecutionError
from ..navigation_visibility import (
    ImageSearch,
    VisualSearchError,
    config_image_searches,
    find_visible_states,
)
from .base import ActionExecutorBase
from .registry import register_executor
from .search_options import options_without_effect

if TYPE_CHECKING:
    from ..json_executor.config_parser import State

logger = logging.getLogger(__name__)


def _linked_searches(
    state_map: Mapping[str, State], state_image_id: str
) -> list[ImageSearch] | None:
    """What to search for on behalf of a configured StateImage that a search region
    is linked to, in whichever state it is. None if there is none with this ID."""
    for state in state_map.values():
        for state_image in state.identifying_images:
            if state_image.id == state_image_id:
                return config_image_searches(
                    f"image '{state_image.name}'",
                    state_image,
                    owner_state_name=state.name,
                )
    return None


@register_executor
class FindStateExecutor(ActionExecutorBase):
    """Executor for FIND_STATE action.

    Checks which states are currently active on screen by searching for
    images associated with each state, with the same search navigation uses. A
    search that fails for a state not otherwise found fails the action.

    This action is useful for:
    - Detecting current application state before navigation
    - Verifying state after transitions
    - Implementing conditional logic based on active states

    Example:
        >>> context = ExecutionContext(...)
        >>> executor = FindStateExecutor(context)
        >>> action = Action(type="FIND_STATE", config={"stateIds": ["state1", "state2"]})
        >>> config = FindStateActionConfig(state_ids=["state1", "state2"])
        >>> executor.execute(action, config)
        True  # Returns True if at least one state is active
    """

    def get_supported_action_types(self) -> list[str]:
        """Get list of action types this executor handles.

        Returns:
            List containing ["FIND_STATE"]
        """
        return ["FIND_STATE"]

    async def execute(self, action: Action, typed_config: Any) -> bool:
        """Execute FIND_STATE action.

        Args:
            action: Pydantic Action model
            typed_config: Pre-validated FindStateActionConfig

        Returns:
            bool: True if at least one state is active, False if none found

        Raises:
            ActionExecutionError: If execution fails critically
        """
        config: FindStateActionConfig = typed_config
        logger.debug(f"Executing FIND_STATE action: {action.id}")

        state_ids = config.state_ids
        logger.debug(f"Checking {len(state_ids)} state(s) for visibility")

        if not state_ids:
            raise ActionExecutionError(
                action_type="FIND_STATE",
                reason="stateIds is required and must not be empty",
                action_id=action.id,
            )

        # Get state_map from context.config
        state_map = getattr(self.context.config, "state_map", None)
        if not state_map:
            logger.warning("No state_map available in context.config")
            # Fall back to looking up images directly from registry if available
            # This allows the action to work even without full state model
            return self._execute_without_state_map(action, config)

        if ignored := options_without_effect(config.search_options, "state"):
            self.context.warn_once(f"FIND_STATE '{action.id}': {ignored}")

        searches: dict[str, list[ImageSearch]] = {}
        for state_id in state_ids:
            state = state_map.get(state_id)
            if not state:
                logger.warning(f"State '{state_id}' not found in state_map")
                continue

            # As in navigation: a shared image does not identify a state that
            # has images of its own
            images = state.identifying_images
            images = [i for i in images if not i.shared] or images
            searches[state_id] = [
                search
                for state_image in images
                for search in config_image_searches(
                    f"state '{state.name}' image '{state_image.name}'",
                    state_image,
                    owner_state_name=state.name,
                )
            ]

        try:
            visibility = await find_visible_states(
                searches,
                monitor_index=getattr(self.context, "monitor_index", None),
                search_options=config.search_options,
                recognition=getattr(self.context.config, "recognition_settings", None),
                linked_searches=partial(_linked_searches, state_map),
            )
            visibility.require_decided(searches)
        except VisualSearchError as e:
            self._emit_action_failure(action, str(e), {"state_ids": state_ids})
            raise ActionExecutionError(
                action_type="FIND_STATE", reason=str(e), action_id=action.id
            ) from e

        if not visibility.patterns_searched:
            logger.warning("No images found for any of the specified states")
            self._emit_action_failure(
                action,
                "No images found for specified states",
                {"state_ids": state_ids},
            )
            return False

        active_states = [sid for sid in searches if sid in visibility.found]
        # A state that was found is a match of the run, as min_matches counts them
        self.context.matches_found += len(active_states)

        # Store result
        if config.output_variable:
            self.context.variable_context.set(config.output_variable, active_states)

        details = {
            "active_states": active_states,
            "checked_states": state_ids,
            "images_searched": visibility.patterns_searched,
        }
        if active_states:
            self._emit_action_success(action, details)
        else:
            reason = f"none of these states is on screen: {', '.join(state_ids)}"
            self._emit_action_failure(action, reason, details)

        logger.info(
            f"FIND_STATE complete: {len(active_states)}/{len(state_ids)} states active"
        )

        return len(active_states) > 0

    def _execute_without_state_map(
        self, action: Action, config: FindStateActionConfig
    ) -> bool:
        """Execute FIND_STATE when state_map is not available.

        Falls back to searching for images registered under the state IDs.

        Args:
            action: The action being executed
            config: Action configuration

        Returns:
            bool: True if at least one state has visible images
        """
        logger.debug("Executing FIND_STATE without state_map (fallback mode)")

        # In fallback mode, we can't determine images from state model
        # This is a limitation - the action requires proper state configuration
        self._emit_action_failure(
            action,
            "FIND_STATE requires state configuration to be loaded",
            {"state_ids": config.state_ids},
        )
        return False
