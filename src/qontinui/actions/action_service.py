"""ActionService - manages the registry of available actions.

This service maintains a registry of action implementations and provides
the correct action for a given configuration.

MIGRATION NOTE: All find operations now use FindAction internally.
"""

import logging

from .action_config import ActionConfig
from .action_interface import ActionInterface
from .basic.click.click import Click

# Import action options
from .basic.click.click_options import ClickOptions

# Import basic actions
from .basic.find.find import Find

# Import find options
from .basic.find.pattern_find_options import PatternFindOptions
from .basic.mouse.mouse_move_options import MouseMoveOptions
from .basic.mouse.move_mouse import MoveMouse
from .basic.type.type_options import TypeOptions
from .basic.type.type_text import TypeText

# Import composite actions
from .composite.drag import Drag, DragOptions

logger = logging.getLogger(__name__)


class ActionService:
    """Service for managing action registry and instantiation.

    Port of Brobot's ActionService class.

    This service maintains a registry mapping ActionConfig types to their
    corresponding ActionInterface implementations. When the Action class
    needs to execute an action, it uses this service to get the appropriate
    implementation based on the configuration type.

    The registry ensures that:
    - Each config type maps to exactly one action implementation
    - Actions are properly instantiated with dependencies
    - Unknown config types are handled gracefully
    """

    def __init__(self) -> None:
        """Initialize the action service with default registry."""
        self._registry: dict[type[ActionConfig], type[ActionInterface]] = {}
        self._action_instances: dict[type[ActionInterface], ActionInterface] = {}
        self._register_default_actions()
        logger.debug("ActionService initialized with default actions")

    def _register_default_actions(self) -> None:
        """Register all default action mappings."""
        # Register find actions
        self.register(PatternFindOptions, Find)

        # Register basic actions
        self.register(ClickOptions, Click)
        self.register(MouseMoveOptions, MoveMouse)
        self.register(TypeOptions, TypeText)

        # Register composite actions
        self.register(DragOptions, Drag)

    def register(
        self, config_type: type[ActionConfig], action_type: type[ActionInterface]
    ) -> None:
        """Register an action mapping.

        Args:
            config_type: The configuration class type
            action_type: The action implementation class type
        """
        self._registry[config_type] = action_type
        logger.debug(f"Registered {action_type.__name__} for {config_type.__name__}")

    def get_action(self, action_config: ActionConfig) -> ActionInterface | None:
        """Get the action implementation for a configuration.

        This method looks up the appropriate action implementation based on
        the configuration type and returns an instance of it.

        Args:
            action_config: The action configuration

        Returns:
            The action implementation instance, or None if not found
        """
        config_type = type(action_config)

        # Look up the action type in registry
        action_type = self._registry.get(config_type)
        if not action_type:
            logger.warning(
                f"No action registered for config type: {config_type.__name__}"
            )
            return None

        # Get or create action instance
        if action_type not in self._action_instances:
            try:
                self._action_instances[action_type] = action_type()
            except Exception as e:
                logger.error(f"Failed to create action instance: {e}")
                return None

        return self._action_instances[action_type]

    def get_registered_types(self) -> dict[type[ActionConfig], type[ActionInterface]]:
        """Get all registered action mappings.

        Returns:
            Dictionary of config type to action type mappings
        """
        return self._registry.copy()

    def is_registered(self, config_type: type[ActionConfig]) -> bool:
        """Check if a config type is registered.

        Args:
            config_type: The configuration class type

        Returns:
            True if registered, False otherwise
        """
        return config_type in self._registry

    def clear_instances(self) -> None:
        """Clear cached action instances."""
        self._action_instances.clear()
        logger.debug("Cleared action instance cache")
