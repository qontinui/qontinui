"""State registration service - ported from Qontinui framework.

Handles registration of states with the state management system.
"""

import logging

from ..model.state.state import State
from ..model.state.state_service import StateService

logger = logging.getLogger(__name__)


class StateRegistrationService:
    """Service for registering states discovered through annotations.

    Port of StateRegistrationService from Qontinui framework.

    This service handles the registration of states with the StateService,
    ensuring that:
    - States are properly validated before registration
    - Duplicate states are not registered
    - A state that is refused raises an error
    - State counts are accurately tracked
    """

    def __init__(self, state_service: StateService) -> None:
        """Initialize the registration service.

        Args:
            state_service: Service for state management
        """
        self.state_service = state_service
        self._registered_states: set[str] = set()

    def register_state(self, state: State) -> None:
        """Register a state with the state service.

        Args:
            state: State to register

        Raises:
            ValueError: If the state has no name, or one that is registered already
        """
        if not state.name:
            raise ValueError("A state without a name cannot be registered")
        if state.name in self._registered_states:
            raise ValueError(f"A state named '{state.name}' is already registered")
        self._warn_without_components(state)

        self.state_service.add_state(state)
        self._registered_states.add(state.name)
        logger.info(f"Successfully registered state: {state.name}")

    def _warn_without_components(self, state: State) -> None:
        """Warn of a state that nothing can identify. It is allowed.

        Args:
            state: State to check
        """
        # Check for at least one component
        has_components = False

        if hasattr(state, "state_images") and state.state_images:
            has_components = True
        elif hasattr(state, "state_strings") and state.state_strings:
            has_components = True
        elif hasattr(state, "state_objects") and state.state_objects:
            has_components = True

        if not has_components:
            logger.warning(f"State '{state.name}' has no components")

    def get_registered_state_count(self) -> int:
        """Get the number of registered states.

        Returns:
            Number of successfully registered states
        """
        return len(self._registered_states)

    def is_registered(self, state_name: str) -> bool:
        """Check if a state is registered.

        Args:
            state_name: Name of the state

        Returns:
            True if registered, False otherwise
        """
        return state_name in self._registered_states

    def clear_registrations(self) -> None:
        """Clear all registration records.

        This doesn't remove states from StateService,
        just clears the registration tracking.
        """
        self._registered_states.clear()
        logger.info("Cleared all state registrations")
