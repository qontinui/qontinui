"""State ID resolver - ported from Qontinui framework.

Service for resolving state names to IDs in state transitions.
"""

from ..model.state.state_service import StateService
from ..model.transition.state_transitions import StateTransitions


class StateIdResolver:
    """Service for resolving state names to IDs in state transitions.

    Port of StateIdResolver from Qontinui framework class.

    StateIdResolver handles the critical task of converting state names (used in code
    for readability) to state IDs (used internally for efficient processing). This service
    specifically processes StateTransitions objects to replace human-readable state names
    with their corresponding numeric identifiers.

    Key responsibilities:
    - Convert state names to IDs within StateTransitions objects
    - Add the IDs of the states that each transition names
    - Perform batch conversion during application initialization

    This service is essential for the model-based approach as it bridges the gap between
    human-readable state definitions and machine-efficient state processing, ensuring both
    developer productivity and runtime performance.
    """

    def __init__(self, all_states_in_project_service: StateService) -> None:
        """Initialize StateIdResolver.

        Args:
            all_states_in_project_service: Service for accessing state definitions
        """
        self.all_states_in_project_service = all_states_in_project_service

    def convert_all_state_transitions(self, all_state_transitions: list[StateTransitions]) -> None:
        """Batch convert state names to IDs for all state transitions.

        Processes a collection of StateTransitions objects, converting human-readable
        state names to numeric IDs for efficient runtime processing. This bulk
        operation is typically performed during application initialization after
        all states have been registered.

        Side effects:
        - Modifies StateTransitions objects in-place
        - Sets state IDs based on registered state names
        - Adds IDs to the from_states, activate and exit sets of the transitions

        Args:
            all_state_transitions: List of StateTransitions to process

        Raises:
            ValueError: If a named state is not registered
        """
        for state_transitions in all_state_transitions:
            self.convert_names_to_ids(state_transitions)

    def convert_names_to_ids(self, state_transitions: StateTransitions) -> None:
        """Convert state names to IDs within a single StateTransitions object.

        Performs name-to-ID conversion for both the parent state and all target
        states referenced in its transitions. This enables the framework to use
        efficient numeric comparisons during runtime while allowing developers
        to define states using meaningful names.

        State names must be unique within the project.

        Side effects:
        - Sets state_id if it is None and the parent state is named
        - Adds IDs to the from_states, activate and exit sets of the transitions

        Args:
            state_transitions: The StateTransitions object to process

        Raises:
            ValueError: If a named state is not registered; the message names it
        """
        state_ids = {
            state.name: state.id
            for state in self.all_states_in_project_service.get_all_states()
            if state.id is not None
        }

        name = state_transitions.state_name
        if state_transitions.state_id is None and name is not None:
            if name not in state_ids:
                raise ValueError(f"State '{name}' is not registered")
            state_transitions.state_id = state_ids[name]

        for transition in state_transitions.get_transitions():
            transition.resolve_names(state_ids)
