"""The states reachable in one transition, "go back" included."""

from types import SimpleNamespace

from qontinui.state_management.adjacent_states import AdjacentStates
from qontinui.state_management.state_memory import SpecialStateId


def test_previous_stands_for_the_hidden_states():
    transition = SimpleNamespace(get_activate=lambda: {5, SpecialStateId.PREVIOUS})
    transitions = SimpleNamespace(get_transitions=lambda: [transition])
    adjacent = AdjacentStates(
        all_states_in_project_service=SimpleNamespace(
            get_state=lambda _id: SimpleNamespace(hidden_state_ids={7, 8})
        ),
        state_transitions_in_project_service=SimpleNamespace(
            get_transitions=lambda _id: transitions
        ),
    )

    assert adjacent.get_adjacent_states_from_id(1) == {5, 7, 8}
