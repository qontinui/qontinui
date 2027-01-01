"""The states reachable in one transition, "go back" included."""

from qontinui.model.state import State
from qontinui.model.state.state_service import StateService
from qontinui.model.transition import CodeStateTransition
from qontinui.model.transition.enhanced_joint_table import StateTransitionsJointTable
from qontinui.state_management.adjacent_states import AdjacentStates
from qontinui.state_management.state_memory import SpecialStateId


def test_previous_stands_for_the_hidden_states():
    dialog = State(id=1, name="Dialog")
    for hidden in (7, 8):
        dialog.add_hidden_state(hidden)
    service = StateService()
    service.add_state(dialog)
    table = StateTransitionsJointTable()
    table.add_transition(
        CodeStateTransition(from_states={1}, activate={5, SpecialStateId.PREVIOUS}), 1
    )

    adjacent = AdjacentStates(service, joint_table=table)

    assert adjacent.get_adjacent_states_from_id(1) == {5, 7, 8}
    assert adjacent.get_adjacent_states_from_id(5) == set()
