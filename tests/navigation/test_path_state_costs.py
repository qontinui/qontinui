"""The cost of the states on a path counts when ALL_PATHS chooses among the paths."""

from qontinui.model.state import State
from qontinui.model.state.state_service import StateService
from qontinui.model.transition import CodeStateTransition
from qontinui.model.transition.enhanced_joint_table import StateTransitionsJointTable
from qontinui.navigation.hybrid_path_finder import HybridPathFinder, PathStrategy


def test_a_path_around_a_costly_state_is_chosen():
    service = StateService()
    for name in ("Start", "Slow", "Fast", "Goal"):
        service.add_state(State(name=name))
    service.get_state_by_name("Slow").path_score = 50
    table = StateTransitionsJointTable()
    for source, target in ((1, 2), (1, 3), (2, 4), (3, 4)):
        table.add_transition(
            CodeStateTransition(from_states={source}, activate={target}), source
        )

    finder = HybridPathFinder(
        joint_table=table, state_service=service, strategy=PathStrategy.ALL_PATHS
    )
    path = finder.find_path_to_states({1}, {4})

    assert path is not None
    assert 3 in path.states and 2 not in path.states
