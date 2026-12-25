"""A state a transition both activates and exits ends up active."""

from qontinui.model.transition.enhanced_joint_table import StateTransitionsJointTable
from qontinui.model.transition.enhanced_state_transition import CodeStateTransition
from qontinui.navigation.transition_executor import TransitionExecutor
from qontinui.state_management.enhanced_active_state_set import EnhancedActiveStateSet
from qontinui.state_management.state_memory import StateMemory


def test_state_listed_to_activate_and_to_exit_stays_active():
    active = EnhancedActiveStateSet()
    memory = StateMemory()
    for state_id in (1, 2):
        active.add_state(state_id)
        memory.add_active_state(state_id)
    executor = TransitionExecutor(
        joint_table=StateTransitionsJointTable(),
        active_states=active,
        state_memory=memory,
    )

    result = executor.execute_transition(CodeStateTransition(activate={2}, exit={1, 2}))

    assert result.successful, result.errors
    assert active.get_active_states() == {2}
    assert memory.active_states == {2}
    assert result.deactivated_states == {1}
