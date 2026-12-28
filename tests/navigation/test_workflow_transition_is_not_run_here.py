"""A transition that only names its workflows does not report that it ran them."""

from qontinui.model.transition.enhanced_joint_table import StateTransitionsJointTable
from qontinui.model.transition.enhanced_state_transition import (
    TaskSequenceStateTransition,
    TransitionContext,
)
from qontinui.navigation.transition_executor import TransitionExecutor
from qontinui.state_management.enhanced_active_state_set import EnhancedActiveStateSet


def _transition() -> TaskSequenceStateTransition:
    return TaskSequenceStateTransition(
        name="open settings", activate={2}, exit={1}, workflow_ids=["wf-open"]
    )


def test_execute_fails_and_names_the_workflows():
    transition = _transition()

    result = transition.execute(
        TransitionContext(current_states={1}, target_states={2}, exit_states={1})
    )

    assert not result.successful
    assert "wf-open" in result.errors[0]
    assert result.activated_states == set()
    assert result.deactivated_states == set()
    assert (transition.times_successful, transition.times_failed) == (0, 1)


def test_the_executor_leaves_the_active_states_alone():
    active = EnhancedActiveStateSet()
    active.add_state(1)
    executor = TransitionExecutor(
        joint_table=StateTransitionsJointTable(), active_states=active
    )

    result = executor.execute_transition(_transition())

    assert not result.successful
    assert active.get_active_states() == {1}


def test_without_an_active_state_it_is_refused_and_no_failure():
    transition = _transition()

    result = transition.execute(
        TransitionContext(current_states=set(), target_states={2}, exit_states={1})
    )

    assert (result.successful, result.refused) == (False, True)
    assert result.errors == ["Transition 'open settings' has no active state to leave from"]
    assert (transition.times_successful, transition.times_failed) == (0, 0)
