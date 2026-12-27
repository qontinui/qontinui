"""A transition whose action returns False has failed and changes no state."""

import numpy as np
import pytest

from qontinui.annotations.enhanced_state import state
from qontinui.annotations.state_registry import StateRegistry
from qontinui.annotations.transition_set import transition_set
from qontinui.model.transition.enhanced_joint_table import StateTransitionsJointTable
from qontinui.model.transition.enhanced_state_transition import (
    CodeStateTransition,
    TransitionContext,
)
from qontinui.navigation.transition_executor import TransitionExecutor
from qontinui.state_management.enhanced_active_state_set import EnhancedActiveStateSet


@state()
class Menu:
    pass


@state()
class Settings:
    pass


@transition_set(from_states=Menu, to_states=Settings, exit_all=True)
class OpenSettings:
    outcome: bool | None = True

    def execute(self) -> bool | None:
        return self.outcome


def _run(transition, from_state):
    active = EnhancedActiveStateSet()
    active.add_state(from_state)
    executor = TransitionExecutor(
        joint_table=StateTransitionsJointTable(), active_states=active
    )
    return executor.execute_transition(transition), active.get_active_states()


def _by_action(outcome):
    return CodeStateTransition(
        name="open", activate={2}, exit={1}, action=lambda: outcome
    )


def _by_action_with_context(outcome):
    return CodeStateTransition(
        name="open", activate={2}, exit={1}, action_with_context=lambda _context: outcome
    )


@pytest.mark.parametrize("make", [_by_action, _by_action_with_context])
class TestAction:
    @pytest.mark.parametrize("outcome", [False, np.False_])
    def test_false_is_a_failure(self, make, outcome):
        transition = make(outcome)
        context = TransitionContext({1}, {2}, {1})

        own = transition.execute(context)
        assert own.successful is False
        assert own.errors == ["The action of transition 'open' returned False"]
        assert (own.activated_states, own.deactivated_states) == (set(), set())
        assert (transition.times_successful, transition.times_failed) == (0, 1)

        result, active = _run(transition, from_state=1)
        assert result.successful is False
        assert result.errors == own.errors
        assert active == {1}

    @pytest.mark.parametrize("outcome", [None, True, np.True_, 0, ""])
    def test_anything_else_is_not(self, make, outcome):
        result, active = _run(make(outcome), from_state=1)
        assert result.successful is True
        assert active == {2}


@pytest.mark.parametrize(("outcome", "opened"), [(False, False), (True, True), (None, True)])
def test_a_registered_class(monkeypatch, outcome, opened):
    monkeypatch.setattr(OpenSettings, "outcome", outcome)
    registry = StateRegistry()
    for one in (Menu, Settings):
        registry.register_state(one)
    registry.register_transition(OpenSettings)
    menu, settings = registry.get_state_id("Menu"), registry.get_state_id("Settings")
    [transition] = registry.joint_table.get_transitions_from(menu)

    result, active = _run(transition, from_state=menu)

    assert result.successful is opened
    assert active == ({settings} if opened else {menu})
