"""A transition whose action returns False has failed and changes no state."""

import asyncio
from functools import partial

import numpy as np
import pytest

from qontinui.annotations.enhanced_state import state
from qontinui.annotations.state_registry import StateRegistry
from qontinui.annotations.transition_set import (
    TransitionType,
    incoming_transition,
    transition_set,
)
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


@state()
class Login:
    pass


@transition_set(from_states=Menu, to_states=Settings, exit_all=True)
class OpenSettings:
    outcome: bool | None = True

    def execute(self) -> bool | None:
        return self.outcome


def _run(transition, from_state, joint_table=None):
    active = EnhancedActiveStateSet()
    active.add_state(from_state)
    executor = TransitionExecutor(
        joint_table=joint_table or StateTransitionsJointTable(), active_states=active
    )
    return executor.execute_transition(transition), active.get_active_states()


def _by_action(outcome):
    return CodeStateTransition(name="open", activate={2}, exit={1}, action=lambda: outcome)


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
        assert (transition.times_successful, transition.times_failed) == (0, 2)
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

    result, active = _open_settings(_registry(OpenSettings))

    assert result.successful is opened
    assert active == ({"Settings"} if opened else {"Menu"})


def _registry(*transitions):
    registry = StateRegistry()
    for one in (Menu, Settings, Login):
        registry.register_state(one)
    for one in transitions:
        registry.register_transition(one)
    return registry


def _open_settings(registry):
    """Take the transition from the menu with the registry's own table."""
    menu = registry.get_state_id("Menu")
    [transition] = registry.joint_table.get_transitions_from(menu)
    result, active = _run(transition, menu, registry.joint_table)
    names = {number: name for name, number in registry.state_ids.items()}
    return result, {names[number] for number in active}


def _recorded(decorate, runs, outcome=None):
    """A transition class that notes each run under its name."""

    name = decorate.keywords["name"]

    class Recorded:
        def execute(self):
            runs.append(name)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    return decorate()(Recorded)


def _outgoing(runs, **options):
    return _recorded(
        partial(
            transition_set,
            from_states=Menu,
            to_states=Settings,
            exit_all=True,
            name="open",
            **options,
        ),
        runs,
    )


def _incoming(runs, outcome=None, name="arrive", **options):
    return _recorded(partial(incoming_transition, Settings, name=name, **options), runs, outcome)


def test_an_outgoing_action_runs_once_with_the_registrys_table():
    runs = []
    registry = _registry(_outgoing(runs))

    result, active = _open_settings(registry)

    assert result.successful is True
    assert active == {"Settings"}
    assert runs == ["open"]
    [transition] = registry.joint_table.get_all_transitions()
    assert (transition.times_successful, transition.times_failed) == (1, 0)


def test_a_bidirectional_action_runs_once():
    runs = []
    _open_settings(_registry(_outgoing(runs, transition_type=TransitionType.BIDIRECTIONAL)))
    assert runs == ["open"]


def test_an_incoming_transition_without_source_states_runs_on_arrival():
    runs = []
    result, active = _open_settings(_registry(_outgoing(runs), _incoming(runs)))

    assert result.successful is True
    assert active == {"Settings"}
    assert runs == ["open", "arrive"]


@pytest.mark.parametrize(
    ("outcome", "message"),
    [(False, "returned False"), (KeyError("logo"), "KeyError: 'logo'")],
)
def test_a_failed_incoming_transition_fails_the_navigation(outcome, message):
    runs = []
    result, active = _open_settings(_registry(_outgoing(runs), _incoming(runs, outcome)))

    assert runs == ["open", "arrive"]
    assert result.successful is False
    [error] = result.errors
    assert message in error
    assert active == {"Menu"}
    assert (result.activated_states, result.deactivated_states) == (set(), set())


def test_one_failed_incoming_transition_of_several_is_enough():
    runs = []
    result, _active = _open_settings(
        _registry(
            _outgoing(runs),
            _incoming(runs, name="first"),
            _incoming(runs, False, name="second"),
            _incoming(runs, name="third"),
        )
    )
    assert result.successful is False
    assert runs == ["open", "first", "second"]


def test_an_incoming_transition_is_only_for_its_source_states():
    runs = []
    registry = _registry(
        _outgoing(runs),
        _incoming(runs, name="from menu", from_states=Menu),
        _incoming(runs, name="from login", from_states=Login),
    )

    _open_settings(registry)

    assert runs == ["open", "from menu"]
    login = registry.get_state_id("Login")
    assert registry.joint_table.get_transitions_from(login) == []


class TestAsync:
    @pytest.mark.parametrize(("outcome", "opened"), [(False, False), (None, True)])
    def test_an_async_action_is_run(self, outcome, opened):
        runs = []

        async def action():
            await asyncio.sleep(0)
            runs.append("open")
            return outcome

        transition = CodeStateTransition(activate={2}, exit={1}, action=action)
        result, active = _run(transition, from_state=1)

        assert runs == ["open"]
        assert result.successful is opened
        assert active == ({2} if opened else {1})

    def test_an_async_action_is_run_inside_a_running_loop(self):
        async def action():
            return False

        async def navigate():
            return _run(CodeStateTransition(activate={2}, action=action), from_state=1)

        result, active = asyncio.run(navigate())
        assert result.successful is False
        assert active == {1}

    def test_an_async_condition_is_run(self):
        async def condition():
            return False

        transition = CodeStateTransition(activate={2}, condition=condition)
        result, active = _run(transition, from_state=1)
        assert result.successful is False
        assert active == {1}


def test_states_known_only_by_name_are_refused():
    transition = CodeStateTransition(name="open", activate_names={"Settings"})
    result, active = _run(transition, from_state=1)
    assert result.successful is False
    assert "'open'" in result.errors[0]
    assert active == {1}
