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
    StaysVisible,
    TransitionContext,
)
from qontinui.model.transition.state_transitions import StateTransitions
from qontinui.navigation.transition_executor import TransitionExecutor
from qontinui.state_management.enhanced_active_state_set import EnhancedActiveStateSet
from qontinui.state_management.state_memory import StateMemory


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


class TestSeveralArrivals:
    """One incoming transition of two states that are activated together."""

    def _arrive(self, **arrival):
        runs = []
        contexts = []

        def action(context):
            runs.append("arrive")
            contexts.append((context.current_states, context.target_states))
            return arrival.get("outcome")

        table = StateTransitionsJointTable()
        shared = CodeStateTransition(
            name="arrive", action_with_context=action, condition=arrival.get("condition")
        )
        for state_id in (2, 3):
            table.add_incoming_transition(shared, state_id)
        own = CodeStateTransition(name="own", action=lambda: runs.append("own"))
        table.add_incoming_transition(own, 3)
        go = CodeStateTransition(
            name="go", activate={2, 3}, exit={1}, action=lambda: runs.append("go")
        )
        result, active = _run(go, from_state=1, joint_table=table)
        return result, active, runs, contexts, shared

    def test_it_runs_once_for_both(self):
        result, active, runs, contexts, shared = self._arrive()
        assert result.successful is True
        assert active == {2, 3}
        assert runs == ["go", "arrive", "own"]
        assert contexts == [({2, 3}, {2, 3})]
        assert (shared.times_successful, shared.times_failed) == (1, 0)

    def test_its_failure_counts_for_both(self):
        result, active, runs, _contexts, shared = self._arrive(outcome=False)
        assert active == {1}
        assert runs == ["go", "arrive"]
        assert sorted(result.errors) == [
            f"Incoming transition of state {state_id} failed: "
            "The action of transition 'arrive' returned False"
            for state_id in (2, 3)
        ]
        assert (shared.times_successful, shared.times_failed) == (0, 1)

    def test_a_condition_that_is_not_met_skips_it_and_is_no_failure(self):
        asked = []
        result, active, runs, _contexts, shared = self._arrive(
            condition=lambda: asked.append("ask")
        )
        assert result.successful is True
        assert active == {2, 3}
        assert runs == ["go", "own"]
        assert asked == ["ask"]
        assert (shared.times_successful, shared.times_failed) == (0, 0)

    @pytest.mark.parametrize("error", [TypeError, ValueError, RuntimeError, KeyError])
    def test_a_condition_that_raises_fails_the_whole(self, error):
        def condition():
            raise error("logo")

        result, active, runs, _contexts, shared = self._arrive(condition=condition)
        assert (result.successful, result.refused) == (False, False)
        assert active == {1}
        assert (result.activated_states, result.deactivated_states) == (set(), set())
        assert runs == ["go"]
        assert error.__name__ in result.errors[0]
        assert (shared.times_successful, shared.times_failed) == (0, 1)


class TestCondition:
    """A condition is evaluated once for each execution."""

    def _transition(self, asked, met):
        def condition():
            asked.append("ask")
            return met

        return CodeStateTransition(name="open", activate={2}, exit={1}, condition=condition)

    @pytest.mark.parametrize(("met", "opened"), [(True, True), (False, False)])
    def test_by_the_executor(self, met, opened):
        asked = []
        transition = self._transition(asked, met)

        result, active = _run(transition, from_state=1)

        assert asked == ["ask"]
        assert result.successful is opened
        assert result.errors == (
            [] if opened else ["The condition of transition 'open' is not met"]
        )
        assert active == ({2} if opened else {1})
        assert (transition.times_successful, transition.times_failed) == (int(opened), 0)

    def test_the_whole_is_refused_and_no_error_is_logged(self, caplog):
        with caplog.at_level("WARNING"):
            result, _active = _run(self._transition([], False), from_state=1)
        assert (result.successful, result.refused) == (False, True)
        assert caplog.records == []

    @pytest.mark.parametrize("error", [TypeError, ValueError, RuntimeError, KeyError])
    def test_one_that_raises_is_a_logged_failure(self, error, caplog):
        def condition():
            raise error("logo")

        transition = CodeStateTransition(name="open", activate={2}, condition=condition)
        result, active = _run(transition, from_state=1)

        assert (result.successful, result.refused) == (False, False)
        assert error.__name__ in result.errors[0]
        assert active == {1}
        assert (transition.times_successful, transition.times_failed) == (0, 1)
        assert "Transition 'open' raised an error" in caplog.messages

    def test_a_failed_action_is_not_a_refusal(self):
        transition = CodeStateTransition(name="open", activate={2}, action=lambda: False)
        result, _active = _run(transition, from_state=1)
        assert (result.successful, result.refused) == (False, False)

    @pytest.mark.parametrize(("met", "successes"), [(True, 1), (False, 0)])
    def test_by_a_container(self, met, successes):
        asked = []
        transitions = StateTransitions(transitions=[self._transition(asked, met)])
        context = TransitionContext({1}, {2}, {1})

        assert transitions.execute_all_valid(context) == successes
        assert asked == ["ask"]
        assert transitions.execute_first_valid(context) is met
        assert asked == ["ask", "ask"]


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


def test_an_error_after_the_arrival_takes_everything_back(monkeypatch):
    active, memory = EnhancedActiveStateSet(), StateMemory()
    for number in (1, 3):
        active.add_state(number, blocking=number == 1)
        memory.active_states.add(number)
    active.active_groups["open"] = {1}
    active.hide_state(1)

    def remove(_state_id):
        raise RuntimeError("no memory")

    monkeypatch.setattr(memory, "remove_active_state", remove)
    transition = CodeStateTransition(
        name="open",
        activate={2},
        exit={1},
        stays_visible=StaysVisible.FALSE,
        action=lambda: True,
    )
    executor = TransitionExecutor(
        joint_table=StateTransitionsJointTable(), active_states=active, state_memory=memory
    )

    result = executor.execute_transition(transition)

    assert result.errors == ["Transition execution failed: no memory"]
    assert (result.activated_states, result.deactivated_states) == (set(), set())
    assert active.get_active_states() == memory.active_states == {1, 3}
    assert active.get_hidden_states() == active.get_blocking_states() == {1}
    assert active.get_group_states("open") == {1}
    assert (transition.times_successful, transition.times_failed) == (0, 1)


def test_an_error_after_a_failed_arrival_is_not_a_second_failure(monkeypatch):
    table = StateTransitionsJointTable()
    table.add_incoming_transition(_by_action(False), 2)
    active = EnhancedActiveStateSet()
    active.add_state(1)

    def remove(_state_id):
        raise RuntimeError("no states")

    monkeypatch.setattr(active, "remove_state", remove)
    transition = _by_action(True)

    result = TransitionExecutor(joint_table=table, active_states=active).execute_transition(
        transition
    )

    assert result.errors[-1] == "Transition execution failed: no states"
    assert active.get_active_states() == {1}
    assert (transition.times_successful, transition.times_failed) == (0, 1)
