"""A transition is taken only while the conditions that it names hold."""

import pytest

from qontinui.state_management import QontinuiStateManager, State, Transition
from qontinui.state_management.models import TransitionType


def _to_home(*conditions: str) -> Transition:
    return Transition("login", "home", TransitionType.CLICK, conditions=list(conditions))


@pytest.fixture(params=[False, True], ids=["flat", "hierarchical"])
def manager(request) -> QontinuiStateManager:
    manager = QontinuiStateManager(use_hierarchical=request.param)
    for name in ("login", "home"):
        manager.add_state(State(name=name, elements=[]))
    manager.machine.set_state("login")
    return manager


def test_a_transition_with_a_false_condition_is_not_taken(manager):
    manager.register_condition("signed_in", lambda event: False)
    manager.add_transition(_to_home("signed_in"))

    manager.trigger("login_to_home")

    assert manager.state == "login"
    assert manager.active_states == set()


@pytest.mark.parametrize("met", [True, 1, "yes"])
def test_a_transition_with_a_true_condition_is_taken(manager, met):
    manager.register_condition("signed_in", lambda event: met)
    manager.add_transition(_to_home("signed_in"))

    manager.trigger("login_to_home")

    assert manager.state == "home"


def test_every_condition_must_hold(manager):
    manager.register_condition("signed_in", lambda event: True)
    manager.register_condition("online", lambda event: False)
    manager.add_transition(_to_home("signed_in", "online"))

    manager.trigger("login_to_home")

    assert manager.state == "login"


def test_a_condition_is_evaluated_each_time_and_receives_the_event(manager):
    users = []
    manager.register_condition("signed_in", lambda event: event.kwargs["user"] in users)
    manager.add_transition(_to_home("signed_in"))

    manager.trigger("login_to_home", user="ann")
    assert manager.state == "login"

    users.append("ann")
    manager.trigger("login_to_home", user="ann")
    assert manager.state == "home"


def test_an_async_condition_is_run(manager):
    async def signed_in(event):
        return False

    manager.register_condition("signed_in", signed_in)
    manager.add_transition(_to_home("signed_in"))

    manager.trigger("login_to_home")

    assert manager.state == "login"


def test_an_unknown_condition_is_refused_by_name(manager):
    manager.register_condition("signed_in", lambda event: True)

    with pytest.raises(ValueError, match="'login' -> 'home'.*: 'sigend_in'"):
        manager.add_transition(_to_home("signed_in", "sigend_in"))

    assert manager.get_state("login").transitions == []
    assert manager.machine.get_transitions("login_to_home") == []


def test_a_state_that_brings_an_unknown_condition_is_not_added(manager):
    settings = State(
        name="settings",
        elements=[],
        transitions=[Transition("settings", "home", TransitionType.CLICK, conditions=["saved"])],
    )

    with pytest.raises(ValueError, match="'saved'"):
        manager.add_state(settings)

    assert manager.get_state("settings") is None


def test_a_state_brings_its_transitions_once(manager):
    manager.register_condition("saved", lambda event: True)
    to_home = Transition("settings", "home", TransitionType.CLICK, conditions=["saved"])
    manager.add_state(State(name="settings", elements=[], transitions=[to_home]))

    assert manager.get_state("settings").transitions == [to_home]
    manager.machine.set_state("settings")
    manager.trigger("settings_to_home")
    assert manager.state == "home"
