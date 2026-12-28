"""Transitions that name their states: executed by name, and given state IDs."""

import pytest

from qontinui.annotations.transition_method import transition
from qontinui.model.state import State
from qontinui.model.state.state_service import StateService
from qontinui.model.transition import (
    CodeStateTransition,
    StateTransitions,
    TaskSequenceStateTransition,
)
from qontinui.model.transition.state_transition_service import StateTransitionService
from qontinui.state_management import StateAutomator, StateIdResolver


class _App:
    def __init__(self, outcome=None):
        self.outcome = outcome
        self.runs = 0

    @transition(from_state="Login", to_state="Menu", activate={"Bar", "Menu"}, priority=30)
    def log_in(self):
        self.runs += 1
        return self.outcome

    @transition(from_state="Login", to_state="Menu", activate={"Bar", "Menu"})
    async def log_in_async(self):
        self.runs += 1
        return self.outcome


def _automator(app):
    automator = StateAutomator(actions=object())
    for name in ("Login", "Menu", "Bar"):
        automator.state_store.register(State(name=name))
    automator.state_store.set_current_state("Login")
    assert automator.collect_and_register_transitions([app]) == 2
    return automator


@pytest.mark.parametrize("name", ["log_in", "log_in_async"])
@pytest.mark.parametrize(("outcome", "taken"), [(None, True), (True, True), (False, False)])
def test_the_automator_executes_a_transition_by_its_name(name, outcome, taken):
    app = _App(outcome)
    automator = _automator(app)

    assert automator.execute_transition(name) is taken

    assert app.runs == 1
    assert automator.get_current_state_name() == ("Menu" if taken else "Login")


def test_the_automator_lists_what_the_decorator_says():
    listed = _automator(_App()).list_available_transitions()
    assert [(t["name"], t["to_state"], t["priority"]) for t in listed] == [
        ("log_in_async", "Menu", 50),
        ("log_in", "Menu", 30),
    ]


def test_the_automator_does_not_report_a_transition_that_only_names_workflows():
    automator = _automator(_App())
    automator.state_store.add_transition(
        "Login", "Menu", TaskSequenceStateTransition(name="wf", to_state="Menu")
    )
    assert automator.execute_transition("wf") is False
    assert automator.get_current_state_name() == "Login"


@pytest.mark.parametrize(("outcome", "successful"), [(None, True), (False, False)])
def test_the_service_executes_and_records_once(outcome, successful):
    one = CodeStateTransition(
        name="open", from_state="Login", activate_names={"Bar", "Menu"}, action=lambda: outcome
    )
    service = StateTransitionService()
    service.register_transition(one)

    assert service.execute_transition("Login", "Menu") is successful

    [record] = service.get_history()
    assert record.success is successful
    assert record.error == (
        None if successful else "The action of transition 'open' returned False"
    )
    assert one.times_successful + one.times_failed == 1
    assert sorted(service.get_transition_graph()["Login"]) == ["Bar", "Menu"]
    assert service.find_path("Login", "Menu") == ["Login", "Menu"]


def test_the_service_prefers_the_highest_priority():
    runs = []
    service = StateTransitionService()
    for name, target, priority in (
        ("low", "Menu", 1),
        ("high", "Menu", 5),
        ("later", "Menu", 5),
        ("elsewhere", "Bar", 9),
    ):
        service.register_transition(
            CodeStateTransition(
                name=name,
                from_state="Login",
                to_state=target,
                priority=priority,
                action=lambda name=name: runs.append(name),
            )
        )

    assert service.get_transition("Login", "Menu").name == "high"
    assert service.execute_transition("Login", "Menu") is True
    assert runs == ["high"]
    assert service.get_transition("Login", "Nowhere") is None


class TestResolver:
    @pytest.fixture
    def service(self):
        service = StateService()
        for name in ("Login", "Menu"):
            service.add_state(State(name=name))
        return service

    def test_names_get_their_ids(self, service):
        one = CodeStateTransition(from_state="Login", activate_names={"Menu"}, exit_names={"Login"})
        transitions = StateTransitions(state_name="Login", transitions=[one])
        assert one.has_unresolved_names

        StateIdResolver(service).convert_names_to_ids(transitions)

        assert transitions.state_id == 1
        assert (one.from_states, one.activate, one.exit) == ({1}, {2}, {1})
        assert not one.has_unresolved_names

    def test_unknown_names_are_refused(self, service):
        one = CodeStateTransition(name="open", activate_names={"Menu", "Setings"})
        transitions = StateTransitions(state_name="Login", transitions=[one])

        with pytest.raises(ValueError, match="'open' names unknown states: Setings$"):
            StateIdResolver(service).convert_names_to_ids(transitions)

        assert one.activate == set()
