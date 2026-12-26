"""Transitions name their states with strings, and the history keeps those names."""

from qontinui.healing.context_mapper import build_aria_ui_context
from qontinui.model.state import StateMemory, UnknownState
from qontinui.model.state.state_service import StateService
from qontinui.navigation.transition.code_state_transition import CodeStateTransition


class _Transition(CodeStateTransition):
    """A transition that knows where it starts; code transitions leave that open."""

    from_state = "login"


class _Screenshots:
    def get_screenshot(self, state_name):
        return {"login": b"png"}.get(state_name)


def _transition(cls=_Transition):
    transition = cls()
    transition.activate_names = {"menu"}
    return transition


def test_memory_records_a_transition():
    memory = StateMemory()
    memory.record_transition(_transition())
    memory.record_transition(_transition(CodeStateTransition))

    assert memory.get_transition_count("login", "menu") == 1
    record = memory._transition_history[-1]
    assert (record.from_state, record.to_state) == (None, "menu")
    assert record.transition_type == "code"


def test_healing_context_describes_recorded_transitions():
    memory = StateMemory()
    memory.record_transition(_transition())

    assert build_aria_ui_context(memory, _Screenshots()) == [
        (b"png", "Transitioned from 'login' to 'menu' via code")
    ]


def test_unknown_state_registers_with_the_service():
    service = StateService()
    unknown = UnknownState(service)
    assert service.get_state_by_name("unknown") is unknown.state
