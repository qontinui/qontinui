"""Transitions name their states with strings, and the history keeps those names."""

from qontinui.healing.context_mapper import build_aria_ui_context
from qontinui.model.state import StateMemory, UnknownState
from qontinui.model.state.state_service import StateService
from qontinui.model.transition import CodeStateTransition


class _Screenshots:
    def get_screenshot(self, state_name):
        return {"login": b"png"}.get(state_name)


def _transition(from_state="login"):
    return CodeStateTransition(from_state=from_state, activate_names={"menu"})


def test_memory_records_a_transition():
    memory = StateMemory()
    memory.record_transition(_transition())
    memory.record_transition(_transition(from_state=None))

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
