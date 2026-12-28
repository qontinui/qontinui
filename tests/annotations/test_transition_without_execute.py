"""A transition class with nothing to perform is refused, not registered as a success."""

import pytest

from qontinui.annotations.enhanced_state import state
from qontinui.annotations.state_registry import StateRegistry
from qontinui.annotations.transition_set import transition_set


@state()
class Menu:
    pass


@state()
class Settings:
    pass


@transition_set(from_states=Menu, to_states=Settings)
class NothingToPerform:
    pass


@transition_set(from_states=Menu, to_states=Settings)
class OpenSettings:
    def execute(self) -> bool:
        return True


@pytest.fixture
def registry() -> StateRegistry:
    registry = StateRegistry()
    registry.register_state(Menu)
    registry.register_state(Settings)
    return registry


def _from_menu(registry: StateRegistry) -> list[str]:
    menu = registry.get_state_id("Menu")
    return [t.name for t in registry.joint_table.get_transitions_from(menu)]


def test_a_transition_without_execute_is_refused(registry):
    with pytest.raises(ValueError, match="NothingToPerform.*no execute method"):
        registry.register_transition(NothingToPerform)

    assert "NothingToPerform" not in registry.transitions
    assert _from_menu(registry) == []


def test_a_transition_with_execute_is_registered(registry):
    registry.register_transition(OpenSettings)

    assert _from_menu(registry) == ["OpenSettings"]


def test_a_transition_to_an_unregistered_state_is_refused():
    registry = StateRegistry()
    registry.register_state(Menu)

    with pytest.raises(ValueError, match="'OpenSettings' names Settings.*not a registered"):
        registry.register_transition(OpenSettings)

    assert registry.transitions == {}
    assert _from_menu(registry) == []


def test_another_class_with_the_same_name_is_refused(registry):
    registry.register_transition(OpenSettings)

    @transition_set(from_states=Menu, to_states=Settings, name="OpenSettings")
    class Other:
        def execute(self) -> bool:
            return True

    with pytest.raises(ValueError, match="'OpenSettings' is already registered by .*Other needs"):
        registry.register_transition(Other)
    registry.register_transition(OpenSettings)

    assert registry.transitions == {"OpenSettings": OpenSettings}
    assert _from_menu(registry) == ["OpenSettings"]
