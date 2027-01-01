"""Outgoing and incoming methods of a transition set, sync and async."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from qontinui.annotations import (
    AnnotatedStateBuilder,
    AnnotationProcessor,
    StateComponentExtractor,
    StateRegistrationService,
    incoming_transition,
    outgoing_transition,
    state,
    transition_set,
)
from qontinui.model.state.initial_states import InitialStates
from qontinui.model.state.state_service import StateService
from qontinui.model.transition import TransitionContext
from qontinui.model.transition.state_transition_service import StateTransitionService
from qontinui.model.transition.state_transitions_joint_table import (
    StateTransitionsJointTable,
)

EXAMPLE = Path(__file__).parents[2] / "examples" / "transition_set_example.py"


@state(name="Menu", initial=True)
class MenuState:
    pass


@state(name="Settings")
class SettingsState:
    pass


def _process(*classes, table=None):
    """Process classes as if they were those of one module."""
    table, service = table or StateTransitionsJointTable(), StateService()
    event = _processor(table, service).process_annotations(
        _module(**{one.__name__: one for one in classes})
    )
    return table, service, event


def _module(**classes):
    module = ModuleType("app")
    vars(module).update(classes)
    return module


def _processor(table, service):
    return AnnotationProcessor(
        table,
        service,
        StateTransitionService(),
        InitialStates(),
        AnnotatedStateBuilder(StateComponentExtractor()),
        StateRegistrationService(service),
    )


def _open_settings(go, arrive, required=True):
    """Execute the transition of a set whose methods return what go and arrive do."""

    @transition_set(to_states=SettingsState)
    class ToSettings:
        @outgoing_transition(from_state=MenuState)
        def from_menu(self):
            return go()

        @incoming_transition(required=required)
        def verify(self):
            return arrive()

    table, service, _event = _process(MenuState, SettingsState, ToSettings)
    transition = table.find_transition("Menu", "Settings")
    menu = service.get_state_by_name("Menu").id
    settings = service.get_state_by_name("Settings").id
    assert (transition.from_states, transition.activate) == ({menu}, {settings})
    return transition.execute(TransitionContext({menu}, {settings}, set()))


def _sync(outcome, runs):
    def run():
        runs.append(outcome)
        return outcome

    return run


def _async(outcome, runs):
    async def run():
        runs.append(outcome)
        return outcome

    return run


@pytest.mark.parametrize("kind", [_sync, _async])
@pytest.mark.parametrize(
    ("go", "arrive", "required", "successful", "expected_runs"),
    [
        (True, True, True, True, [True, True]),
        (None, None, True, True, [None, None]),
        (False, True, True, False, [False]),
        (True, False, True, False, [True, False]),
        (True, False, False, True, [True, False]),
    ],
)
def test_only_a_returned_false_fails(kind, go, arrive, required, successful, expected_runs):
    runs = []
    result = _open_settings(kind(go, runs), kind(arrive, runs), required)
    assert result.successful is successful
    assert runs == expected_runs


def test_an_error_is_in_the_result():
    def go():
        raise RuntimeError("no menu")

    result = _open_settings(go, lambda: True)
    assert result.successful is False
    assert "RuntimeError: no menu" in result.errors[0]


def test_the_highest_priority_is_preferred():
    def transitions(priority):
        @transition_set(to_states=SettingsState, name=f"P{priority}")
        class ToSettings:
            @outgoing_transition(from_state=MenuState, priority=priority)
            def go(self): ...

        ToSettings.__name__ = f"P{priority}"
        return ToSettings

    table, _service, _event = _process(
        MenuState, SettingsState, transitions(1), transitions(5), transitions(3)
    )
    assert table.find_transition("Menu", "Settings").name == "P5.go"


def test_a_transition_from_an_unknown_state_is_refused():
    @transition_set(to_states=SettingsState)
    class ToSettings:
        @outgoing_transition(from_state=MenuState)
        def go(self): ...

        @outgoing_transition(from_state=SettingsState)
        def reload(self): ...

    table = StateTransitionsJointTable()
    with pytest.raises(ExceptionGroup) as raised:
        _process(SettingsState, ToSettings, table=table)
    [error] = raised.value.exceptions
    assert str(error) == "Transition 'ToSettings.go' names unknown states: Menu"

    assert table.find_transition("Menu", "Settings") is None
    assert table.get_registered_states() == {"Settings"}
    assert table.find_transition("Settings", "Settings").name == "ToSettings.reload"


def test_a_state_with_the_name_of_another_is_refused():
    @state(name="Menu")
    class OtherMenu:
        pass

    service = StateService()
    processor = _processor(StateTransitionsJointTable(), service)
    with pytest.raises(ExceptionGroup) as raised:
        processor.process_annotations(
            _module(MenuState=MenuState, OtherMenu=OtherMenu, Settings=SettingsState)
        )

    [error] = raised.value.exceptions
    assert str(error) == "A state named 'Menu' is already registered"
    assert error.__notes__[0].endswith("OtherMenu")
    assert {one.name for one in service.get_all_states()} == {"Menu", "Settings"}


@pytest.mark.parametrize("towards", [False, True])
def test_a_transition_of_a_refused_state_is_not_given_to_its_namesake(towards):
    @state(name="Menu")
    class OtherMenu:
        pass

    source, target = (SettingsState, OtherMenu) if towards else (OtherMenu, SettingsState)

    @transition_set(to_states=target)
    class Away:
        @outgoing_transition(from_state=source)
        def go(self): ...

    table = StateTransitionsJointTable()
    processor = _processor(table, StateService())
    states = {"MenuState": MenuState, "OtherMenu": OtherMenu, "Settings": SettingsState}
    with pytest.raises(ExceptionGroup) as raised:
        processor.process_annotations(_module(**states))
    assert len(raised.value.exceptions) == 1

    # Also if only the set is in the module
    for module in (_module(Away=Away), _module(Away=Away, **states)):
        with pytest.raises(ExceptionGroup) as raised:
            processor.process_annotations(module)
        error = str(raised.value.exceptions[-1])
        assert error.startswith("Transition 'Away.go' names states that were not registered: ")
        assert error.endswith("OtherMenu")
    assert table.get_registered_states() == set()


def test_a_state_that_was_never_processed_is_not_taken_for_its_namesake():
    @state(name="Menu")
    class OtherMenu:
        pass

    @transition_set(to_states=SettingsState)
    class Away:
        @outgoing_transition(from_state=OtherMenu)
        def go(self): ...

    table = StateTransitionsJointTable()
    with pytest.raises(ExceptionGroup) as raised:
        _process(MenuState, SettingsState, Away, table=table)

    [error] = raised.value.exceptions
    assert str(error).startswith("Transition 'Away.go' names states that were not registered: ")
    assert table.get_registered_states() == set()


def test_a_state_that_was_processed_before_is_kept():
    service = StateService()
    processor = _processor(StateTransitionsJointTable(), service)
    processor.process_annotations(_module(MenuState=MenuState))
    menu = service.get_state_by_name("Menu")

    event = processor.process_annotations(_module(MenuState=MenuState, Settings=SettingsState))

    assert event.state_count == 1
    assert service.get_state_by_name("Menu") is menu


def test_a_second_processing_registers_only_what_was_refused():
    @transition_set(to_states=SettingsState)
    class ToSettings:
        @outgoing_transition(from_state=MenuState)
        def go(self): ...

        @outgoing_transition(from_state=SettingsState)
        def reload(self): ...

    table = StateTransitionsJointTable()
    processor = _processor(table, StateService())
    with pytest.raises(ExceptionGroup):
        processor.process_annotations(_module(Settings=SettingsState, To=ToSettings))
    everything = _module(Menu=MenuState, Settings=SettingsState, To=ToSettings)

    assert processor.process_annotations(everything).transition_count == 1
    assert processor.process_annotations(everything).transition_count == 0

    registered = {
        name: len(transitions.get_transitions())
        for name, transitions in table.get_all_transitions().items()
    }
    assert registered == {"Menu": 1, "Settings": 1}


def test_classes_that_cannot_be_constructed_are_reported_together():
    @state(name="Broken")
    class BrokenState:
        def __init__(self, action): ...

    @transition_set(to_states=SettingsState)
    class ABroken:
        def __init__(self):
            raise RuntimeError("no display")

    @transition_set(to_states=SettingsState)
    class ToSettings:
        @outgoing_transition(from_state=MenuState)
        def go(self): ...

    table = StateTransitionsJointTable()
    with pytest.raises(ExceptionGroup) as raised:
        _process(MenuState, SettingsState, BrokenState, ABroken, ToSettings, table=table)

    errors = raised.value.exceptions
    assert [type(e) for e in errors] == [TypeError, RuntimeError]
    assert errors[0].__notes__[0].endswith("BrokenState")
    assert errors[1].__notes__[0].endswith("ABroken")
    assert table.find_transition("Menu", "Settings").activate != set()


def test_the_example_runs_its_actions(monkeypatch):
    spec = importlib.util.spec_from_file_location("transition_set_example", EXAMPLE)
    example = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "transition_set_example", example)
    spec.loader.exec_module(example)
    calls = []

    class Action:
        async def click(self, target):
            calls.append(("click", target.name))
            return SimpleNamespace(is_success=True)

        async def find(self, target):
            calls.append(("find", target.name))
            return SimpleNamespace(is_success=target.name != "world_map")

    monkeypatch.setattr(example, "Action", Action)
    decorated = [c for n, c in vars(example).items() if n.endswith(("State", "Transitions"))]
    table, _service, event = _process(*decorated)
    assert (event.state_count, event.transition_count) == (3, 5)

    to_island = table.find_transition("World", "Island")
    assert to_island.execute(TransitionContext.of(to_island)).successful is True
    assert calls == [("click", "island_button"), ("find", "island_view")]

    to_world = table.find_transition("Home", "World")
    assert to_world.execute(TransitionContext.of(to_world)).successful is False
