"""Whole transitions: what they leave active and what counts as reached."""

from types import SimpleNamespace

import pytest

from qontinui import navigation_api
from qontinui.model.state import State
from qontinui.model.state.special.unknown_state import UnknownState
from qontinui.model.state.state_service import StateService
from qontinui.model.transition.enhanced_state_transition import (
    StaysVisible,
    TaskSequenceStateTransition,
)
from qontinui.multistate_integration.enhanced_state_memory import EnhancedStateMemory
from qontinui.multistate_integration.pathfinding_navigator import PathfindingNavigator


class _Workflows:
    """Stands for the workflow executor: only the named workflows fail."""

    def __init__(self, *failing):
        self.failing = failing

    def execute_workflow(self, workflow_id, _context):
        return {"success": workflow_id not in self.failing, "error": "not there"}


@pytest.fixture
def app(monkeypatch):
    """Login, Menu and unknown, with Login active."""
    service = StateService()
    for name in ("Login", "Menu"):
        service.add_state(State(name=name))
    UnknownState(service)
    memory = EnhancedStateMemory(service)
    for state in service.get_all_states():
        memory.add_state(state.id, activate=state.name == "Login")
    navigator = PathfindingNavigator(
        memory,
        multistate_adapter=memory.multistate_adapter,
        workflow_executor=_Workflows("arrival"),
    )
    monkeypatch.setattr(navigation_api, "_state_service", service)
    monkeypatch.setattr(navigation_api, "_state_memory", memory)
    monkeypatch.setattr(navigation_api, "_navigator", navigator)
    return SimpleNamespace(
        service=service,
        memory=memory,
        navigator=navigator,
        id=lambda name: service.get_state_by_name(name).id,
    )


def _transition(app, source, target, stays=StaysVisible.FALSE, leaves=()):
    transition = TaskSequenceStateTransition(
        id=10 * app.id(source) + app.id(target),
        from_states={app.id(source)},
        activate={app.id(target)},
        exit={app.id(name) for name in leaves},
        stays_visible=stays,
        workflow_ids=["go"],
    )
    app.navigator.multistate_adapter.register_qontinui_transition(transition)
    return transition


def _active(app):
    return app.memory.get_active_state_names()


def test_the_target_of_a_rolled_back_transition_was_not_reached(app):
    menu = app.service.get_state_by_name("Menu")
    menu.incoming_transitions.append(SimpleNamespace(workflow_ids=["arrival"]))
    reached = navigation_api.watch_active_states()

    done = app.navigator.transition_executor.execute_transition(
        _transition(app, "Login", "Menu")
    )

    assert not done
    assert _active(app) == ["Login"]
    assert reached() == {"Login"}


def test_a_failed_arrival_from_unknown_leaves_unknown_active(app):
    app.memory.set_active_states({app.id("unknown")})
    menu = app.service.get_state_by_name("Menu")
    menu.incoming_transitions.append(SimpleNamespace(workflow_ids=["arrival"]))

    app.navigator.transition_executor.execute_transition(
        _transition(app, "unknown", "Menu")
    )

    assert _active(app) == ["unknown"]


def test_navigation_passes_through_unknown(app):
    _transition(app, "Login", "unknown")
    _transition(app, "unknown", "Menu")

    context = app.navigator.navigate_to_states([app.id("Menu")])

    assert context is not None and context.failed_transition is None
    assert len(context.completed_transitions) == 2
    assert _active(app) == ["Menu"]


def test_unknown_is_active_when_no_known_state_is_left(app):
    _transition(app, "Login", "unknown")
    context = app.navigator.navigate_to_states([app.id("unknown")])

    assert context is not None
    assert _active(app) == ["unknown"]


def test_unknown_is_dropped_beside_a_state_that_stays(app):
    _transition(app, "Login", "unknown", stays=StaysVisible.TRUE)
    context = app.navigator.navigate_to_states([app.id("unknown")])

    assert context is not None and len(context.completed_transitions) == 1
    assert _active(app) == ["Login"]


@pytest.mark.parametrize("leaves", [("unknown",), ()])
def test_a_known_state_ends_unknown_with_and_without_an_exit(app, leaves):
    app.memory.set_active_states({app.id("unknown")})
    _transition(app, "unknown", "Menu", stays=StaysVisible.TRUE, leaves=leaves)

    app.navigator.navigate_to_states([app.id("Menu")])

    assert _active(app) == ["Menu"]
    multistate = app.navigator.multistate_adapter.manager.active_states
    assert {state.name for state in multistate} == {"Menu"}
