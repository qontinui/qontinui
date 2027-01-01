"""Initial states and state detection with the real StateService."""

import logging

import pytest

from qontinui.actions import ActionResultBuilder
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.model.element import Image
from qontinui.model.state import State, StateImage
from qontinui.model.state.special.unknown_state import UnknownState
from qontinui.model.state.state_service import StateService
from qontinui.model.transition import CodeStateTransition
from qontinui.multistate_integration.enhanced_state_memory import EnhancedStateMemory
from qontinui.multistate_integration.enhanced_transition_executor import (
    EnhancedTransitionExecutor,
    ExecutionContext,
    ExecutionPhase,
)
from qontinui.state_management import InitialStates, StateDetector, StateMemory


class _Screen:
    """Stands for Action: finds the images that are on the screen."""

    def __init__(self, *visible):
        self.visible = set(visible)
        self.searched = []

    async def perform(self, _config, collection):
        names = [image.name for image in collection.state_images]
        self.searched += names
        return ActionResultBuilder().with_success(bool(self.visible & set(names))).build()


@pytest.fixture
def service():
    service = StateService()
    for name in ("Login", "Menu", "Settings"):
        state = State(name=name)
        state.add_state_image(StateImage(image=Image(name=name), name=name))
        service.add_state(state)
    return service


@pytest.fixture(autouse=True)
def _search_the_screen(monkeypatch):
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", False)


def _detector(service, screen):
    return StateDetector(service, StateMemory(service), screen)


async def test_initial_states_are_found_in_the_real_service(service):
    detector = _detector(service, screen := _Screen("Menu"))
    memory = detector.state_memory

    await InitialStates(detector, memory, service).find_initial_states()

    assert sorted(screen.searched) == ["Login", "Menu", "Settings"]
    assert memory.get_active_state_names() == ["Menu"]


async def test_only_the_named_initial_states_are_searched_when_one_is_found(service):
    detector = _detector(service, screen := _Screen("Login", "Menu"))
    initial = InitialStates(detector, detector.state_memory, service)
    initial.add_state_set(70, "Login")

    await initial.find_initial_states()

    assert screen.searched == ["Login"]
    assert detector.state_memory.get_active_state_names() == ["Login"]


@pytest.mark.parametrize("named", [True, False])
async def test_initial_states_are_found_again_from_unknown(service, named):
    UnknownState(service)
    detector = _detector(service, screen := _Screen("Login"))
    detector.state_memory.add_active_state(service.get_state_by_name("unknown").id)
    initial = InitialStates(detector, detector.state_memory, service)
    if named:
        initial.add_state_set(70, "Login")

    await initial.find_initial_states()

    assert detector.state_memory.get_active_state_names() == ["Login"]
    assert screen.searched == (["Login"] if named else ["Login", "Menu", "Settings"])


async def test_the_likeliest_states_are_searched_first(service):
    detector = _detector(service, screen := _Screen("Login"))
    initial = InitialStates(detector, detector.state_memory, service)
    initial.add_state_set(10, "Login", "Menu")
    initial.add_state_set(20, "Settings")
    initial.add_state_set(15, "Menu")

    await initial.find_initial_states()

    assert screen.searched == ["Settings", "Menu", "Login"]


def test_mock_mode_draws_by_the_sum_of_the_weights(service, monkeypatch):
    memory = StateMemory(service)
    initial = InitialStates(None, memory, service)
    for weight, name in ((1, "Login"), (5, "Menu"), (2, "Login")):
        initial.add_state_set(weight, name)
    drawn = []
    monkeypatch.setattr(
        "random.choices", lambda sets, weights: drawn.append(weights) or [sets[1]]
    )

    initial._mock_initial_states()

    assert drawn == [[3, 5]]
    assert memory.get_active_state_names() == ["Menu"]


@pytest.mark.parametrize("rebuild", ["rebuild_active_states", "rebuild_active_states_async"])
async def test_a_state_that_left_the_screen_is_replaced(service, rebuild):
    detector = _detector(service, _Screen("Settings"))
    detector.state_memory.add_active_state(service.get_state_by_name("Login").id)

    await getattr(detector, rebuild)()

    assert detector.state_memory.get_active_state_names() == ["Settings"]


@pytest.mark.parametrize("rebuild", ["rebuild_active_states", "rebuild_active_states_async"])
@pytest.mark.parametrize("has_unknown", [True, False])
async def test_only_the_unknown_state_is_active_when_nothing_is_found(
    service, rebuild, has_unknown
):
    if has_unknown:
        UnknownState(service)
    detector = _detector(service, _Screen())

    await getattr(detector, rebuild)()

    names = detector.state_memory.get_active_state_names()
    assert names == (["unknown"] if has_unknown else [])


async def test_a_refresh_names_the_states_it_found(service, caplog):
    caplog.set_level(logging.INFO)
    detector = _detector(service, _Screen("Login"))

    found = await detector.refresh_active_states()

    assert found == {service.get_state_by_name("Login").id}
    assert "Active states: Login" in caplog.text


async def test_a_state_that_is_still_there_is_not_visited_again(service):
    detector = _detector(service, _Screen("Login"))
    login = service.get_state_by_name("Login")
    detector.state_memory.add_active_state(login.id)

    await detector.check_for_active_states()

    assert login.times_visited == 1


@pytest.mark.parametrize("unknown_first", [True, False])
def test_unknown_is_never_active_beside_a_known_state(service, unknown_first):
    UnknownState(service)
    ids = [service.get_state_by_name(name).id for name in ("unknown", "Login")]
    memory = StateMemory(service)

    for state_id in ids if unknown_first else reversed(ids):
        memory.add_active_state(state_id)
    assert memory.get_active_state_names() == ["Login"]

    memory.set_active_states(set(ids))
    assert memory.get_active_state_names() == ["Login"]


@pytest.mark.parametrize("how", ["state", "group", "transition"])
def test_multistate_activation_ends_unknown(service, how):
    UnknownState(service)
    memory = EnhancedStateMemory(service)
    unknown, login = (service.get_state_by_name(name).id for name in ("unknown", "Login"))
    memory.add_state(unknown)
    assert memory.active_states == {unknown}

    if how == "state":
        memory.add_state(login)
    elif how == "group":
        memory.state_groups["start"] = {login}
        memory.activate_group("start")
    else:
        executor = EnhancedTransitionExecutor(memory, memory.multistate_adapter)
        transition = CodeStateTransition(from_states={unknown}, activate={login})
        executor._execute_activate(
            ExecutionContext(transition, ExecutionPhase.ACTIVATE, {unknown}, set())
        )

    assert memory.active_states == {login}
