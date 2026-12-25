"""The visual search navigation runs before it moves, and what it does with the answer."""

import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from qontinui import navigation_api, registry
from qontinui.action_executors.find_state import FindStateExecutor
from qontinui.action_executors.navigation import NavigationActionExecutor
from qontinui.action_executors.pattern_loader import PatternLoader
from qontinui.actions.find import FindAction, FindResult
from qontinui.config import Action, get_typed_config
from qontinui.exceptions import ActionExecutionError
from qontinui.json_executor.config_parser import State as ConfigState
from qontinui.model.element import Image
from qontinui.model.state.state_image import StateImage


@pytest.fixture(autouse=True)
def _reset_navigation():
    navigation_api.reset_for_tests()
    registry.clear_all()
    yield
    navigation_api.reset_for_tests()
    registry.clear_all()


class _Screen:
    """Stands in for the find: images in `visible` are found, `errors` fail."""

    def __init__(self) -> None:
        self.visible: set[str] = set()
        self.errors: dict[str, str] = {}
        self.searched: list[str] = []
        self.monitors: set[int | None] = set()

    def _look(self, name: str, options: Any) -> FindResult:
        self.searched.append(name)
        self.monitors.add(getattr(options, "monitor_index", None))
        kind = self.errors.get(name)
        if kind == "raise":
            raise RuntimeError("capture broke")
        if kind == "timeout":
            raise TimeoutError
        if kind == "debug_data":
            return FindResult(pattern_name=name, debug_data={"error": "capture broke"})
        return FindResult(pattern_name=name, found=name in self.visible)


@pytest.fixture
def screen(monkeypatch: pytest.MonkeyPatch) -> _Screen:
    screen = _Screen()

    async def find(_self: Any, pattern: Any, options: Any = None, *_: Any) -> Any:
        if isinstance(pattern, list):
            return [screen._look(p.name, options) for p in pattern]
        return screen._look(pattern.name, options)

    monkeypatch.setattr(FindAction, "find", find)
    return screen


class _Workflows:
    def __init__(self) -> None:
        self.ran: list[str] = []

    def execute_workflow(
        self, workflow_id: str, context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.ran.append(workflow_id)
        return {"success": True}


def _register(image_id: str) -> None:
    pixels = np.zeros((4, 4, 3), dtype=np.uint8)
    registry.register_image(image_id, Image.from_numpy(pixels, name=image_id))


def _state(name: str, *images: list[str], initial: bool = False) -> dict[str, Any]:
    """A state with one StateImage per list of pattern image ids."""
    for patterns in images:
        for image_id in patterns:
            _register(image_id)
    return {
        "id": f"id-{name}",
        "name": name,
        "isInitial": initial,
        "stateImages": [
            {
                "id": f"si-{name}-{index}",
                "name": f"si-{name}-{index}",
                "patterns": [{"imageId": image_id} for image_id in patterns],
            }
            for index, patterns in enumerate(images)
        ],
    }


def _transition(name: str, source: str, target: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": name,
        "fromState": f"id-{source}",
        "toState": f"id-{target}",
        "inlineWorkflows": [{"id": name, "actions": [{"type": "WAIT"}]}],
        **extra,
    }


def _load(
    states: list[dict[str, Any]], transitions: list[dict[str, Any]]
) -> _Workflows:
    navigation_api.load_configuration({"states": states, "transitions": transitions})
    workflows = _Workflows()
    navigation_api.set_workflow_executor(workflows)
    return workflows


def _a_to_b(*b_images: list[str], **extra: Any) -> _Workflows:
    """An imageless initial state A and a transition to B."""
    return _load(
        [_state("A", initial=True), _state("B", *(b_images or (["b"],)))],
        [_transition("a-b", "A", "B", **extra)],
    )


def _active() -> set[str]:
    return set(navigation_api.get_active_states())


@pytest.mark.timeout(120)
async def test_open_states_from_a_running_loop_does_not_block(screen: _Screen):
    workflows = _a_to_b()

    started = time.monotonic()
    assert navigation_api.open_states(["B"])

    assert time.monotonic() - started < 20
    assert screen.searched == ["b"]
    assert workflows.ran == ["a-b"]


async def test_open_states_async_searches_on_the_running_loop(screen: _Screen):
    screen.visible = {"b"}
    workflows = _a_to_b()

    assert await navigation_api.open_states_async(["B"], monitor_index=2)

    assert screen.monitors == {2}
    assert workflows.ran == []


@pytest.mark.parametrize("error", ["raise", "timeout", "debug_data"])
def test_search_error_fails_navigation_and_runs_no_transition(
    screen: _Screen, error: str
):
    screen.errors = {"b": error}
    workflows = _a_to_b()

    with pytest.raises(Exception, match="'B'") as raised:
        navigation_api.open_states(["B"])

    assert type(raised.value).__name__ == "VisualSearchError"
    assert workflows.ran == []
    assert _active() == {"A"}


def test_pattern_that_cannot_be_built_fails_navigation(
    screen: _Screen, monkeypatch: pytest.MonkeyPatch
):
    workflows = _a_to_b()

    def broken(_self: Any) -> Any:
        raise ValueError("bad mask")

    monkeypatch.setattr(StateImage, "get_pattern", broken)

    with pytest.raises(Exception, match="bad mask"):
        navigation_api.open_states(["B"])

    assert workflows.ran == []


def test_state_found_despite_an_errored_search_is_decided(screen: _Screen):
    screen.errors = {"b-broken": "raise"}
    screen.visible = {"b"}
    workflows = _a_to_b(["b-broken"], ["b"])

    assert navigation_api.open_state("B")

    assert workflows.ran == []


def test_visible_target_is_remembered_active(screen: _Screen):
    screen.visible = {"b"}
    workflows = _a_to_b()

    assert navigation_api.open_state("B")

    assert workflows.ran == []
    assert _active() == {"A", "B"}


def test_second_pattern_of_a_state_image_is_enough(screen: _Screen):
    screen.visible = {"b-dark"}
    workflows = _a_to_b(["b-light", "b-dark"])

    assert navigation_api.open_state("B")

    assert workflows.ran == []


def test_pattern_registered_for_a_state_image_is_searched(screen: _Screen):
    screen.visible = {"b-hover"}
    states = [_state("A", initial=True), _state("B", ["b"])]
    _register("b-hover")
    registry.register_state_image_patterns("si-B-0", ["b", "b-hover"])
    workflows = _load(states, [_transition("a-b", "A", "B")])

    assert navigation_api.open_state("B")

    assert workflows.ran == []


def test_target_no_longer_on_screen_is_navigated_to_again(screen: _Screen):
    workflows = _a_to_b(staysVisible=True)
    assert navigation_api.open_state("B")
    assert _active() == {"A", "B"}

    # The screen leaves B without any transition
    assert navigation_api.open_state("B")

    assert workflows.ran == ["a-b", "a-b"]


def test_integer_state_identifier_is_accepted(screen: _Screen):
    workflows = _a_to_b()
    state_id = navigation_api._state_service.get_state_by_name("B").id

    assert navigation_api.open_states([state_id])

    assert workflows.ran == ["a-b"]
    assert not navigation_api.open_states([999])


def test_set_active_states_replaces_the_active_set(screen: _Screen):
    _a_to_b()
    b_id = navigation_api._state_service.get_state_by_name("B").id

    navigation_api.set_active_states(["id-B"])
    assert _active() == {"B"}

    navigation_api.set_active_states([b_id])
    assert _active() == {"B"}

    with pytest.raises(ValueError, match="nope"):
        navigation_api.set_active_states(["id-A", "nope"])
    assert _active() == {"B"}


def test_set_active_states_needs_a_loaded_configuration():
    with pytest.raises(RuntimeError):
        navigation_api.set_active_states([])


def _context(monitor_index: int | None = None) -> Any:
    """An execution context over the config model of states A and B."""
    state_b = ConfigState(
        id="id-B",
        name="B",
        stateImages=[
            {"id": "si-B-0", "name": "si-B-0", "patterns": [{"imageId": "b"}]}
        ],
    )
    events: list[tuple[bool, dict]] = []
    return SimpleNamespace(
        config=SimpleNamespace(state_map={"id-B": state_b}, states=[state_b]),
        state_executor=object(),
        monitor_index=monitor_index,
        variable_context=None,
        events=events,
        emit_action_event=lambda _type, _id, ok, data: events.append((ok, data)),
    )


def _action(action_type: str) -> Action:
    return Action(id="act", type=action_type, config={"stateIds": ["id-B"]})


async def _run(executor_class: Any, action_type: str, context: Any) -> bool:
    action = _action(action_type)
    return await executor_class(context).execute(action, get_typed_config(action))


async def test_go_to_state_action_works_on_the_config_model(screen: _Screen):
    workflows = _a_to_b()
    context = _context(monitor_index=1)

    assert await _run(NavigationActionExecutor, "GO_TO_STATE", context)

    assert workflows.ran == ["a-b"]
    assert screen.monitors == {1}


async def test_go_to_state_action_reports_the_search_error(screen: _Screen):
    screen.errors = {"b": "raise"}
    workflows = _a_to_b()
    context = _context()

    with pytest.raises(ActionExecutionError, match="capture broke"):
        await _run(NavigationActionExecutor, "GO_TO_STATE", context)

    assert workflows.ran == []


@pytest.mark.parametrize("visible, expected", [({"b"}, True), (set(), False)])
async def test_find_state_action_works_on_the_config_model(
    screen: _Screen, visible: set[str], expected: bool
):
    _register("b")
    screen.visible = visible
    context = _context()

    assert await _run(FindStateExecutor, "FIND_STATE", context) is expected

    assert screen.searched == ["b"]


async def test_find_state_action_does_not_read_an_error_as_absent(screen: _Screen):
    _register("b")
    screen.errors = {"b": "debug_data"}

    with pytest.raises(ActionExecutionError, match="capture broke"):
        await _run(FindStateExecutor, "FIND_STATE", _context())


def test_pattern_loader_reads_the_config_models_images():
    context = _context()
    context.config.states[0].identifying_images[0].monitors = [1]
    loader = PatternLoader(context.config, pattern_builder=None)  # type: ignore[arg-type]

    assert loader.get_monitors_for_image("si-B-0") == [1]
