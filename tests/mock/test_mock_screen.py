"""In mock mode the screen is the navigation system's active states."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from qontinui import navigation_api, registry
from qontinui.action_executors.find_state import FindStateExecutor
from qontinui.actions.find import FindAction
from qontinui.config import Action, get_typed_config
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.json_executor.config_parser import State as ConfigState
from qontinui.mock.mock_state_management import get_mock_state_management
from qontinui.model.element import Image, Pattern
from qontinui.model.state.state import StateBuilder
from qontinui.model.state.state_image import StateImage


@pytest.fixture(autouse=True)
def _mock_mode(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", True)
    navigation_api.reset_for_tests()
    registry.clear_all()
    get_mock_state_management().reset()
    yield
    navigation_api.reset_for_tests()
    registry.clear_all()
    get_mock_state_management().reset()


class _Workflows:
    def __init__(self) -> None:
        self.ran: list[str] = []

    def execute_workflow(
        self, workflow_id: str, context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.ran.append(workflow_id)
        return {"success": True}


def _image(image_id: str) -> Image:
    return Image.from_numpy(np.zeros((4, 4, 3), dtype=np.uint8), name=image_id)


def _state(name: str, initial: bool = False) -> dict[str, Any]:
    registry.register_image(f"img-{name}", _image(f"img-{name}"))
    return {
        "id": f"id-{name}",
        "name": name,
        "isInitial": initial,
        "identifyingImages": [f"img-{name}"],
    }


def _load_a_to_b() -> _Workflows:
    """Image-bearing states A (initial) and B, and a transition A -> B."""
    navigation_api.load_configuration(
        {
            "states": [_state("A", initial=True), _state("B")],
            "transitions": [
                {
                    "id": "a-b",
                    "fromState": "id-A",
                    "toState": "id-B",
                    "inlineWorkflows": [{"id": "a-b", "actions": [{"type": "WAIT"}]}],
                }
            ],
        }
    )
    workflows = _Workflows()
    navigation_api.set_workflow_executor(workflows)
    return workflows


def _pattern_of(state_name: str) -> Pattern:
    state = navigation_api._state_service.get_state_by_name(state_name)
    return state.state_images[0].get_pattern()


async def _found(pattern: Pattern) -> bool:
    return (await FindAction().find(pattern)).found


async def test_mock_find_misses_a_state_not_shown():
    _load_a_to_b()

    assert await _found(_pattern_of("A"))
    assert not await _found(_pattern_of("B"))

    navigation_api.set_active_states(["id-B"])

    assert await _found(_pattern_of("B"))
    assert not await _found(_pattern_of("A"))


async def test_state_probability_forces_a_miss_of_a_shown_state():
    _load_a_to_b()
    get_mock_state_management().set_state_probabilities(0, "A")

    assert not await _found(_pattern_of("A"))


def test_mock_go_to_state_runs_the_transition_of_a_state_with_images():
    workflows = _load_a_to_b()

    assert navigation_api.open_state("B")

    assert workflows.ran == ["a-b"]
    assert navigation_api.get_active_states() == ["B"]


async def test_ownerless_pattern_still_matches():
    _load_a_to_b()

    assert await _found(Pattern.from_image(_image("loose"), name="loose"))


async def test_pattern_history_does_not_bypass_the_owner_check():
    _load_a_to_b()
    pattern = _pattern_of("B")
    snapshot = SimpleNamespace(matches=[SimpleNamespace()])
    pattern.match_history = SimpleNamespace(  # type: ignore[attr-defined]
        is_empty=lambda: False, get_random_snapshot=lambda **_: snapshot
    )

    assert not await _found(pattern)


def test_every_variation_carries_its_owner():
    image = StateImage(image=_image("x"), additional_images=[_image("y")])
    StateBuilder("Owner").with_images(image).build()

    assert [p.owner_state_name for p in image.get_patterns()] == ["Owner", "Owner"]


def test_a_pattern_two_states_share_is_stamped_on_a_copy():
    shared = Pattern.from_image(_image("shared"), name="shared")
    first, second = StateImage(image=shared), StateImage(image=shared)
    StateBuilder("First").with_images(first).build()
    StateBuilder("Second").with_images(second).build()

    patterns = first.get_pattern(), second.get_pattern()

    assert [p.owner_state_name for p in patterns] == ["First", "Second"]
    assert shared.owner_state_name is None


async def test_a_failed_load_stops_supplying_the_screen():
    _load_a_to_b()
    pattern = _pattern_of("A")
    state_management = get_mock_state_management()
    assert state_management.get_active_states() == ["A"]

    with pytest.raises(Exception, match="duplicate"):
        navigation_api.load_configuration({"states": [_state("C"), _state("C")]})

    assert state_management.get_active_states() == []
    state_management.activate_state("A")
    assert await _found(pattern)


async def test_mock_find_state_misses_a_state_not_shown():
    _load_a_to_b()
    state_b = ConfigState(
        id="id-B",
        name="B",
        stateImages=[
            {"id": "si-B", "name": "si-B", "patterns": [{"imageId": "img-B"}]}
        ],
    )
    context: Any = SimpleNamespace(
        config=SimpleNamespace(state_map={"id-B": state_b}),
        monitor_index=None,
        variable_context=None,
        emit_action_event=lambda *_: None,
    )
    action = Action(id="act", type="FIND_STATE", config={"stateIds": ["id-B"]})
    executor = FindStateExecutor(context)

    assert not await executor.execute(action, get_typed_config(action))

    navigation_api.set_active_states(["id-B"])

    assert await executor.execute(action, get_typed_config(action))
