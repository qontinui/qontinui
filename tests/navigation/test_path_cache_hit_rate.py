"""The navigator counts how often its path cache answers."""

import pytest

from qontinui.model.state import State
from qontinui.model.state.state_service import StateService
from qontinui.model.transition import CodeStateTransition
from qontinui.multistate_integration.enhanced_state_memory import EnhancedStateMemory
from qontinui.multistate_integration.pathfinding_navigator import PathfindingNavigator


@pytest.fixture
def navigator():
    service = StateService()
    memory = EnhancedStateMemory(service)
    adapter = memory.multistate_adapter
    for name in ("Login", "Menu", "Settings"):
        service.add_state(state := State(name=name))
        adapter.register_qontinui_state(state)
    for source, target in ((1, 2), (2, 3)):
        adapter.register_qontinui_transition(
            CodeStateTransition(id=source, from_states={source}, activate={target})
        )
    memory.add_state(1)
    return PathfindingNavigator(memory, multistate_adapter=adapter)


def _hit_rate(navigator):
    return navigator.get_navigation_statistics()["cache_hit_rate"]


def test_hit_rate_is_the_share_of_real_hits(navigator):
    assert _hit_rate(navigator) == 0.0

    for _ in range(4):
        assert navigator.navigate_to_states([3], execute=False) is not None
    assert _hit_rate(navigator) == 3 / 4

    navigator.navigate_to_states([2], execute=False)
    assert _hit_rate(navigator) == 3 / 5


def test_a_lookup_that_goes_round_the_cache_does_not_count(navigator):
    navigator.navigate_to_states([3], execute=False)
    navigator.navigate_to_states([3], execute=False)
    navigator.navigate_to_states([3], execute=False, use_cache=False)
    assert _hit_rate(navigator) == 1 / 2


def test_a_cached_path_that_is_no_longer_valid_is_a_miss(navigator):
    navigator.find_path_to_states([3]).transitions.clear()
    navigator.find_path_to_states([3])
    assert navigator._cache_misses == 2
    assert _hit_rate(navigator) == 0.0


def test_clearing_the_cache_starts_the_count_again(navigator):
    navigator.find_path_to_states([3])
    navigator.find_path_to_states([3])
    navigator.clear_cache()
    assert _hit_rate(navigator) == 0.0
