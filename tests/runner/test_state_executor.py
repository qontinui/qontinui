"""StateExecutor holds the active states; only awaited actions run through it."""

import inspect
from typing import Any

import pytest

from qontinui.action_executors import DelegatingActionExecutor
from qontinui.json_executor.config_parser import QontinuiConfig
from qontinui.json_executor.state_executor import StateExecutor


def _executor(*initial: str) -> StateExecutor:
    states: list[dict[str, Any]] = [
        {"id": state_id, "name": state_id.upper(), "isInitial": state_id in initial}
        for state_id in ("a", "b", "c")
    ]
    return StateExecutor(
        QontinuiConfig.model_validate(
            {
                "version": "2.0.0",
                "metadata": {},
                "images": [],
                "workflows": [],
                "states": states,
                "transitions": [],
            }
        )
    )


@pytest.mark.parametrize(
    "marked, requested, current, active",
    [
        pytest.param(["b", "c"], ["c", "a"], "c", {"a", "c"}, id="requested-wins"),
        pytest.param(["b", "c"], None, "b", {"b", "c"}, id="marked-initial"),
        pytest.param(["b"], ["unknown"], "b", {"b"}, id="requested-is-unknown"),
        pytest.param([], None, "a", {"a"}, id="first-state"),
    ],
)
def test_initialize_chooses_the_initial_states(
    marked: list[str], requested: list[str] | None, current: str, active: set[str]
):
    executor = _executor(*marked)
    executor.active_states = {"stale"}
    executor.initialize(requested)
    assert executor.current_state == current
    assert executor.active_states == active
    assert set(executor.get_active_states()) == {state.upper() for state in active}


def test_actions_read_the_active_states_of_their_executor():
    executor = _executor()
    assert executor.action_executor.context.state_executor is executor


def test_state_executor_runs_nothing_itself():
    """A second run loop here once skipped every action and reported success."""
    assert [name for name in dir(StateExecutor) if "execute" in name] == []


def test_everything_that_runs_an_action_must_be_awaited():
    """A synchronous wrapper would count the un-awaited coroutine as success."""
    runs = {
        name: member
        for name, member in inspect.getmembers(DelegatingActionExecutor)
        if name.lstrip("_").startswith(("run_", "execute_"))
    }
    assert set(runs) == {"run_action", "execute_action"}
    assert all(inspect.iscoroutinefunction(member) for member in runs.values())
