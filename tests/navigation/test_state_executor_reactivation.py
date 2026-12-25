"""The JSON state executor keeps a state its own transition re-activates."""

from types import SimpleNamespace
from typing import Any

import pytest

from qontinui.json_executor.config_parser import (
    IncomingTransition,
    OutgoingTransition,
)
from qontinui.json_executor.state_executor import StateExecutor


def _run(
    to_state: str,
    activate_states: list[str],
    state_map: dict[str, Any] | None = None,
) -> set[str]:
    """Run a transition out of the active state "a"; return the active states."""
    config: Any = SimpleNamespace(state_map=state_map or {}, workflow_map={})
    executor = StateExecutor.__new__(StateExecutor)
    executor.config = config
    executor.active_states = {"a"}
    executor.current_state = "a"
    executor.state_history = []
    transition = OutgoingTransition(
        id="t",
        type="OutgoingTransition",
        fromState="a",
        toState=to_state,
        activateStates=activate_states,
    )

    assert executor._execute_transition(transition)

    return executor.active_states


@pytest.mark.parametrize(
    "to_state, activate_states, expected",
    [("a", [], {"a"}), ("b", ["a"], {"a", "b"})],
)
def test_origin_the_transition_activates_stays_active(
    to_state: str, activate_states: list[str], expected: set[str]
):
    assert _run(to_state, activate_states) == expected


def test_origin_the_transition_does_not_activate_is_left():
    assert _run("b", []) == {"b"}


def test_origin_whose_incoming_transition_refuses_stays_active():
    """The transition never left it, so it is not deactivated."""
    refuses = IncomingTransition(
        id="in", type="IncomingTransition", workflows=["no-such-workflow"]
    )
    origin = SimpleNamespace(
        name="a", incoming_transitions=[refuses], outgoing_transitions=[]
    )

    assert _run("a", [], {"a": origin}) == {"a"}
