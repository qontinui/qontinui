"""A path is valid when each transition leads from one of its states to the next."""

import pytest

from qontinui.model.state import State
from qontinui.model.state.path import Path
from qontinui.model.transition import CodeStateTransition


def _path(*transitions):
    names = ("Login", "Menu", "Settings")
    states = [State(name=name, id=number) for number, name in enumerate(names, start=1)]
    path = Path().add_state(states[0])
    for state, transition in zip(states[1:], transitions, strict=False):
        path.add_state(state, transition)
    return path


def _named(source, *targets):
    return CodeStateTransition(from_state=source, activate_names=set(targets))


def _by_id(source, target):
    return CodeStateTransition(from_states={source}, activate={target})


@pytest.mark.parametrize(
    ("transitions", "valid"),
    [
        ([_named("Login", "Menu"), _named("Menu", "Settings")], True),
        ([_named("Login", "Bar", "Menu")], True),
        ([_named(None, "Menu")], True),
        ([_by_id(1, 2), _by_id(2, 3)], True),
        ([None], True),
        ([_named("Settings", "Menu")], False),
        ([_named("Login", "Settings")], False),
        ([_named("Login", "Menu"), _named("Login", "Menu")], False),
        ([_by_id(1, 3)], False),
        ([_by_id(3, 2)], False),
        ([CodeStateTransition()], False),
    ],
)
def test_is_valid(transitions, valid):
    assert _path(*transitions).is_valid() is valid


def test_the_text_shows_each_transition_before_the_state_it_reaches():
    path = _path(_named("Login", "Menu"), None)
    assert path.to_string() == "Login --[code]--> Menu --> Settings"
