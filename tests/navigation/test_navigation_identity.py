"""Identity of loaded states and transitions, and how a bad load is reported."""

from typing import Any

import pytest

from qontinui import navigation_api
from qontinui.config_exceptions import NavigationConfigurationError


@pytest.fixture(autouse=True)
def _reset_navigation():
    navigation_api.reset_for_tests()
    yield
    navigation_api.reset_for_tests()


def _state(state_id: str, name: str, initial: bool = False) -> dict[str, Any]:
    return {"id": state_id, "name": name, "isInitial": initial}


def _transition(transition_id: str, source: str, target: str) -> dict[str, Any]:
    return {"id": transition_id, "fromState": source, "toState": target}


def _path(source: str, target: str) -> list[str]:
    """Descriptions of the transitions planned from one state name to another."""
    service = navigation_api._state_service
    adapter = navigation_api._navigator.multistate_adapter
    path = adapter.find_path_to_states(
        [service.get_state_by_name(target).id],
        current_state_ids={service.get_state_by_name(source).id},
    )
    assert path is not None, f"no path from {source} to {target}"
    return [transition.description for transition in path]


def test_transitions_sharing_a_trailing_number_both_load():
    navigation_api.load_configuration(
        {
            "states": [_state("a", "Login", True), _state("b", "Dashboard")],
            "transitions": [
                _transition("login-1", "a", "b"),
                _transition("logout-1", "b", "a"),
            ],
        }
    )

    assert _path("Login", "Dashboard") == ["Transition login-1"]
    assert _path("Dashboard", "Login") == ["Transition logout-1"]


@pytest.mark.parametrize(
    "first, second", [("Main", "main"), ("Log in", "log_in")], ids=["case", "space"]
)
def test_state_names_differing_only_in_case_both_load(first: str, second: str):
    navigation_api.load_configuration(
        {
            "states": [_state("a", first, True), _state("b", second)],
            "transitions": [_transition("t-1", "a", "b")],
        }
    )

    adapter = navigation_api._navigator.multistate_adapter
    assert len(adapter.reverse_mappings) == 2
    assert _path(first, second) == ["Transition t-1"]


def test_load_failure_names_the_bad_entry_and_leaves_nothing_loaded():
    good = {
        "states": [_state("a", "Main", True)],
        "transitions": [],
    }
    navigation_api.load_configuration(good)

    with pytest.raises(NavigationConfigurationError) as raised:
        navigation_api.load_configuration(
            {
                "states": [
                    _state("a", "Main", True),
                    _state("b", "Other"),
                    {"name": "No id"},
                ],
                "transitions": [
                    _transition("to-nowhere", "a", "missing"),
                    _transition("from-nowhere", "gone", "b"),
                ],
            }
        )

    message = str(raised.value)
    assert "No id" in message
    assert "to-nowhere" in message and "missing" in message
    assert "from-nowhere" in message and "gone" in message
    assert len(raised.value.errors) == 3
    assert navigation_api._navigator is None
    assert navigation_api._state_memory is None
    assert navigation_api._state_service is None
    assert navigation_api._initialized is False


def test_unexpected_load_error_is_reported_and_leaves_nothing_loaded():
    with pytest.raises(NavigationConfigurationError, match="NoneType"):
        navigation_api.load_configuration(None)  # type: ignore[arg-type]

    assert navigation_api._initialized is False


def test_duplicate_state_ids_are_refused():
    with pytest.raises(NavigationConfigurationError, match="duplicate state id 'a'"):
        navigation_api.load_configuration(
            {"states": [_state("a", "Main", True), _state("a", "Other")]}
        )


def test_duplicate_state_names_are_refused():
    with pytest.raises(NavigationConfigurationError, match="duplicate state name"):
        navigation_api.load_configuration(
            {"states": [_state("a", "Main", True), _state("b", "Main")]}
        )


def test_duplicate_transition_ids_are_refused():
    with pytest.raises(
        NavigationConfigurationError, match="duplicate transition id 't-1'"
    ):
        navigation_api.load_configuration(
            {
                "states": [_state("a", "Main", True), _state("b", "Other")],
                "transitions": [
                    _transition("t-1", "a", "b"),
                    _transition("t-1", "b", "a"),
                ],
            }
        )


def test_transitions_without_an_id_do_not_collide():
    navigation_api.load_configuration(
        {
            "states": [_state("a", "Main", True), _state("b", "Other")],
            "transitions": [
                {"fromState": "a", "toState": "b"},
                {"fromState": "b", "toState": "a"},
            ],
        }
    )

    assert _path("Main", "Other") != _path("Other", "Main")


def _two_states(**transition: Any) -> dict[str, Any]:
    return {
        "states": [_state("a", "Main", True), _state("b", "Other")],
        "transitions": [{**_transition("t-1", "a", "b"), **transition}],
    }


def _load_errors(config: dict[str, Any]) -> list[str]:
    with pytest.raises(NavigationConfigurationError) as raised:
        navigation_api.load_configuration(config)
    assert navigation_api._initialized is False
    return raised.value.errors


@pytest.mark.parametrize("key", ["activateStates", "deactivateStates"])
def test_dangling_state_reference_is_refused(key: str):
    errors = _load_errors(_two_states(**{key: ["b", "ghost", "phantom"]}))

    assert errors == [
        f"Transition 't-1': {key} entry 'ghost' names no state",
        f"Transition 't-1': {key} entry 'phantom' names no state",
    ]


@pytest.mark.parametrize("key", ["activateStates", "deactivateStates", "workflows"])
def test_reference_list_of_the_wrong_type_is_refused(key: str):
    assert _load_errors(_two_states(**{key: "b"})) == [
        f"Transition 't-1': '{key}' must be a list, got str"
    ]


@pytest.mark.parametrize("transition_type", ["OutgoingTransition", "IncomingTransition"])
def test_workflow_missing_from_the_registry_is_refused(transition_type: str):
    errors = _load_errors(
        _two_states(type=transition_type, workflows=["no-such-workflow"])
    )

    assert errors == ["Transition 't-1': workflow 'no-such-workflow' is not registered"]


@pytest.mark.parametrize("value", [[], None], ids=["empty", "null"])
def test_empty_reference_lists_load(value: list[str] | None):
    navigation_api.load_configuration(
        _two_states(workflows=value, activateStates=value, deactivateStates=value)
    )

    assert _path("Main", "Other") == ["Transition t-1"]


def test_workflow_defined_inline_by_the_same_transition_is_not_dangling():
    navigation_api.load_configuration(
        _two_states(
            workflows=["inline-own"],
            inlineWorkflows=[{"id": "inline-own", "actions": [{"type": "WAIT"}]}],
        )
    )

    [transition] = navigation_api._state_service.get_state_by_name("Main").transitions
    assert transition.workflow_ids == ["inline-own"]
