"""Identity of loaded states and transitions, and how a bad load is reported."""

from typing import Any

import pytest

from qontinui import navigation_api, registry
from qontinui.config import Action, SearchStrategy, get_typed_config
from qontinui.config_exceptions import NavigationConfigurationError


@pytest.fixture(autouse=True)
def _reset_navigation():
    navigation_api.reset_for_tests()
    registry.clear_workflows()
    yield
    navigation_api.reset_for_tests()
    registry.clear_workflows()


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


WAIT = [{"type": "WAIT"}]


def _linked(state_name: str = "Main") -> list[list[str]]:
    state = navigation_api._state_service.get_state_by_name(state_name)
    return [transition.workflow_ids for transition in state.transitions]


def _referencing_before_definition(**extra: Any) -> dict[str, Any]:
    return {
        "states": [_state("a", "Main", True), _state("b", "Other")],
        "transitions": [
            {**_transition("uses", "a", "b"), "workflows": ["x"]},
            {
                **_transition("defines", "b", "a"),
                "inlineWorkflows": [{"id": "x", "actions": WAIT}],
                **extra,
            },
        ],
    }


def test_inline_workflow_may_be_referenced_before_it_is_defined():
    navigation_api.load_configuration(_referencing_before_definition())

    assert _linked("Main") == [["x"]]
    assert _linked("Other") == [["x"]]


@pytest.mark.parametrize("failure", ["transition", "state"])
def test_failed_load_registers_no_inline_workflow(failure: str):
    config = _referencing_before_definition()
    if failure == "transition":
        config["transitions"].append(_transition("bad", "a", "ghost"))
    else:
        config["states"].append({"name": "No id"})

    errors = _load_errors(config)

    assert len(errors) == 1
    assert registry.get_workflow("x") is None
    assert _load_errors(config) == errors


@pytest.mark.parametrize(
    "inline, problem",
    [
        ({"id": "x"}, "has no actions"),
        ({"id": "x", "actions": []}, "has no actions"),
        ("x", "is not an object"),
        ({"id": 5, "actions": WAIT}, "'id' must be a non-empty string"),
        (
            {"id": "x", "name": "Find Any Image: x", "actions": ["not an action"]},
            "AttributeError",
        ),
    ],
    ids=["no-actions", "empty-actions", "not-a-dict", "bad-id", "raises"],
)
def test_unusable_inline_workflow_is_refused(inline: Any, problem: str):
    errors = _load_errors(_two_states(inlineWorkflows=[inline]))

    assert len(errors) == 1
    assert "Transition 't-1': inline workflow #0" in errors[0]
    assert problem in errors[0]


def test_reference_to_an_unusable_inline_workflow_is_also_refused():
    errors = _load_errors(
        _two_states(workflows=["x"], inlineWorkflows=[{"id": "x", "actions": []}])
    )

    assert "Transition 't-1': workflow 'x' is not registered" in errors


def test_inline_workflows_of_the_wrong_type_is_refused():
    assert _load_errors(_two_states(inlineWorkflows={"id": "x"})) == [
        "Transition 't-1': 'inlineWorkflows' must be a list, got dict"
    ]


def test_reloading_links_each_workflow_once():
    config = _two_states(
        workflows=["x"], inlineWorkflows=[{"id": "x", "actions": WAIT}]
    )

    navigation_api.load_configuration(config)
    assert _linked() == [["x"]]
    navigation_api.load_configuration(config)
    assert _linked() == [["x"]]


def _when(image_id: str, **branches: list[str]) -> dict[str, Any]:
    config = {"condition": {"type": "image_exists", "imageId": image_id}}
    return {
        "id": image_id,
        "type": "IF",
        "config": {**config, "thenActions": [], "elseActions": [], **branches},
    }


def _loaded_helper(*actions: dict[str, Any]) -> list[dict[str, Any]]:
    helper = {"id": "x", "name": "Find Any Image: Other", "actions": list(actions)}
    navigation_api.load_configuration(_two_states(inlineWorkflows=[helper]))
    return registry.get_workflow("x")


def test_a_find_any_image_workflow_becomes_a_valid_find():
    [action] = _loaded_helper(_when("one"), _when("two"))

    assert action["type"] == "FIND"
    target = get_typed_config(Action(**action)).target
    assert target.image_ids == ["one", "two"]
    assert target.search_options.strategy == SearchStrategy.FIRST


@pytest.mark.parametrize(
    "extra",
    [
        _when("three", thenActions=["click"]),
        _when("three", elseActions=["click"]),
        {"id": "click", "type": "CLICK", "config": {}},
    ],
    ids=["then", "else", "other-action"],
)
def test_a_find_any_image_workflow_keeps_what_a_find_would_leave_out(extra):
    actions = [_when("one"), _when("two"), extra]

    assert _loaded_helper(*actions) == actions


def test_a_reference_is_an_id_before_it_is_a_name():
    navigation_api.load_configuration(
        {
            "states": [
                _state("a", "Main", True),
                _state("b", "a"),
                _state("c", "Other"),
            ],
            "transitions": [_transition("t-1", "a", "c")],
        }
    )

    assert len(_linked("Main")) == 1
    assert _linked("a") == []


def _inline_config(workflows: list[str], inline: list[dict[str, Any]]) -> dict[str, Any]:
    transition = _transition("t-1", "a", "b")
    transition["workflows"] = workflows
    transition["inlineWorkflows"] = inline
    return {
        "states": [_state("a", "Main", True), _state("b", "Other")],
        "transitions": [transition],
    }


def test_null_id_and_name_of_an_inline_workflow_read_as_absent():
    action = {"id": "a1", "type": "WAIT", "config": {}}
    navigation_api.load_configuration(
        _inline_config([], [{"id": None, "name": None, "actions": [action]}])
    )

    assert registry.get_workflow("t-1_inline_0") is not None


def test_previous_configurations_inline_workflows_do_not_satisfy_a_reference():
    action = {"id": "a1", "type": "WAIT", "config": {}}
    navigation_api.load_configuration(
        _inline_config(["x"], [{"id": "x", "actions": [action]}])
    )

    with pytest.raises(NavigationConfigurationError, match="'x' is not registered"):
        navigation_api.load_configuration(_inline_config(["x"], []))


def test_a_workflow_the_host_registered_again_survives_the_next_load():
    action = {"id": "a1", "type": "WAIT", "config": {}}
    navigation_api.load_configuration(
        _inline_config(["x"], [{"id": "x", "actions": [action]}])
    )
    registry.register_workflow("x", ["host"])

    navigation_api.load_configuration(_inline_config(["x"], []))

    assert registry.get_workflow("x") == ["host"]
