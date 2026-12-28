"""What each success criterion asks of a run, and which ones are refused."""

from typing import Any

import pytest
from pydantic import ValidationError

from qontinui.action_executors.base import ActionOutcome, ChildRun
from qontinui.config import Workflow
from qontinui.execution.execution_state import ExecutionState
from qontinui.execution.graph_traverser import GraphTraverser
from qontinui.execution.success_criteria import refusals, unmet_criterion

Spec = dict[str, Any]


def workflow(
    expectations: Spec | None = None, action: Spec | None = None, **names: str
) -> Workflow:
    """A workflow with these actions, by ID, or with one that has these expectations."""
    log_in = {"id": "a", "name": "Log in", "type": "WAIT", "config": {}, "expectations": action}
    actions = [{"id": i, "name": name, "type": "WAIT", "config": {}} for i, name in names.items()]
    return Workflow.model_validate(
        {
            "id": "wf",
            "name": "wf",
            "version": "1.0.0",
            "actions": actions or [log_in],
            "connections": {},
            "expectations": expectations,
        }
    )


def expecting(criterion: Spec, **names: str) -> Workflow:
    return workflow({"success_criteria": criterion}, **names)


def custom(expression: str) -> Spec:
    return {"type": "custom", "custom_expression": expression}


def unmet(criterion: Spec, passed: str = "", failed: str = "", **seen: Any) -> str | None:
    """Judge a run in which "a", "b" and "c" passed, failed or did not run."""
    ran = expecting(criterion, a="Log in", b="Save", c="Save")
    assert ran.expectations and ran.expectations.success_criteria
    state = ExecutionState(ran)
    for action_id in passed.split():
        state.mark_completed(action_id, {})
    for action_id in failed.split():
        state.mark_failed(action_id, "boom")
    for name, value in seen.items():
        setattr(state, name, value)
    return unmet_criterion(ran.expectations.success_criteria, state)


# Evaluation

MET: list[tuple[Spec, Spec]] = [
    ({"type": "all_actions_pass"}, {"passed": "a b"}),
    ({"type": "min_matches", "min_matches": 3}, {"match_count": 3}),
    ({"type": "min_matches", "minMatches": 3}, {"match_count": 4}),
    ({"type": "min_matches", "min_matches": 0}, {}),
    ({"type": "max_failures", "max_failures": 1}, {"passed": "a", "failed": "b"}),
    ({"type": "checkpoint_passed", "checkpoint_name": "Log in"}, {"passed": "a", "failed": "b"}),
    ({"type": "checkpoint_passed", "checkpoints": ["Log in", "Save"]}, {"passed": "a b c"}),
    ({"type": "required_states", "required_states": ["Home"]}, {"states_reached": {"Home", "x"}}),
    (custom("len(matches) > 5 and failures == 0"), {"match_count": 6}),
    (custom("match_count >= 1 and failed_actions <= 1"), {"match_count": 1, "failed": "a"}),
    (
        custom("'Home' in states and 'Log in' in checkpoints"),
        {"states_reached": {"Home"}, "passed": "a"},
    ),
    (custom("successful_actions / failed_actions > 1"), {"passed": "a b", "failed": "c"}),
    (custom("not (failures or skipped_actions) and 1 < total_actions < 4"), {"passed": "a b c"}),
    (custom("(failures or 1) * 2 % 3 == 2 and -failures <= 0"), {}),
    (custom("(match_count > 1) + (failures == 0) >= 1"), {"match_count": 9}),
    (custom("len(states) == 1 and states != checkpoints"), {"states_reached": {"Home"}}),
    (custom("len(matches) == 1000000000000000"), {"match_count": 10**15}),
    (custom("True"), {}),
]


@pytest.mark.parametrize("criterion, run", MET)
def test_a_criterion_is_met(criterion: Spec, run: Spec):
    assert unmet(criterion, **run) is None


UNMET: list[tuple[Spec, Spec, str]] = [
    ({"type": "all_actions_pass"}, {"passed": "a", "failed": "b"}, "1 of 3 actions failed"),
    (
        {"type": "min_matches", "min_matches": 3},
        {"match_count": 2},
        "2 matches were found, and 3 are needed",
    ),
    ({"type": "max_failures", "max_failures": 1}, {"failed": "a b"}, "2 actions failed, and 1 may"),
    (
        {"type": "checkpoint_passed", "checkpoint_name": "Log in", "checkpoints": ["Save"]},
        {"passed": "b", "failed": "c"},
        "checkpoint 'Log in' did not run; checkpoint 'Save' failed",
    ),
    (
        {"type": "required_states", "required_states": ["Home", "Done"]},
        {"states_reached": {"Home"}},
        "not reached: Done (reached: Home)",
    ),
    (
        custom("len(matches) > 5"),
        {"match_count": 5},
        "'len(matches) > 5' with len(matches) = 5 is False",
    ),
    (custom("1 / failures > 0"), {}, "failed: ZeroDivisionError"),
]


@pytest.mark.parametrize("criterion, run, reason", UNMET)
def test_an_unmet_criterion_is_named_with_the_reason(criterion: Spec, run: Spec, reason: str):
    message = unmet(criterion, **run)
    assert message is not None
    assert message.startswith(f"success criterion '{criterion['type']}' is not met: ")
    assert reason in message


def test_the_description_is_part_of_the_reason():
    criterion = {"type": "min_matches", "min_matches": 1, "description": "all buttons"}
    message = unmet(criterion)
    assert message and "'min_matches' (all buttons) is not met" in message


def test_a_run_that_ended_early_meets_no_criterion():
    criterion = {"type": "max_failures", "max_failures": 1}
    message = unmet(criterion, failed="a", ended_early=True)
    assert message and "'max_failures' is not met: the run ended before" in message


@pytest.mark.parametrize("succeeded", [True, False])
def test_a_checkpoint_can_be_inside_a_control_flow_action(succeeded: bool):
    state = ExecutionState(workflow(a="Loop", b="Save"))
    save = ChildRun(ActionOutcome(success=succeeded), goes_on=True)
    branch = ChildRun(ActionOutcome(success=True, children={"b": save}), goes_on=True)
    state.note_children(ActionOutcome(success=True, children={"if": branch}))
    assert state.named_actions() == (({"Save"}, set()) if succeeded else (set(), {"Save"}))


# Refusals

REFUSED: list[tuple[Spec, str]] = [
    (
        {"global": {"no_console_errors": True}},
        "expectations.global.no_console_errors is not supported",
    ),
    (
        {"global": {"noNetworkErrors": True}},
        "expectations.global.no_network_errors is not supported",
    ),
    (
        {"global": {"max_action_duration_ms": 5}},
        "expectations.global.max_action_duration_ms is not",
    ),
    ({"global": {"max_total_duration_ms": 5}}, "expectations.global.max_total_duration_ms is not"),
    (
        {"global": {"allow_partial_matches": False}},
        "expectations.global.allow_partial_matches is not",
    ),
    (
        {"global": {"min_confidence_threshold": 0.8}},
        "expectations.global.min_confidence_threshold is",
    ),
    ({"action_defaults": {"max_retries": 2}}, "expectations.action_defaults.max_retries is not"),
    ({"checkpoints": {"login": {}}}, "expectations.checkpoints.login is not supported"),
    (
        {"success_criteria": {"type": "min_matches", "min_matches": -1}},
        "'min_matches' cannot be checked",
    ),
    (
        {"success_criteria": {"type": "max_failures", "max_failures": -1}},
        "'max_failures' cannot be checked",
    ),
    ({"success_criteria": {"type": "checkpoint_passed"}}, "it names no checkpoint"),
    (
        {"success_criteria": {"type": "checkpoint_passed", "checkpoint_name": "login"}},
        "'checkpoint_passed' cannot be checked: the workflow has no action with the name or the "
        "checkpoint name 'login'",
    ),
    ({"success_criteria": {"type": "required_states", "required_states": []}}, "it names no state"),
    (
        {"success_criteria": {"type": "required_states", "required_states": ["Gone"]}},
        "'required_states' cannot be checked: there is no state with the name 'Gone'",
    ),
    (
        {"success_criteria": custom("is this one?")},
        "'custom' cannot be checked: 'is this one?': it is no",
    ),
    ({"success_criteria": custom("score > 1")}, "it uses score, but there is only"),
    ({"success_criteria": custom("len > 1")}, "it uses len, but there is only"),
    ({"success_criteria": custom("matches > 5")}, "use len(matches)"),
    ({"success_criteria": custom("states > 5")}, "it compares the size of names and number"),
    # Not hidden by what is not evaluated before the run
    ({"success_criteria": custom("failures > 0 and states > 5")}, "it compares the size of"),
    ({"success_criteria": custom("1 in states")}, "it asks whether number is in names"),
    ({"success_criteria": custom("len(failures) > 1")}, "failures has no len()"),
    ({"success_criteria": custom("states is None")}, "is not allowed"),
    ({"success_criteria": custom("2 ** 9 > 1")}, "it uses Pow, which is not allowed"),
    # Would need more memory than there is
    ({"success_criteria": custom("'a' * 99999999999999 == 'b'")}, "'a' is no number"),
    ({"success_criteria": custom("'%999999999d' % failures == 'b'")}, "is no number to calculate"),
    ({"success_criteria": custom("matches * 9999999999 == 1")}, "use len(matches)"),
    ({"success_criteria": custom("not " * 200 + "x")}, "it uses x, but"),
    ({"success_criteria": custom("-" * 990 + "1 == 1")}, "it is nested too deeply"),
    ({"success_criteria": custom("-" * 100_000 + "1 == 1")}, "long, and 1000 are allowed"),
    # Can never be True or False
    ({"success_criteria": custom("len(matches)")}, "it must give True or False"),
    ({"success_criteria": custom("failures")}, "it must give True or False"),
    ({"success_criteria": custom("'Home'")}, "it must give True or False"),
    ({"success_criteria": custom("states and failures == 0")}, "it must give True or False"),
    (
        {"success_criteria": custom("__import__('os').getcwd() == 1")},
        "it uses Call, which is not allowed",
    ),
    ({"success_criteria": custom("states.pop() == 1")}, "it uses Call, which is not allowed"),
]


@pytest.mark.parametrize("expectations, reason", REFUSED)
def test_what_no_run_could_check_is_refused_by_name(expectations: Spec, reason: str):
    [problem] = refusals(workflow(expectations), {"Home"})
    assert reason in problem


REFUSED_OF_AN_ACTION: list[tuple[Spec, str]] = [
    (
        {"is_terminal_on_failure": True},
        "is_terminal_on_failure is not supported; "
        "use continueOnError: false in the execution settings of the action",
    ),
    (
        {"maxRetries": 2, "retryDelayMs": 100},
        "max_retries is not supported; use retryCount in the execution settings of the action",
    ),
    (
        {"capture_checkpoint_after": True, "checkpoint_name": "Saved"},
        "capture_checkpoint_after is not supported; "
        "use checkpoint_name alone, which makes the action a checkpoint",
    ),
    ({"capture_checkpoint_on_failure": True}, "capture_checkpoint_on_failure is not supported"),
    ({"max_duration_ms": 0}, "max_duration_ms is not supported"),
    ({"expected_state_after": "Home"}, "expected_state_after is not supported"),
]


@pytest.mark.parametrize("expectations, reason", REFUSED_OF_AN_ACTION)
@pytest.mark.parametrize("of_workflow", [None, {}])
def test_what_an_action_cannot_be_held_to_is_refused_by_name(
    expectations: Spec, reason: str, of_workflow: Spec | None
):
    problems = refusals(workflow(of_workflow, expectations), {"Home"})
    assert problems == [f"action 'a': expectations.{reason}"]


ASKS_NOTHING_OF_AN_ACTION: list[Spec | None] = [
    None,
    {},
    {
        "is_terminal_on_failure": False,
        "capture_checkpoint_on_failure": False,
        "capture_checkpoint_after": False,
        "checkpoint_name": "",
        "max_retries": 0,
        "retry_delay_ms": 500,
        "max_duration_ms": None,
        "expected_state_after": "",
    },
]


@pytest.mark.parametrize("expectations", ASKS_NOTHING_OF_AN_ACTION)
def test_what_asks_nothing_of_an_action_is_not_refused(expectations: Spec | None):
    assert refusals(workflow(None, expectations), set()) == []


def test_an_unknown_expectation_of_an_action_is_refused():
    with pytest.raises(ValidationError, match="expectations has unknown settings: retries"):
        workflow(None, {"retries": 1})


@pytest.mark.parametrize("name", ["Log in", "Logged in"])
@pytest.mark.parametrize("key", ["checkpoint_name", "checkpointName"])
def test_an_action_is_a_checkpoint_by_both_of_its_names(key: str, name: str):
    criterion = {"type": "checkpoint_passed", "checkpoint_name": name}
    ran = workflow({"success_criteria": criterion}, {key: "Logged in"})
    assert refusals(ran) == []
    assert ran.expectations and ran.expectations.success_criteria

    state = ExecutionState(ran)
    state.mark_completed("a", {})
    assert unmet_criterion(ran.expectations.success_criteria, state) is None

    state = ExecutionState(ran)
    state.mark_failed("a", "boom")
    message = unmet_criterion(ran.expectations.success_criteria, state)
    assert message and f"checkpoint '{name}' failed" in message


ASKS_FOR_NOTHING: list[Spec | None] = [
    None,
    {},
    {
        "global": {
            "no_console_errors": False,
            "no_network_errors": False,
            "allow_partial_matches": True,
        },
        "checkpoints": {},
        "action_defaults": {"max_retries": 0, "retry_delay_ms": 500},
    },
]


@pytest.mark.parametrize("expectations", ASKS_FOR_NOTHING)
def test_what_asks_for_nothing_is_not_refused(expectations: Spec | None):
    assert refusals(workflow(expectations), set()) == []


def test_the_structure_of_a_workflow_covers_its_expectations():
    refused = workflow({"global": {"no_console_errors": True}})
    is_valid, errors = GraphTraverser(refused).validate_workflow()
    assert not is_valid
    assert errors == ["expectations.global.no_console_errors is not supported"]


MALFORMED: list[tuple[Spec, str]] = [
    (
        {"success_criteria": {"type": "min_score", "min": 1}},
        "no success criterion of the type 'min_score'",
    ),
    ({"success_criteria": {"min_matches": 1}}, "no success criterion of the type None"),
    ({"success_criteria": {"type": "min_matches"}}, "Field required"),
    (
        {"success_criteria": {"type": "min_matches", "min_matches": 1, "max_matches": 2}},
        "success criterion 'min_matches' has unknown settings: max_matches",
    ),
    ({"succes_criteria": {}}, "expectations has unknown settings: succes_criteria"),
    ({"global": {"no_errors": True}}, "expectations.global has unknown settings: no_errors"),
    (
        {"action_defaults": {"retries": 1}},
        "expectations.action_defaults has unknown settings: retries",
    ),
]


@pytest.mark.parametrize("expectations, reason", MALFORMED)
def test_a_setting_that_is_not_known_is_refused(expectations: Spec, reason: str):
    with pytest.raises(ValidationError, match=reason):
        workflow(expectations)
