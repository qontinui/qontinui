"""A run succeeds if it meets the success criterion of its workflow, however it is run."""

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from qontinui.cli.main import main

from ..action_executors.test_text_targets import Screen, screen
from ..cli.test_cli_execution import FakeInput, mouse
from .test_entry_points_agree import _clean_registry, fails, if_, loop, ok, ran
from .test_workflow_runs import Load, Spec, call, inline, load, summary_of, workflow

__all__ = ["_clean_registry", "load", "mouse", "ran", "screen"]

CONTINUE = {"execution": {"failureStrategy": "continue"}}
FIND = {"type": "FIND", "config": {"target": {"type": "text", "text": "OK"}}}
CLICK = {"type": "CLICK", "config": {"target": {"type": "text", "text": "OK"}}}
AT_A_PLACE = {"type": "coordinates", "coordinates": {"x": 1, "y": 1}}


def go_to(state_id: str) -> Spec:
    return {"type": "GO_TO_STATE", "config": {"stateIds": [state_id]}}


def path(source: str, target: str, workflow_id: str = "nothing") -> Spec:
    return {
        "id": f"{source}-{target}",
        "type": "OutgoingTransition",
        "fromState": source,
        "toState": target,
        "workflows": [workflow_id],
    }


NOTHING = workflow("nothing", n=ok())
THREE_STATES = [
    {"id": "s1", "name": "Start", "isInitial": True},
    {"id": "s2", "name": "Middle"},
    {"id": "s3", "name": "End"},
]


def expecting(spec: Spec, **criterion: Any) -> Spec:
    return {**spec, "expectations": {"success_criteria": criterion}}


def two_steps(workflow_id: str = "wf", **criterion: Any) -> Spec:
    """A workflow whose first action fails, and whose second does not."""
    spec = workflow(workflow_id, {("a", "main"): "b"}, a=fails(), b=ok())
    return expecting(spec, **criterion) if criterion else spec


def outcome(summary: Spec) -> tuple[bool, list[str], list[str]]:
    errors, tolerated = (
        [e["action_id"] for e in summary[k]] for k in ("errors", "tolerated_errors")
    )
    return summary["success"], errors, tolerated


# A workflow that is run directly


def test_a_run_that_meets_its_criterion_tolerates_what_failed(load: Load):
    runner = load(two_steps(type="max_failures", max_failures=1), settings=CONTINUE)

    summary = summary_of(runner)

    assert outcome(summary) == (True, [], ["a"])
    assert summary["unmet_criterion"] is None
    assert (summary["completed"], summary["failed"]) == (1, 1)
    assert runner.run("wf") is True


def test_a_run_fails_by_its_criterion_alone(load: Load, capsys: pytest.CaptureFixture[str]):
    runner = load(expecting(workflow("wf", a=ok()), type="min_matches", min_matches=1))

    summary = summary_of(runner)

    message = "success criterion 'min_matches' is not met: 0 matches were found, and 1 are needed"
    assert outcome(summary) == (False, [], [])
    assert summary["unmet_criterion"] == message
    assert runner.run("wf") is False
    assert f"The workflow failed: {message}" in capsys.readouterr().out


def test_a_failure_that_ends_the_run_is_not_made_up_for(load: Load, ran: list[str]):
    runner = load(two_steps(type="max_failures", max_failures=1))

    summary = summary_of(runner)

    assert "b" not in ran
    assert outcome(summary) == (False, ["a"], [])
    assert "'max_failures' is not met: the run ended before" in summary["unmet_criterion"]


def test_a_stop_is_not_made_up_for(load: Load):
    spec = workflow("wf", {("a", "main"): "b"}, a=ok(), b=ok())
    runner = load(expecting(spec, type="max_failures", max_failures=5), settings=CONTINUE)
    assert runner.config is not None

    summary = runner.execute_workflow(runner.config.workflow_map["wf"], timeout=0)

    assert summary["success"] is False


@pytest.mark.parametrize("strategy", ["stop", "continue"])
def test_without_a_criterion_every_action_must_succeed(load: Load, strategy: str):
    settings = {"execution": {"failureStrategy": strategy}}
    summary = summary_of(load(two_steps(), settings=settings))
    assert outcome(summary) == (False, ["a"], [])
    assert summary["unmet_criterion"] is None


# What a run is seen to do


@pytest.mark.parametrize("wanted, succeeded", [(5, True), (6, False)])
def test_the_matches_of_all_searches_count(
    load: Load, screen: Screen, wanted: int, succeeded: bool
):
    screen.write("OK", 100, 100)
    screen.write("OK", 100, 200)
    every = {**FIND["config"]["target"], "searchOptions": {"strategy": "ALL"}}
    find_all = {"type": "FIND", "config": {"target": every}}
    find_once = {
        "type": "FIND",
        "config": {"target": {**every, "searchOptions": {"maxMatches": 1}}},
    }
    gone = {"type": "VANISH", "config": {"target": every, "maxWaitTime": 0}}
    place = {"type": "FIND", "config": {"target": AT_A_PLACE}}
    called = workflow("called", f=find_all)
    spec = workflow(
        "wf",
        {("l", "main"): "v", ("v", "main"): "p", ("p", "main"): "call"},
        l=loop("f", 3),
        f=find_once,
        v=gone,
        p=place,
        call=call("called"),
    )
    runner = load(
        expecting(spec, type="min_matches", min_matches=wanted), called, settings=CONTINUE
    )

    assert summary_of(runner)["success"] is succeeded


@pytest.mark.parametrize("written, wanted, succeeded", [(2, 2, True), (2, 3, False), (0, 0, True)])
def test_the_matches_that_an_exists_sees_count(
    load: Load, screen: Screen, written: int, wanted: int, succeeded: bool
):
    for line in range(written):
        screen.write("OK", 100, 100 * (line + 1))
    spec = workflow("wf", e={"type": "EXISTS", "config": FIND["config"]})
    summary = summary_of(load(expecting(spec, type="min_matches", min_matches=wanted)))
    assert (summary["success"], summary["failed"]) == (succeeded, 0)


def test_a_click_counts_the_match_that_it_acts_on(load: Load, screen: Screen, mouse: FakeInput):
    screen.write("OK", 100, 100)
    spec = expecting(workflow("wf", c=CLICK), type="custom", custom_expression="len(matches) == 1")
    assert summary_of(load(spec))["unmet_criterion"] is None
    assert len(mouse.clicks) == 1


def test_a_state_that_a_path_only_passes_counts(load: Load):
    spec = workflow("wf", g=go_to("s3"))
    states = ["Start", "Middle", "End"]
    runner = load(
        expecting(spec, type="required_states", required_states=states),
        NOTHING,
        states=THREE_STATES,
        transitions=[path("s1", "s2"), path("s2", "s3")],
    )
    assert summary_of(runner)["unmet_criterion"] is None


def test_a_state_that_is_not_reached_is_named(load: Load):
    spec = workflow("wf", g=go_to("s2"))
    runner = load(
        expecting(spec, type="required_states", required_states=["Middle", "End"]),
        NOTHING,
        states=THREE_STATES,
        transitions=[path("s1", "s2"), path("s2", "s3")],
    )
    message = summary_of(runner)["unmet_criterion"]
    assert "'required_states' is not met: not reached: End" in message


def test_a_state_of_the_run_before_does_not_count(load: Load):
    looks = expecting(workflow("wf", a=ok()), type="required_states", required_states=["Middle"])
    goes = workflow("goes", g=go_to("s2"))
    runner = load(looks, goes, NOTHING, states=THREE_STATES, transitions=[path("s1", "s2")])
    assert summary_of(runner, "goes")["success"]
    assert summary_of(runner)["success"] is False


def test_a_checkpoint_in_a_branch_counts(load: Load):
    true = {"type": "expression", "expression": "True"}
    spec = workflow("wf", i=if_(true, "c", ""), c=ok(name="Saved"))
    criterion = {"type": "checkpoint_passed", "checkpoint_name": "Saved"}
    assert summary_of(load(expecting(spec, **criterion)))["success"]


# A workflow that another one runs


def test_a_called_workflow_fails_by_its_criterion(load: Load):
    called = expecting(workflow("called", a=ok()), type="min_matches", min_matches=1)
    middle = workflow("middle", call=call("called"))

    summary = summary_of(load(workflow("wf", m=call("middle")), middle, called))

    assert outcome(summary) == (False, ["m"], [])
    [error] = summary["errors"]
    assert "workflow 'called': success criterion 'min_matches' is not met" in error["error"]


def test_the_failure_of_a_called_workflow_names_the_failed_action_too(load: Load):
    called = two_steps("called", type="max_failures", max_failures=0)

    [error] = summary_of(load(workflow("wf", c=call("called")), called, settings=CONTINUE))[
        "errors"
    ]

    assert "'max_failures' is not met: 1 actions failed, and 0 may" in error["error"]
    assert "action 'a' failed: " in error["error"]


def test_a_called_workflow_that_meets_its_criterion_succeeds(load: Load):
    called = two_steps("called", type="max_failures", max_failures=1)

    summary = summary_of(load(workflow("wf", c=call("called")), called, settings=CONTINUE))

    assert outcome(summary) == (True, [], ["a"])


def test_a_called_workflow_repeats_until_it_meets_its_criterion(load: Load, screen: Screen):
    called = expecting(workflow("called", f=FIND), type="min_matches", min_matches=1)
    until = call("called", maxRepeats=2, untilSuccess=True)
    wf = workflow("wf", {("c", "main"): "z"}, c=until, z=ok())

    summary = summary_of(load(wf, called))
    assert "3 runs failed" in summary["errors"][0]["error"]

    screen.write("OK", 100, 100)
    assert summary_of(load(wf, called))["success"]


def test_a_criterion_only_applies_to_its_own_workflow(load: Load):
    caller = expecting(workflow("wf", c=call("called")), type="max_failures", max_failures=0)
    summary = summary_of(load(caller, two_steps("called"), settings=CONTINUE))
    assert outcome(summary) == (False, ["c"], [])


@pytest.mark.parametrize("matches, succeeded", [(0, True), (1, False)])
def test_the_workflow_of_a_transition_has_its_criterion(load: Load, matches: int, succeeded: bool):
    leads = expecting(workflow("leads", a=ok()), type="min_matches", min_matches=matches)
    runner = load(workflow("wf", g=go_to("s2")), leads, transitions=[path("s1", "s2", "leads")])
    assert summary_of(runner)["success"] is succeeded


# Refusals


@pytest.mark.parametrize("where", ["called", "inline"])
def test_a_criterion_that_cannot_be_checked_is_refused_before_anything_runs(
    load: Load, capsys: pytest.CaptureFixture[str], where: str
):
    refused = expecting(workflow(where, a=ok()), type="required_states", required_states=["Gone"])
    wf = workflow("wf", c=call(where))
    if where == "inline":
        del refused["connections"]  # Then no definition was kept before
        runner = load(wf, transitions=[inline(refused)], loads=False)
    else:
        runner = load(wf, refused, loads=False)

    out = capsys.readouterr().out
    assert f"workflow '{where}': success criterion 'required_states' cannot be checked" in out
    assert "'Gone'" in out
    assert runner.config is None
    assert runner.run("wf") is False


def test_an_unknown_criterion_is_refused(load: Load, capsys: pytest.CaptureFixture[str]):
    load(expecting(workflow("wf", a=ok()), type="min_score"), loads=False)
    out = capsys.readouterr().out
    assert "workflows.0.expectations" in out
    assert "no success criterion of the type 'min_score'" in out


# The command line


def test_the_command_line_names_the_criterion(load: Load, tmp_path: Path):
    load(expecting(workflow("wf", a=ok()), type="min_matches", min_matches=1)).cleanup()
    config = str(tmp_path / "config.json")
    reason = "success criterion 'min_matches' is not met"

    result = CliRunner().invoke(main, ["run", config, "-w", "wf"])
    assert result.exit_code != 0
    assert reason in result.output

    out = tmp_path / "out"
    CliRunner().invoke(main, ["test", config, "--output-dir", str(out)])
    [report] = json.loads((out / "results.json").read_text())["tests"]
    assert not report["success"]
    assert reason in report["error"]

    result = CliRunner().invoke(main, ["integration-test", config, "--expect-success"])
    assert result.exit_code != 0
    assert reason in result.output
