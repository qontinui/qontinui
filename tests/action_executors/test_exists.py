"""EXISTS answers whether its target is on the screen, and succeeds with either answer."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from qontinui.action_executors import get_executor_class
from qontinui.action_executors.vision import VisionActionExecutor
from qontinui.actions.data_operations import VariableContext
from qontinui.config import Action
from qontinui.config.schema import ExistsActionConfig

from ..execution.test_entry_points_agree import _clean_registry, if_, ok, ran
from ..execution.test_workflow_runs import Load, load, summary_of, workflow
from .test_mouse_targets import (
    LAST,
    Rig,
    box,
    configure,
    desktop,
    files,
    location,
    match_at,
    plain_image,
    region,
    rig,
    state_image,
    state_model,
)
from .test_text_targets import Screen, screen, text
from .test_waiting_for_targets import Clock, clock

__all__ = ["_clean_registry", "clock", "configure", "desktop", "files", "load", "ran", "rig"]
__all__ += ["screen", "state_model"]


@pytest.fixture(autouse=True)
def variables(rig: Rig) -> VariableContext:
    rig.context.variable_context = VariableContext()
    return rig.context.variable_context  # type: ignore[no-any-return]


def exists(rig: Rig, target: dict[str, Any], **config: Any) -> Any:
    """What an EXISTS that succeeds puts into its variable."""
    assert rig.run("EXISTS", target=target, outputVariable="shown", **config) is True
    return rig.context.variable_context.get("shown")


def test_exists_is_false_when_the_image_is_not_shown(rig: Rig):
    assert get_executor_class("EXISTS") is VisionActionExecutor
    rig.on_screen = {}
    assert exists(rig, plain_image("desktop")) is False
    assert [name for name, _ in rig.searches] == ["desktop"]


def test_exists_is_true_when_the_image_is_shown(rig: Rig):
    rig.on_screen = {"desktop": match_at(100, 100)}
    assert exists(rig, plain_image("off-screen", "desktop")) is True


def test_exists_reports_its_answer(rig: Rig):
    reported: list[Any] = []
    rig.context.emit_action_event = lambda *event: reported.append(event)
    rig.on_screen = {}
    assert rig.run("EXISTS", target=plain_image("desktop")) is True
    assert reported == [("EXISTS", "a1", True, {"exists": False})]


def test_exists_looks_once_and_names_the_timeout(
    rig: Rig, clock: Clock, caplog: pytest.LogCaptureFixture
):
    rig.on_screen = {}
    assert exists(rig, plain_image("desktop", timeout=5000)) is False
    assert (len(rig.searches), clock.elapsed) == (1, 0)
    assert "without effect: timeout" in caplog.text


def test_exists_leaves_the_last_find_result(rig: Rig):
    rig.on_screen = {"desktop": match_at(300, 400)}
    assert rig.run("FIND", target=plain_image("desktop"))
    assert exists(rig, plain_image("off-screen")) is False
    assert rig.run("CLICK", target=LAST) is True
    assert rig.mouse.moves == [(300 - 1920, 400)]


def test_a_search_that_fails_is_no_answer(rig: Rig, variables: VariableContext):
    variables.set("shown", "before")
    rig.errors = {"desktop": "no screen"}
    reported: list[Any] = []
    rig.context.emit_action_event = lambda *event: reported.append(event)
    target = plain_image("desktop")
    assert rig.run("EXISTS", target=target, outputVariable="shown") is False
    assert variables.get("shown") == "before"
    [(_, _, success, details)] = reported
    assert success is False
    assert "no screen" in details["error"]


# The search options


@pytest.mark.parametrize("beside", [True, False])
def test_exists_needs_the_minimum_of_matches(
    rig: Rig, caplog: pytest.LogCaptureFixture, beside: bool
):
    options = {"minMatches": 2}
    target, config = plain_image("desktop"), {"searchOptions": options}
    if not beside:
        target, config = plain_image("desktop", **options), {}
    rig.on_screen = {"desktop": [match_at(100, 100)]}
    assert exists(rig, target, **config) is False
    rig.on_screen = {"desktop": [match_at(100, 100), match_at(300, 100)]}
    assert exists(rig, target, **config) is True
    assert "without effect" not in caplog.text


def test_exists_searches_at_the_similarity_of_its_options(rig: Rig):
    exists(rig, plain_image("desktop"), searchOptions={"similarity": 0.97})
    assert rig.searches == [("desktop", 0.97)]


@pytest.mark.parametrize("beside", [True, False])
def test_exists_looks_at_the_screen_despite_a_defined_region(
    rig: Rig, configure: Any, caplog: pytest.LogCaptureFixture, beside: bool
):
    configure(state_image("menu", "light", searchRegions=[box(100, 200, 40, 20)]))
    options = {"useDefinedRegion": True}
    target, config = plain_image("menu"), {"searchOptions": options}
    if not beside:
        target, config = plain_image("menu", **options), {}
    rig.on_screen = {}
    assert exists(rig, target, **config) is False
    assert "search options without effect: use_defined_region" in caplog.text
    rig.on_screen = {"light": [match_at(110, 210)]}
    assert exists(rig, target, **config) is True
    assert len(rig.searches) == 2


@pytest.mark.parametrize(
    "target",
    [
        {"type": "coordinates", "coordinates": {"x": 1, "y": 1}},
        region("absolute"),
        location("absolute"),
        LAST,
    ],
    ids=lambda target: target["type"],
)
def test_a_place_is_refused_with_the_configuration(target: dict[str, Any]):
    reason = f"cannot look for a target of type {target['type']}"
    with pytest.raises(ValidationError, match=reason):
        ExistsActionConfig.model_validate({"target": target})
    with pytest.raises(ValidationError, match=f"action 'a1': .*{reason}"):
        Action(id="a1", type="EXISTS", config={"target": target})


# In a workflow

LOOK = {
    "type": "EXISTS",
    "config": {"target": text("Popup"), "outputVariable": "shown"},
}
SHOWN = {"type": "variable", "variableName": "shown", "expectedValue": True}


@pytest.mark.parametrize("is_shown, then", [(True, "t"), (False, "f")])
def test_an_if_reads_the_answer(
    load: Load, screen: Screen, ran: list[str], is_shown: bool, then: str
):
    if is_shown:
        screen.write("Popup", 100, 100)
    spec = workflow("wf", {("e", "main"): "i"}, e=LOOK, i=if_(SHOWN), t=ok(), f=ok())
    summary = summary_of(load(spec))
    assert ran == ["e", "i", then]
    assert (summary["success"], summary["failed"]) == (True, 0)


def test_a_loop_goes_on_while_the_answer_is_true(load: Load, screen: Screen, ran: list[str]):
    repeats = {
        "loopType": "WHILE",
        "condition": SHOWN,
        "actions": ["e"],
        "maxIterations": 5,
    }
    spec = workflow(
        "wf",
        {("s", "main"): "l"},
        s={"type": "SET_VARIABLE", "config": {"variableName": "shown", "value": True}},
        l={"type": "LOOP", "config": repeats},
        e=LOOK,
    )
    assert summary_of(load(spec))["success"]
    assert ran == ["s", "l", "e"]


@pytest.mark.parametrize("action_type", ["EXISTS", "FIND_STATE_IMAGE"])
def test_a_failed_search_is_repeated_by_the_default_retry_count(
    load: Load, ran: list[str], action_type: str
):
    config: dict[str, Any] = {"stateId": "s1", "imageIds": ["x"]}
    if action_type == "EXISTS":
        config = {"target": plain_image("no-such-image")}
    spec = workflow("wf", e={"type": action_type, "config": config})
    runner = load(spec, settings={"execution": {"defaultRetryCount": 1}})
    assert summary_of(runner)["success"] is False
    assert ran == ["e", "e"]
