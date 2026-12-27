"""Text conditions search the screen exactly as FIND does."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

from qontinui.actions.control_flow.condition_evaluator import ConditionEvaluator
from qontinui.actions.data_operations import VariableContext
from qontinui.config import Action, ConditionConfig
from qontinui.navigation_visibility import VisualSearchError

from .test_control_flow_variables import Run, set_to
from .test_image_conditions import run
from .test_mouse_targets import Rig, desktop, rig, state_model
from .test_text_targets import Screen, screen

__all__ = ["desktop", "rig", "screen", "state_model"]

CONDITION = {"type": "text_exists", "text": "Sign in"}
IF = Action(id="if", type="IF", config={"condition": CONDITION, "thenActions": []})


def test_an_if_sees_the_text_on_the_context_s_monitor(rig: Rig, screen: Screen):
    rig.context.monitor_index = 1
    assert run(rig, IF)[1]["condition_result"] is False
    screen.write("Please sign in", 300, 400, monitor=1)
    success, event = run(rig, IF)
    assert (success, event["condition_result"]) == (True, True)
    assert screen.captured == [1, 1]


def test_an_if_on_text_takes_its_then_branch(rig: Rig, screen: Screen):
    screen.write("Sign in", 300, 400)
    branches = Run(
        check=(
            "IF",
            {"condition": CONDITION, "thenActions": ["yes"], "elseActions": ["no"]},
        ),
        yes=set_to("branch", "'then'"),
        no=set_to("branch", "'else'"),
    )
    assert branches.run("check").success
    assert branches.variables.get("branch") == "then"


def test_a_condition_leaves_the_last_find_result(rig: Rig, screen: Screen):
    screen.write("Sign in", 300, 400)
    assert rig.run("FIND", target={"type": "text", "text": "Sign in"}) is True
    found = rig.context.last_action_result
    screen.lines.clear()
    run(rig, IF)
    assert rig.context.last_action_result is found


LOOP = Action(
    id="loop",
    type="LOOP",
    config={
        "loopType": "WHILE",
        "condition": CONDITION,
        "actions": [],
        "maxIterations": 3,
    },
)


@pytest.mark.parametrize("action", [IF, LOOP], ids=["if", "while"])
def test_a_condition_fails_when_the_search_failed(
    rig: Rig, screen: Screen, action: Action
):
    screen.ocr_error = "out of memory"
    success, event = run(rig, action)
    assert not success
    assert "out of memory" in str(event)


def evaluate(action_context: Any, **condition: Any) -> bool:
    evaluator = ConditionEvaluator(VariableContext(), action_context)
    config = ConditionConfig(type="text_exists", **condition)
    return asyncio.run(evaluator.evaluate_condition(config))


def test_a_failed_search_raises(rig: Rig, screen: Screen):
    screen.capture_error = "no display"
    with pytest.raises(VisualSearchError, match="no display"):
        evaluate(rig.context, text="OK")


def test_a_condition_needs_a_text_and_a_context(rig: Rig):
    with pytest.raises(ValueError, match="requires 'text'"):
        evaluate(rig.context)
    with pytest.raises(ValueError, match="action context"):
        evaluate(None, text="OK")


def test_a_condition_sees_a_changed_variable(rig: Rig, screen: Screen):
    variables = rig.context.variable_context = VariableContext()
    screen.write("Page 2", 300, 400)
    variables.set("page", 1)
    assert evaluate(rig.context, text="Page ${page}") is False
    variables.set("page", 2)
    assert evaluate(rig.context, text="Page ${page}") is True
    with pytest.raises(ValueError, match="without a value: 'other'"):
        evaluate(rig.context, text="${other}")


@pytest.mark.parametrize(
    "action_type, config",
    [
        ("IF", {"thenActions": []}),
        ("LOOP", {"loopType": "WHILE", "maxIterations": 1, "actions": []}),
    ],
)
def test_a_failed_search_names_the_text_as_configured(
    rig: Rig,
    screen: Screen,
    caplog: pytest.LogCaptureFixture,
    action_type: str,
    config: dict[str, Any],
):
    caplog.set_level(logging.DEBUG)
    screen.capture_error = "no display"
    rig.context.variable_context = VariableContext({"pw": "s3cret"})
    config["condition"] = {"type": "text_exists", "text": "${pw}"}
    success, event = run(rig, Action(id="c", type=action_type, config=config))
    assert not success
    assert "Could not tell whether the text '${pw}' is on screen" in str(event)
    assert "s3cret" not in str(event)
    assert "s3cret" not in caplog.text


@pytest.mark.parametrize("pattern", ["(${pw}", "(?P=${pw})"])
def test_an_invalid_pattern_is_named_as_configured(
    rig: Rig, screen: Screen, caplog: pytest.LogCaptureFixture, pattern: str
):
    caplog.set_level(logging.DEBUG)
    rig.context.variable_context = VariableContext({"pw": "s3cret"})
    target = {
        "type": "text",
        "text": pattern,
        "textOptions": {"matchType": "REGEX"},
    }
    assert not rig.run("FIND", target=target)
    assert f"Cannot search for the text '{pattern}': with its values" in caplog.text
    assert "s3cret" not in caplog.text


def test_a_found_text_is_not_logged(
    rig: Rig, screen: Screen, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)
    rig.context.variable_context = VariableContext({"pw": "s3cret"})
    screen.write("my s3cret", 300, 400)
    assert rig.run("FIND", target={"type": "text", "text": "${pw}"}) is True
    assert rig.run("CLICK", target={"type": "lastFindResult"}) is True
    assert "Match 0: " in caplog.text
    assert "s3cret" not in caplog.text
