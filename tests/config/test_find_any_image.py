"""Which workflows are turned into one FIND, and what stays of them."""

import copy
from typing import Any

import pytest

from qontinui.config import Action, SearchStrategy, get_typed_config
from qontinui.config.find_any_image import find_any_image_as_find
from qontinui.json_executor.config_parser import QontinuiConfig

WAIT = {"id": "final", "type": "WAIT", "config": {"waitFor": "time", "duration": 1}}
CLICK = {"id": "click", "type": "CLICK", "config": {}}


def check(image_id: str, **config: Any) -> dict[str, Any]:
    condition = {"type": "image_exists", "imageId": image_id}
    branches: dict[str, Any] = {"thenActions": [], "elseActions": []}
    return {
        "id": f"if-{image_id}",
        "type": "IF",
        "config": {"condition": condition, **branches, **config},
    }


def helper(*actions: Any, **fields: Any) -> dict[str, Any]:
    return {
        "id": "x",
        "name": "Find Any Image: Menu",
        "version": "1.0.0",
        "format": "graph",
        "actions": list(actions),
        "connections": {"if-one": {"false": [[{"action": "final", "type": "false", "index": 0}]]}},
        "tags": ["helper"],
        **fields,
    }


@pytest.mark.parametrize("image_ids", [["one"], ["one", "two"]])
@pytest.mark.parametrize("last", [[], [WAIT]], ids=["ifs", "ifs-and-wait"])
def test_a_helper_becomes_one_find(image_ids: list[str], last: list[Any]):
    original = helper(*map(check, image_ids), *last)
    before = copy.deepcopy(original)

    changed = find_any_image_as_find(original)

    assert original == before
    [find] = changed["actions"]
    target = get_typed_config(Action(**find)).target
    assert (find["type"], target.image_ids) == ("FIND", image_ids)
    assert target.search_options.strategy == SearchStrategy.FIRST
    assert changed == {**before, "actions": [find], "connections": {}}
    assert find_any_image_as_find(changed) is changed


@pytest.mark.parametrize(
    "workflow",
    [
        helper(check("one"), check("two"), CLICK),
        helper(check("one"), WAIT, check("two")),
        helper(check("one"), WAIT, WAIT),
        helper(check("one"), {**WAIT, "config": {"waitFor": "target"}}),
        helper(check("one"), {**WAIT, "config": {"waitFor": "no such thing"}}),
        helper(check("one", thenActions=["click"])),
        helper(check("one", elseActions=["click"])),
        helper(check("one", condition={"type": "image_vanished", "imageId": "one"})),
        helper(check("one", condition={"type": "image_exists"})),
        helper(check("one", condition=None)),
        helper(check("one"), expectations={"success_criteria": {"type": "all_actions_pass"}}),
        helper({**check("one"), "expectations": {"max_duration_ms": 5}}),
        helper({**check("one"), "retryCount": 3}),
        helper({**check("one"), "base": {"pauseBeforeBegin": 5}}),
        helper(check("one"), {**WAIT, "expectations": {"max_duration_ms": 5}}),
        helper({k: v for k, v in check("one").items() if k != "id"}),
        helper(WAIT),
        helper(),
        helper("not an action"),
        helper(check("one"), name="Check the menu"),
        helper(check("one"), name=None),
        helper(
            {
                "id": "find",
                "type": "FIND",
                "config": {"target": {"type": "stateImage", "stateId": "s", "imageIds": ["one"]}},
            }
        ),
        "not a workflow",
    ],
    ids=[
        "click-after",
        "wait-between",
        "two-waits",
        "wait-for-a-target",
        "invalid-wait",
        "then",
        "else",
        "vanished",
        "no-image",
        "no-condition",
        "expectations",
        "expectations-of-an-if",
        "retries",
        "pause",
        "expectations-of-the-wait",
        "no-id",
        "wait-alone",
        "no-actions",
        "not-an-action",
        "other-name",
        "no-name",
        "find-of-today",
        "not-a-workflow",
    ],
)
def test_any_other_workflow_stays_as_it_is(workflow: Any):
    before = copy.deepcopy(workflow)

    assert find_any_image_as_find(workflow) is workflow
    assert workflow == before


@pytest.mark.parametrize(
    "empty",
    [
        {"execution": {}, "base": {}, "expectations": None, "name": "Look", "position": [1, 2]},
        {"retryCount": 0, "continueOnError": False},
        {"expectations": {"is_terminal_on_failure": False}},
    ],
    ids=["empty", "no-retries", "not-terminal"],
)
def test_settings_that_ask_for_nothing_are_none(empty: dict[str, Any]):
    [find] = find_any_image_as_find(helper({**check("one"), **empty}))["actions"]

    assert find["type"] == "FIND"


def test_a_configuration_keeps_the_rest_of_the_file():
    data = {"version": "2.0.0", "workflows": [helper(check("one"), WAIT), helper(CLICK, id="y")]}
    before = copy.deepcopy(data)

    config = QontinuiConfig.model_validate(data)

    assert data == before
    assert [[a.type for a in w.actions] for w in config.workflows] == [["FIND"], ["CLICK"]]
