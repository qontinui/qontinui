"""Data operations and conditions keep the values of variables out of the log.

A variable can hold a password. The messages of Python errors often repeat the
value that caused them, so an error says what failed in terms of the configuration.
"""

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from qontinui.action_executors import DelegatingActionExecutor
from qontinui.actions.control_flow import ControlFlowExecutor
from qontinui.actions.data_operations import DataOperationsExecutor, VariableContext
from qontinui.actions.data_operations.coercer import TypeCoercer
from qontinui.actions.data_operations.string_executor import StringExecutor
from qontinui.config import Action

SECRET = "s3cret"
VARIABLES = {
    "pw": SECRET,
    "pws": [SECRET, SECRET],
    "d": {},
    "json": f'{{"password": {SECRET}}}',
}

FAILED_INT = "Failed to evaluate expression 'int(pw)': ValueError"
FAILED_ITEM = "Failed to evaluate expression 'int(item)': ValueError"
FAILED_CONDITION = "Failed to evaluate expression 'int(pw) > 1': ValueError"
CONDITION = {"type": "expression", "expression": "int(pw) > 1"}
PW = {"variableName": "pw"}


def expression(text: str) -> dict[str, Any]:
    return {"type": "expression", "expression": text}


@pytest.fixture(autouse=True)
def log(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.DEBUG)
    return caplog


def run(action_type: str, config: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Run an action, and get its result with all that it says about an error."""
    variables = VariableContext()
    for name, value in VARIABLES.items():
        variables.set(name, value)
    action = Action(id="a", type=action_type, config=config)

    if action_type in ("IF", "LOOP", "SWITCH", "BREAK", "CONTINUE"):

        async def nested(_action_id: str) -> dict[str, Any]:
            return {"success": True}

        flow = ControlFlowExecutor(nested, variables)
        try:
            result = asyncio.run(
                getattr(flow, f"execute_{action_type.lower()}")(action)
            )
        except ValueError as e:
            return {}, str(e)
    else:
        data = DataOperationsExecutor(variables)
        result = getattr(data, f"execute_{action_type.lower()}")(action, {})
    return result, f"{result.get('error')} {result.get('errors')}"


@pytest.mark.parametrize(
    "action_type, config, message",
    [
        (
            "SET_VARIABLE",
            {"variableName": "x", "valueSource": expression("int(pw)")},
            FAILED_INT,
        ),
        (
            "SET_VARIABLE",
            {"variableName": "x", "valueSource": expression("d[pw]")},
            "Failed to evaluate expression 'd[pw]': KeyError",
        ),
        (
            "SET_VARIABLE",
            {"variableName": "x", "value": VARIABLES["json"], "type": "object"},
            "Failed to parse JSON while coercing to object: Expecting value",
        ),
        (
            "MATH_OPERATION",
            {"operation": "ADD", "operands": [1, PW]},
            "Operand 1: Cannot convert a value of type str to a number",
        ),
        (
            "MATH_OPERATION",
            {"operation": "CUSTOM", "operands": [1], "customExpression": "pw"},
            "Custom expression evaluation failed: "
            "Cannot convert a value of type str to a number",
        ),
        (
            "MATH_OPERATION",
            {"operation": "CUSTOM", "operands": [1], "customExpression": "int(pw)"},
            f"Custom expression evaluation failed: {FAILED_INT}",
        ),
        (
            "STRING_OPERATION",
            {"operation": "PARSE_JSON", "input": {"variableName": "json"}},
            "Invalid JSON: Expecting value",
        ),
        (
            "IF",
            {"condition": CONDITION, "thenActions": ["b"]},
            f"Invalid expression: {FAILED_CONDITION}",
        ),
        (
            "LOOP",
            {
                "loopType": "WHILE",
                "condition": CONDITION,
                "maxIterations": 2,
                "actions": ["b"],
            },
            f"Invalid expression: {FAILED_CONDITION}",
        ),
        ("SWITCH", {"expression": "int(pw) > 1", "cases": []}, FAILED_CONDITION),
        ("BREAK", {"condition": CONDITION}, FAILED_CONDITION),
        ("CONTINUE", {"condition": CONDITION}, FAILED_CONDITION),
    ],
)
def test_a_failed_operation_does_not_log_the_value(
    log: pytest.LogCaptureFixture,
    action_type: str,
    config: dict[str, Any],
    message: str,
):
    result, error = run(action_type, config)
    assert not result.get("success")
    assert SECRET not in log.text
    assert SECRET not in error
    assert message in error


@pytest.mark.parametrize(
    "action_type, config",
    [
        ("FILTER", {"condition": expression("int(item)")}),
        ("MAP", {"transform": expression("int(item)")}),
        ("REDUCE", {"operation": "custom", "customReducer": "int(item)"}),
        (
            "SORT",
            {
                "target": "variable",
                "order": "ASC",
                "comparator": "CUSTOM",
                "customComparator": "int(item)",
            },
        ),
    ],
)
def test_a_failed_item_does_not_log_the_value(
    log: pytest.LogCaptureFixture, action_type: str, config: dict[str, Any]
):
    """These operations go on with the next item, and only the log says why."""
    result, _ = run(action_type, {"variableName": "pws", **config})
    assert result["success"]
    assert FAILED_ITEM in log.text
    assert SECRET not in log.text


@pytest.mark.parametrize(
    "action_type, config, logged",
    [
        (
            "MATH_OPERATION",
            {"operation": "ADD", "operands": [73500, 1]},
            "Math operation completed: ADD",
        ),
        (
            "REDUCE",
            {
                "variableName": "pws",
                "operation": "custom",
                "customReducer": "item",
                "initialValue": "",
            },
            "Successfully reduced 2 items",
        ),
        (
            "SWITCH",
            {"expression": "pw", "cases": [{"value": SECRET, "actions": ["b"]}]},
            "Matched case 0 (1 actions)",
        ),
        (
            "GET_VARIABLE",
            {"variableName": "missing", "defaultValue": SECRET},
            "Variable 'missing' not found, returning default",
        ),
        (
            "STRING_OPERATION",
            {
                "operation": "REPLACE",
                "input": PW,
                "parameters": {"search": SECRET, "replacement": f"{SECRET}!"},
            },
            "REPLACE: Replaced",
        ),
        (
            "STRING_OPERATION",
            {"operation": "SPLIT", "input": PW, "parameters": {"delimiter": SECRET}},
            "SPLIT: Split into 2 parts",
        ),
    ],
)
def test_a_successful_operation_does_not_log_the_value(
    log: pytest.LogCaptureFixture,
    action_type: str,
    config: dict[str, Any],
    logged: str,
):
    result, _ = run(action_type, config)
    assert result["success"]
    assert logged in log.text
    assert SECRET not in log.text
    assert "73501" not in log.text


def test_a_failed_action_does_not_emit_the_value(
    monkeypatch: pytest.MonkeyPatch, log: pytest.LogCaptureFixture
):
    events: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        DelegatingActionExecutor,
        "_emit_action_event",
        lambda _self, *event, **more: events.append((*event, more)),
    )
    executor = DelegatingActionExecutor(
        SimpleNamespace(workflows=[], state_map={}, states=[])
    )
    executor.context.variable_context.set("pw", SECRET)
    config = {"variableName": "x", "valueSource": expression("int(pw)")}
    action = Action(id="a", type="SET_VARIABLE", config=config)
    try:
        assert not asyncio.run(executor.execute_action(action))
    finally:
        executor.close()
    assert FAILED_INT in str(events)
    assert SECRET not in str(events)
    assert SECRET not in log.text


@pytest.mark.parametrize(
    "parse",
    [
        StringExecutor(VariableContext()).parse_json,
        lambda text: TypeCoercer.coerce(text, "object"),
    ],
    ids=["parse", "coerce"],
)
def test_an_error_of_invalid_json_does_not_carry_the_text(parse: Any):
    with pytest.raises(ValueError) as error:
        parse(VARIABLES["json"])
    assert error.value.__cause__ is None


def test_an_undefined_name_is_named(log: pytest.LogCaptureFixture):
    config = {"variableName": "x", "valueSource": expression("missing + 1")}
    _, error = run("SET_VARIABLE", config)
    message = "Failed to evaluate expression 'missing + 1': NameError (missing)"
    assert message in error
    assert message in log.text


def test_the_text_literals_of_a_failed_expression_are_masked():
    config = {"variableName": "x", "valueSource": expression("{'bob': 'hunter2'}[pw]")}
    _, error = run("SET_VARIABLE", config)
    assert "\"{'...': '...'}[pw]\": KeyError" in error
    assert "hunter2" not in error


@pytest.mark.parametrize(
    "operands, message",
    [
        ([{"variableName": "missing"}], "Operand 0: Variable 'missing' not found"),
        ([{"name": "x"}], "Operand 0: Variable reference missing 'variableName'"),
        ([10**400], "Operand 0: Cannot convert a value of type int to a number"),
    ],
)
def test_an_operand_that_cannot_be_used_says_why(
    operands: list[Any], message: str
):
    result, _ = run("MATH_OPERATION", {"operation": "ADD", "operands": operands})
    assert result["error"] == message


def test_a_result_too_large_for_a_number_is_a_failed_operation():
    result, _ = run("MATH_OPERATION", {"operation": "POWER", "operands": [10, 400]})
    assert result["success"] is False
