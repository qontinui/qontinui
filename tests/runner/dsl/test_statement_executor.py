"""Tests for the DSL StatementExecutor and its ExecutionContext."""

import pytest

from qontinui.runner.dsl.executor import ExecutionContext, ReturnException, StatementExecutor
from qontinui.runner.dsl.expressions import (
    BinaryOperationExpression,
    LiteralExpression,
    VariableExpression,
)
from qontinui.runner.dsl.statements import (
    AssignmentStatement,
    ForEachStatement,
    IfStatement,
    ReturnStatement,
    VariableDeclarationStatement,
)


def _literal(value):
    kind = {int: "integer", str: "string", list: "array"}[type(value)]
    return LiteralExpression(value_type=kind, value=value)


def _binary(left, operator, right):
    return BinaryOperationExpression(operator=operator, left=left, right=right)


def _var(name):
    return VariableExpression(name=name)


def _executor(**variables):
    executor = StatementExecutor()
    for name, value in variables.items():
        literal = _literal(value)
        executor.execute(
            VariableDeclarationStatement(
                variable_name=name,
                variable_type=literal.value_type,
                initial_value=literal,
            )
        )
    return executor


def test_declare_and_assign():
    executor = _executor(count=10)
    assert executor.get_variable("count") == 10

    executor.execute(
        AssignmentStatement(
            variable_name="count", value=_binary(_var("count"), "+", _literal(5))
        )
    )
    assert executor.get_variable("count") == 15


@pytest.mark.parametrize("x, expected", [(15, "big"), (5, "small")])
def test_if_takes_one_branch(x, expected):
    executor = _executor(x=x, result="")
    executor.execute(
        IfStatement(
            condition=_binary(_var("x"), ">", _literal(10)),
            then_statements=[
                AssignmentStatement(variable_name="result", value=_literal("big"))
            ],
            else_statements=[
                AssignmentStatement(variable_name="result", value=_literal("small"))
            ],
        )
    )
    assert executor.get_variable("result") == expected


def test_foreach_updates_outer_variable():
    executor = _executor(numbers=[1, 2, 3, 4, 5], total=0)
    executor.execute(
        ForEachStatement(
            variable_name="n",
            collection=_var("numbers"),
            statements=[
                AssignmentStatement(
                    variable_name="total", value=_binary(_var("total"), "+", _var("n"))
                )
            ],
        )
    )
    assert executor.get_variable("total") == 15


def test_loop_variables_end_with_the_loop():
    executor = _executor(items=["a", "b"])
    executor.execute(
        ForEachStatement(
            variable_name="item",
            collection=_var("items"),
            statements=[
                VariableDeclarationStatement(
                    variable_name="inner",
                    variable_type="string",
                    initial_value=_var("item"),
                )
            ],
        )
    )
    with pytest.raises(KeyError):
        executor.get_variable("inner")


def test_return_carries_nested_expression_value():
    executor = _executor(a=10, b=5)
    with pytest.raises(ReturnException) as raised:
        executor.execute(
            ReturnStatement(
                value=_binary(_binary(_var("a"), "+", _var("b")), "*", _literal(3))
            )
        )
    assert raised.value.value == 45


def test_context_shadows_and_restores():
    context = ExecutionContext()
    context.set_variable("x", 10)
    context.push_scope()
    context.set_variable("x", 15)
    context.set_variable("y", 20)
    assert (context.get_variable("x"), context.get_variable("y")) == (15, 20)

    context.pop_scope()
    assert context.get_variable("x") == 10
    with pytest.raises(KeyError):
        context.get_variable("y")


def test_context_returns_external_object():
    service = object()
    assert ExecutionContext({"svc": service}).get_external_object("svc") is service
