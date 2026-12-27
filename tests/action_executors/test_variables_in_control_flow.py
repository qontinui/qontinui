"""An action nested in control flow sees what the actions before it have set."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from qontinui.action_executors.delegating_executor import DelegatingActionExecutor
from qontinui.config import Action
from qontinui.config.models.nesting import ActionIndex

TRUE = {"type": "expression", "expression": "True"}


def loop(*body: str) -> tuple[str, dict[str, Any]]:
    return "LOOP", {
        "loopType": "FOR",
        "iterations": 2,
        "iteratorVariable": "i",
        "actions": list(body),
    }


def set_to(expression: str, scope: str | None = None) -> tuple[str, dict[str, Any]]:
    source = {"type": "expression", "expression": expression}
    return "SET_VARIABLE", {"variableName": "n", "valueSource": source, "scope": scope}


def run(*start: str, **configs: tuple[str, dict[str, Any]]) -> tuple[list[str], Any]:
    """Run actions. Returns what TYPE entered, and the last value of n."""
    actions = {i: Action(id=i, type=t, config=c) for i, (t, c) in configs.items()}
    executor = DelegatingActionExecutor(
        SimpleNamespace(
            action_index=ActionIndex(
                [SimpleNamespace(id="main", actions=list(actions.values()))]
            ),
            workflow_map={},
        )
    )
    typed: list[str] = []
    executor.context.keyboard = SimpleNamespace(
        type=lambda text, *_a, **_k: typed.append(text) or True
    )

    async def run_all() -> None:
        for action_id in start:
            assert await executor.execute_action(actions[action_id])

    asyncio.run(run_all())
    return typed, executor.context.variable_context.get("n")


TYPE = ("TYPE", {"text": "${n}"})


@pytest.mark.parametrize("scope", [None, "process", "global"])
def test_a_loop_keeps_what_its_actions_set(scope: str | None):
    typed, last = run(
        "first",
        "loop",
        first=set_to("10", scope),
        loop=loop("add", "type"),
        add=set_to("n + 1", scope),
        type=TYPE,
    )
    assert typed == ["11", "12"]
    assert last == 12


def test_a_continue_keeps_what_was_set_before_it():
    typed, last = run(
        "first",
        "loop",
        first=set_to("10"),
        loop=loop("type", "if"),
        type=TYPE,
        add=set_to("n + 1"),
        skip=("CONTINUE", {}),
        **{"if": ("IF", {"condition": TRUE, "thenActions": ["add", "skip"]})},
    )
    assert typed == ["10", "11"]
    assert last == 12


@pytest.mark.parametrize("key", ["iteratorVariable", "iterator_variable"])
def test_a_loop_keeps_its_own_iterator_around_another_with_the_same_name(key: str):
    def counting(*body: str) -> tuple[str, dict[str, Any]]:
        kind, config = loop(*body)
        config[key] = config.pop("iteratorVariable")
        return kind, config

    typed, _ = run(
        "outer",
        outer=counting("inner", "type"),
        inner=counting("set"),
        set=set_to("i"),
        type=("TYPE", {"text": "${i} ${n}"}),
    )
    assert typed == ["0 1", "1 1"]


def test_a_loop_keeps_its_iterator_around_one_two_levels_down():
    kind, config = loop("innermost", "type")
    typed, _ = run(
        "outer",
        outer=loop("middle"),
        middle=(kind, {**config, "iteratorVariable": "j"}),
        innermost=loop("set"),
        set=set_to("i"),
        type=("TYPE", {"text": "${i} ${j} ${n}"}),
    )
    assert typed == ["0 0 1", "0 1 1", "1 0 1", "1 1 1"]


def test_the_iterator_of_a_nested_loop_tells_where_it_stopped():
    kind, config = loop("if")
    inner = kind, {**config, "iterations": 5, "iteratorVariable": "j"}
    found = {"type": "expression", "expression": "j == i + 1"}
    typed, _ = run(
        "outer",
        outer=loop("inner", "type"),
        inner=inner,
        stop=("BREAK", {}),
        type=("TYPE", {"text": "${j}"}),
        **{"if": ("IF", {"condition": found, "thenActions": ["stop"]})},
    )
    assert typed == ["1", "2"]
