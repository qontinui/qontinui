"""The timeout in the execution settings of an action limits its waits and repeats."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from qontinui.action_executors.delegating_executor import (
    ActionOutcome,
    DelegatingActionExecutor,
)
from qontinui.action_executors.navigation import NavigationActionExecutor
from qontinui.action_executors.target_resolver import TargetResolver
from qontinui.actions.find import FindAction, FindResult
from qontinui.actions.find.matches import Matches
from qontinui.config import Action, Workflow
from qontinui.config.models.nesting import ActionIndex

from ..cli.test_cli_execution import to
from .test_mouse_targets import desktop, plain_image, state_model

__all__ = ["desktop", "state_model"]


class Time:
    """Time that passes only by waiting."""

    def __init__(self) -> None:
        self.elapsed = 0.0

    def now(self) -> datetime:
        return datetime(2026, 1, 1) + timedelta(seconds=self.elapsed)

    def wait(self, seconds: float, _stop: Any = None) -> bool:
        self.elapsed = round(self.elapsed + seconds, 6)
        return True


class Run:
    """Runs actions through DelegatingActionExecutor."""

    def __init__(self, *nested: Action, **workflows: Workflow) -> None:
        main = SimpleNamespace(id="main", actions=list(nested))
        self.executor = DelegatingActionExecutor(
            SimpleNamespace(action_index=ActionIndex([main]), workflow_map=workflows)
        )
        self.time = Time()
        self.executor.time_wrapper = self.time  # type: ignore[assignment]
        self.executor.context.time = self.time  # type: ignore[assignment]
        self.events: list[dict[str, Any]] = []
        self.executor._emit_event = lambda _name, data: self.events.append(data)  # type: ignore[method-assign]

    def __call__(self, action: Action) -> ActionOutcome:
        return asyncio.run(self.executor.run_action(action))


def action(action_type: str, timeout: int | None, **config: Any) -> Action:
    retries = config.pop("retries", 0)
    execution = {"timeout": timeout, "retryCount": retries}
    return Action(id="a", type=action_type, config=config, execution=execution)


@pytest.fixture
def looks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The searches, none of which finds anything."""
    searched: list[str] = []

    async def find(_self: Any, pattern: Any, _options: Any) -> FindResult:
        searched.append(pattern.name)
        return FindResult(found=False, matches=Matches([]))

    monkeypatch.setattr(FindAction, "find", find)
    return searched


@pytest.mark.parametrize("timeout, ends_at", [(1000, 1.0), (None, 5.0), (0, 5.0), (9000, 5.0)])
def test_a_wait_for_a_target_ends_at_the_timeout(
    looks: list[str], timeout: int | None, ends_at: float
):
    run = Run()
    outcome = run(action("FIND", timeout, target=plain_image("desktop", timeout=5000)))
    assert not outcome.success
    assert run.time.elapsed == ends_at
    assert len(looks) == ends_at * 2 + 1


def test_a_wait_until_a_target_is_gone_ends_at_the_timeout(
    monkeypatch: pytest.MonkeyPatch,
):
    async def find(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(success=True, matches=[1])

    monkeypatch.setattr(TargetResolver, "resolve", find)
    run = Run()
    vanish = action("VANISH", 1000, target=plain_image("desktop"), maxWaitTime=5000)
    assert not run(vanish).success
    assert run.time.elapsed == 1.0


def test_a_wait_of_a_fixed_time_that_the_timeout_ends_has_failed():
    run = Run()
    outcome = run(action("WAIT", 1000, waitFor="time", duration=5000))
    assert not outcome.success
    assert "the timeout ended the wait after 1000 of 5000 ms" in str(outcome.error)
    assert run.time.elapsed == 1.0
    assert run(action("WAIT", 1000, waitFor="time", duration=1000)).success


@pytest.mark.parametrize("timeout, attempts", [(2500, 3), (2000, 2), (500, 1), (None, 6), (0, 6)])
@pytest.mark.parametrize("raises", [False, True])
def test_no_retry_starts_after_the_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout: int | None, attempts: int, raises: bool
):
    run = Run()
    started = []

    async def attempt(*_: Any) -> bool:
        started.append(1)
        if raises:
            raise ValueError("broken")
        return False

    monkeypatch.setattr(run.executor, "_delegate_to_executor", attempt)
    outcome = run(action("WAIT", timeout, retries=5))
    assert not outcome.success
    assert len(started) == attempts
    assert [e["attempts"] for e in run.events if "attempts" in e][-1] == attempts


def test_an_action_that_takes_longer_than_its_timeout_succeeds(
    monkeypatch: pytest.MonkeyPatch,
):
    run = Run()

    async def slow(*_: Any) -> bool:
        run.time.wait(5)
        return True

    monkeypatch.setattr(run.executor, "_delegate_to_executor", slow)
    assert run(action("WAIT", 1000)).success
    assert run.executor.context.halt_reason() is None


@pytest.mark.parametrize("succeeds", [True, False])
@pytest.mark.parametrize("timeout, runs", [(2500, 3), (None, 6)])
def test_no_repetition_starts_after_the_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout: int | None, runs: int, succeeds: bool
):
    """One of a fixed number of runs fails then; one until a success ends as its last run."""
    called = Workflow(
        id="w", name="w", version="1.0", format="graph", actions=[], connections={}
    )
    run = Run(w=called)
    started = []

    async def once(*_: Any) -> ActionOutcome:
        started.append(1)
        return ActionOutcome(success=succeeds)

    monkeypatch.setattr(NavigationActionExecutor, "_execute_workflow_once", once)
    repetition = {
        "enabled": True,
        "maxRepeats": 5,
        "delay": 1000,
        "untilSuccess": not succeeds,
    }
    outcome = run(action("RUN_WORKFLOW", timeout, workflowId="w", repetition=repetition))
    assert outcome.success is (succeeds and runs == 6)
    assert len(started) == runs
    ended = "the timeout ended the repetition after 3 of 6 runs"
    assert (ended in str(outcome.error)) is (succeeds and runs == 3)


def waiting(action_id: str, milliseconds: int, **more: Any) -> Action:
    config = {"waitFor": "time", "duration": milliseconds}
    return Action(id=action_id, type="WAIT", config=config, **more)


def loop(timeout: int | None, *body: str, iterations: int = 8, **more: Any) -> Action:
    config: dict[str, Any] = {"loopType": "FOR", "iterations": iterations, **more}
    return action("LOOP", timeout, actions=list(body), **config)


def test_a_wait_in_a_loop_ends_at_the_timeout_of_the_loop():
    run = Run(waiting("w", 5000, execution={"timeout": 9000}))
    outcome = run(loop(2000, "w", iterations=3))
    assert not outcome.success
    assert "the timeout ended the loop in iteration 1 of 3" in str(outcome.error)
    assert "the timeout ended the wait after 2000 of 5000 ms" in str(outcome.error)
    assert run.time.elapsed == 2.0
    assert run.executor.context.waits_until is None

    # The next action has a time of its own
    assert run(waiting("x", 3000)).success
    assert run.time.elapsed == 5.0


def test_a_wait_in_a_loop_has_its_own_timeout_too():
    run = Run(waiting("w", 5000, execution={"timeout": 500}))
    assert not run(loop(2000, "w", iterations=3, breakOnError=False)).tolerated == ()
    assert run.time.elapsed == 1.5


WHILE_TRUE = {
    "loopType": "WHILE",
    "iterations": None,
    "condition": {"type": "expression", "expression": "True"},
}
OVER_ITEMS = {
    "loopType": "FOREACH",
    "iterations": None,
    "collection": {"type": "range", "start": 0, "end": 8},
}


@pytest.mark.parametrize("break_on_error", [None, True, False])
@pytest.mark.parametrize(
    "kind, done", [({}, "3 of 8"), (OVER_ITEMS, "3 of 8"), (WHILE_TRUE, "3")]
)
def test_a_loop_ends_at_its_timeout_before_the_next_iteration(
    kind: dict[str, Any], done: str, break_on_error: bool | None
):
    run = Run(waiting("w", 1000))
    outcome = run(loop(3000, "w", breakOnError=break_on_error, **kind))
    assert not outcome.success
    assert f"the timeout ended the loop after {done} iterations" in str(outcome.error)
    assert run.time.elapsed == 3.0


def test_no_action_in_a_loop_starts_after_its_timeout():
    run = Run(waiting("w", 1000), waiting("x", 1))
    outcome = run(loop(1000, "w", "x", breakOnError=False))
    assert not outcome.success
    assert "the timeout ended the loop in iteration 1 of 8" in str(outcome.error)
    assert not outcome.children["x"].outcome.started
    assert run.time.elapsed == 1.0


def test_a_loop_that_had_all_its_iterations_or_that_break_ended_has_not_failed():
    run = Run(waiting("w", 1000), Action(id="b", type="BREAK", config={}))
    assert run(loop(3000, "w", iterations=3)).success
    assert run(loop(1000, "w", "b")).success
    assert run.time.elapsed == 4.0


def test_a_loop_whose_condition_is_false_at_its_timeout_has_not_failed():
    run = Run(waiting("w", 1000))
    run.executor.context.variable_context.set("go", True)
    wait = run.time.wait

    def wait_and_end(seconds: float, stop: Any = None) -> bool:
        run.executor.context.variable_context.set("go", False)
        return wait(seconds, stop)

    run.time.wait = wait_and_end  # type: ignore[method-assign]
    condition = {"type": "expression", "expression": "go"}
    assert run(loop(1000, "w", loopType="WHILE", iterations=None, condition=condition)).success


def test_neither_catch_nor_finally_actions_start_after_the_timeout():
    run = Run(waiting("t", 5000), waiting("c", 1), waiting("f", 1))
    guarded = {"tryActions": ["t"], "catchActions": ["c"], "finallyActions": ["f"]}
    assert not run(action("TRY_CATCH", 1000, **guarded)).success
    assert run.time.elapsed == 1.0


@pytest.mark.parametrize("pause", ["pauseBeforeBegin", "pauseAfterEnd"])
def test_the_pauses_of_nested_actions_end_at_the_timeout(pause: str):
    run = Run(waiting("w", 100, base={pause: 9000}))
    assert not run(loop(1000, "w", iterations=3)).success
    assert run.time.elapsed == 1.0


def test_the_delay_between_nested_actions_ends_at_the_timeout():
    run = Run(waiting("w", 100))
    run.executor.config.execution_settings = SimpleNamespace(
        action_delay=9000, default_retry_count=0, failure_strategy="stop"
    )
    assert not run(loop(1000, "w", iterations=3)).success
    assert run.time.elapsed == 1.0


def test_the_pauses_of_the_action_itself_do_not_count():
    run = Run()
    pauses = {"pauseBeforeBegin": 4000, "pauseAfterEnd": 5000}
    assert run(waiting("w", 1000, base=pauses, execution={"timeout": 1000})).success
    assert run.time.elapsed == 10.0


def test_the_actions_of_a_called_workflow_have_the_timeout_of_the_call():
    called = Workflow(
        id="w",
        name="w",
        version="1.0",
        format="graph",
        actions=[waiting("x", 700), waiting("y", 700), waiting("z", 700)],
        connections={"x": {"main": to("y")}, "y": {"main": to("z")}},
    )
    run = Run(w=called)
    outcome = run(action("RUN_WORKFLOW", 1000, workflowId="w"))
    assert not outcome.success
    assert "the timeout ended the wait after 300 of 700 ms" in str(outcome.error)
    assert run.time.elapsed == 1.0


@pytest.mark.parametrize(
    "timeout, within",
    [
        (1000, "in the 1000 ms that the timeout of the action left"),
        (9000, "with a timeout of 5000 ms"),
    ],
)
@pytest.mark.parametrize("act", ["FIND", "CLICK", "HIGHLIGHT"])
def test_a_target_that_was_not_found_names_the_time_that_it_was_looked_for(
    looks: list[str], act: str, timeout: int, within: str
):
    outcome = Run()(action(act, timeout, target=plain_image("desktop", timeout=5000)))
    assert f"was not found {within}: desktop" in str(outcome.error)


@pytest.mark.parametrize("retries, says_so", [(0, False), (1, True)])
def test_only_an_attempt_that_was_left_is_said_to_be_impossible(
    looks: list[str], caplog: pytest.LogCaptureFixture, retries: int, says_so: bool
):
    caplog.set_level("INFO")
    target = plain_image("desktop", timeout=5000)
    Run()(action("FIND", 1000, retries=retries, target=target))
    assert ("its timeout allows no other attempt" in caplog.text) is says_so


def test_a_timeout_that_no_date_can_be_reached_after_is_refused():
    year = 365 * 24 * 60 * 60 * 1000
    assert Run()(action("WAIT", year, waitFor="time", duration=1)).success
    with pytest.raises(ValidationError, match="less than or equal to"):
        action("WAIT", 10**18)


def test_a_negative_timeout_is_refused():
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        action("WAIT", -1)
