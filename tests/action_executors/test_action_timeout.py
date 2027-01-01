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


def test_a_wait_of_a_fixed_time_ends_at_the_timeout_and_succeeds():
    run = Run()
    assert run(action("WAIT", 1000, waitFor="time", duration=5000)).success
    assert run.time.elapsed == 1.0
    assert [e["duration_ms"] for e in run.events if "duration_ms" in e][:1] == [1000]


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
    assert outcome.success is succeeds
    assert len(started) == runs


@pytest.mark.parametrize("own, waited", [(None, 2.0), (9000, 2.0), (500, 1.5)])
def test_nested_actions_have_the_timeout_of_the_loop_too(own: int | None, waited: float):
    nested = Action(
        id="w",
        type="WAIT",
        config={"waitFor": "time", "duration": 5000},
        execution={"timeout": own},
    )
    run = Run(nested)
    loop = action("LOOP", 2000, loopType="FOR", iterations=3, actions=["w"])
    assert run(loop).success
    assert run.time.elapsed == waited
    assert run.executor.context.waits_until is None

    # The next action has a time of its own
    assert run(action("WAIT", None, waitFor="time", duration=3000)).success
    assert run.time.elapsed == waited + 3.0


def test_a_negative_timeout_is_refused():
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        action("WAIT", -1)
