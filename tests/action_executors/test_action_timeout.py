"""The timeout in the execution settings of an action limits its waits and repeats."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from qontinui import navigation_api
from qontinui.action_executors.delegating_executor import (
    ActionOutcome,
    DelegatingActionExecutor,
)
from qontinui.action_executors.keyboard import KeyboardActionExecutor
from qontinui.action_executors.mouse import MouseActionExecutor
from qontinui.action_executors.navigation import NavigationActionExecutor
from qontinui.action_executors.target_resolver import TargetResolver
from qontinui.actions.find import FindAction, FindResult
from qontinui.actions.find.matches import Matches
from qontinui.config import Action, Workflow
from qontinui.config.models.nesting import ActionIndex
from qontinui.config.models.targets import ImageTarget, ResultIndexTarget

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
    assert (ended in str(outcome.error)) is (runs == 3)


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


def guarded(*body: str, timeout: int | None = None, **blocks: list[str]) -> Action:
    config = {"tryActions": list(body), **blocks}
    tried = action("TRY_CATCH", timeout, **config)
    return tried.model_copy(update={"id": "try"})


def setting(action_id: str) -> Action:
    config = {"variableName": action_id, "value": 1}
    return Action(id=action_id, type="SET_VARIABLE", config=config)


def was_set(run: Run, name: str) -> bool:
    return bool(run.executor.context.variable_context.exists(name))


def test_catch_actions_do_not_start_after_the_timeout_but_finally_actions_do():
    run = Run(waiting("t", 5000), setting("c"), setting("f"))
    outcome = run(guarded("t", timeout=1000, catchActions=["c"], finallyActions=["f"]))
    assert not outcome.success
    assert not was_set(run, "c")
    assert was_set(run, "f")
    assert run.time.elapsed == 1.0


def test_finally_actions_have_no_time_left_and_all_of_them_run(looks: list[str]):
    called = Workflow(
        id="w",
        name="w",
        version="1.0",
        format="graph",
        actions=[waiting("x", 700), setting("in-workflow")],
        connections={"x": {"main": to("in-workflow")}},
    )
    search = {"target": plain_image("desktop", timeout=5000)}
    run = Run(
        waiting("t", 5000),
        waiting("pause", 200, base={"pauseBeforeBegin": 300}),
        Action(id="find", type="FIND", config=search),
        setting("in-loop"),
        loop(None, "in-loop"),
        Action(id="call", type="RUN_WORKFLOW", config={"workflowId": "w"}),
        setting("last"),
        w=called,
    )
    finally_actions = ["pause", "find", "a", "call", "last"]
    outcome = run(guarded("t", timeout=1000, finallyActions=finally_actions))
    assert not outcome.success
    assert not outcome.goes_on
    assert run.time.elapsed == 1.0
    assert looks == ["desktop"]
    assert not was_set(run, "in-loop")
    assert was_set(run, "in-workflow")
    assert was_set(run, "last")


def test_a_finally_action_that_a_timeout_cuts_short_makes_the_action_fail():
    run = Run(waiting("t", 100), waiting("f", 5000), setting("last"))
    tried = guarded("t", timeout=1000, finallyActions=["f", "last"])
    outcome = run(tried)
    assert "the timeout ended the wait after 900 of 5000 ms" in str(outcome.error)
    assert not outcome.goes_on
    assert was_set(run, "last")


def test_a_timeout_inside_the_finally_actions_holds_there():
    run = Run(waiting("t", 1), waiting("w", 700), setting("x"), loop(1000, "w", "x"))
    run(guarded("t", timeout=90_000, finallyActions=["a"]))
    assert run.time.elapsed == 1.001


def test_finally_actions_do_not_start_after_a_stop():
    run = Run(waiting("t", 5000), setting("f"))

    def stop(_seconds: float, _stop: Any = None) -> bool:
        run.executor.context.stop_event.set()
        return False

    run.time.wait = stop  # type: ignore[method-assign]
    assert not run(guarded("t", timeout=1000, finallyActions=["f"])).success
    assert not was_set(run, "f")


@pytest.mark.parametrize("signal, done", [("BREAK", 1), ("CONTINUE", 2)])
def test_break_and_continue_start_after_the_timeout(signal: str, done: int):
    run = Run(
        waiting("w", 1000),
        Action(id="signal", type=signal, config={}),
        guarded("w", catchActions=["signal"]),
    )
    # In the last iteration the wait is cut short, and the signal makes up for it
    assert run(loop(done * 1000 - 500, "try", iterations=done)).success
    assert run.time.elapsed == done - 0.5


class SlowTime(Time):
    """Time that also passes between two looks at the clock."""

    def now(self) -> datetime:
        self.elapsed += 0.003
        return super().now()


@pytest.mark.parametrize("duration, succeeds", [(20, True), (21, False)])
def test_a_wait_as_long_as_the_timeout_is_not_cut_short(duration: int, succeeds: bool):
    run = Run()
    run.time = run.executor.time_wrapper = run.executor.context.time = SlowTime()  # type: ignore[assignment]
    wait = waiting("w", duration, execution={"timeout": 20})
    assert run(wait).success is succeeds


@pytest.mark.parametrize("around, succeeds", [(20, False), (60, True)])
def test_the_timeout_of_an_action_around_it_must_be_longer_than_a_wait(
    around: int, succeeds: bool
):
    run = Run(waiting("w", 20))
    run.time = run.executor.time_wrapper = run.executor.context.time = SlowTime()  # type: ignore[assignment]
    assert run(loop(around, "w", iterations=1)).success is succeeds


def test_only_the_first_wait_counts_from_the_start_of_the_action():
    context = Run().executor.context
    context.limit_waits(5000)
    context.time.wait(3)
    assert context.time_allowed(5) == 5
    assert context.time_allowed(5) == 2


def test_what_an_action_inside_leaves_does_not_lengthen_a_later_wait():
    press = Action(id="p", type="MOUSE_DOWN", config={}, execution={"timeout": 5000})
    run = Run(press, waiting("w", 2000), waiting("x", 5000))
    assert not run(loop(5000, "p", "w", "x", iterations=1)).success
    assert run.time.elapsed == 5.0


@pytest.fixture
def failing(monkeypatch: pytest.MonkeyPatch) -> Action:
    """A KEY_PRESS that fails for its own reason after a second."""
    async def fail(self: Any, *_: Any) -> bool:
        self.context.time.wait(1)
        raise ValueError("no keyboard")

    monkeypatch.setattr(KeyboardActionExecutor, "execute", fail)
    return Action(id="k", type="KEY_PRESS", config={"keys": ["a"]})


def test_a_loop_that_had_all_its_iterations_tolerates_a_failure_after_the_timeout(
    failing: Action,
):
    run = Run(failing)
    outcome = run(loop(2500, "k", iterations=3, breakOnError=False))
    assert outcome.success
    assert len(outcome.tolerated) == 3
    assert run.time.elapsed == 3.0


@pytest.mark.parametrize("break_on_error", [None, True])
def test_a_failure_after_the_timeout_is_not_blamed_on_it(
    failing: Action, break_on_error: bool | None
):
    outcome = Run(failing)(loop(500, "k", iterations=3, breakOnError=break_on_error))
    assert not outcome.success
    assert "action 'k' failed: no keyboard" in str(outcome.error)
    assert "timeout" not in str(outcome.error)


@pytest.mark.parametrize("kind, done", [({}, "2 of 8"), (OVER_ITEMS, "2 of 8"), (WHILE_TRUE, "2")])
def test_a_loop_that_its_timeout_ends_in_an_iteration_says_why_once(
    kind: dict[str, Any], done: str
):
    outcome = Run(waiting("w", 1000))(loop(1500, "w", **kind))
    assert str(outcome.error).endswith(
        f"the timeout ended the loop in iteration {done}: action 'w' failed: "
        "the timeout ended the wait after 500 of 1000 ms"
    )


def over_matches(limit: int | None, **options: Any) -> Action:
    target = plain_image("desktop", **options)
    collection = {"type": "matches", "target": target}
    return loop(limit, loopType="FOREACH", iterations=None, collection=collection)


def test_a_search_for_matches_that_the_timeout_of_the_loop_ended_has_failed(
    looks: list[str],
):
    outcome = Run()(over_matches(1000, timeout=5000))
    assert not outcome.success
    assert "the timeout ended the search for the matches after 1000 ms" in str(outcome.error)


@pytest.mark.parametrize("options", [{"timeout": 1000}, {}])
def test_a_search_for_matches_that_had_its_own_time_can_find_none(
    looks: list[str], options: dict[str, Any]
):
    run = Run()
    run.time = run.executor.time_wrapper = run.executor.context.time = SlowTime()  # type: ignore[assignment]
    assert run(over_matches(1000, **options)).success


def test_a_search_that_its_number_of_looks_ended_does_not_name_the_timeout(
    looks: list[str],
):
    target = plain_image("desktop", timeout=5000, polling={"maxAttempts": 2})
    outcome = Run()(action("CLICK", 1000, target=target))
    assert len(looks) == 2
    assert "was not found with a timeout of 5000 ms" in str(outcome.error)


def test_what_a_timeout_ended_before_is_not_said_of_another_target(looks: list[str]):
    context = Run().executor.context
    context.limit_waits(1000)
    targets = TargetResolver(context)
    image = ImageTarget.model_validate(plain_image("desktop", timeout=5000))
    picked = ResultIndexTarget(index=3)
    assert asyncio.run(targets.point(image)) is None
    assert "1000 ms" in str(targets.not_found(image))
    assert asyncio.run(targets.point(picked)) is None
    assert "ms" not in str(targets.not_found(picked))


def test_another_action_starts_at_its_own_first_match(monkeypatch: pytest.MonkeyPatch):
    clicked: list[str] = []

    async def matches(_self: Any, target: Any) -> list[str]:
        return [f"{target.image_ids[0]}{number}" for number in (1, 2, 3)]

    async def click(_self: Any, _action: Any, _config: Any, match: str) -> None:
        if match == "x2":
            raise ValueError("no pointer")
        clicked.append(match)

    monkeypatch.setattr(TargetResolver, "several_results", matches)
    monkeypatch.setattr(MouseActionExecutor, "_click_once", click)
    run = Run()
    outcome = run(action("CLICK", None, target=plain_image("x")))
    assert "1 of 3 matches were clicked" in str(outcome.error)
    assert run(action("CLICK", None, target=plain_image("y"))).success
    assert clicked == ["x1", "y1", "y2", "y3"]


@pytest.fixture
def slow_look(monkeypatch: pytest.MonkeyPatch) -> None:
    """A look for "there" takes three seconds and finds it, one for "gone" never does."""

    async def look(self: TargetResolver, target: Any, *_: Any) -> Any:
        if target.image_ids == ["gone"]:
            return None
        self.context.time.wait(3)
        return SimpleNamespace(matches=[1])

    async def place(*_: Any) -> Any:
        return SimpleNamespace(x=1, y=1)

    monkeypatch.setattr(TargetResolver, "_look", look)
    monkeypatch.setattr(TargetResolver, "screen_point", place)


@pytest.mark.parametrize("options", [{}, {"timeout": 4000}])
def test_a_search_after_another_has_only_the_time_that_is_left(
    slow_look: None, options: dict[str, Any]
):
    run = Run()
    drag = action(
        "DRAG",
        5000,
        source=plain_image("there", **options),
        destination=plain_image("gone", timeout=5000),
    )
    assert "in the 2000 ms that the timeout of the action left" in str(run(drag).error)
    assert run.time.elapsed == 5.0


def test_the_wait_of_a_retry_does_not_count_from_the_first_attempt(
    monkeypatch: pytest.MonkeyPatch,
):
    run = Run()
    allowed: list[float] = []

    async def attempt(*_: Any) -> bool:
        run.time.wait(2)
        if run.time.elapsed > 2:
            allowed.append(run.executor.context.time_allowed(9))
        return False

    monkeypatch.setattr(run.executor, "_delegate_to_executor", attempt)
    run(action("WAIT", 9000, retries=1))
    assert allowed == [9 - run.time.elapsed]


@pytest.fixture
def still_there(monkeypatch: pytest.MonkeyPatch) -> None:
    async def resolve(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(success=True, matches=[1])

    monkeypatch.setattr(TargetResolver, "resolve", resolve)


@pytest.fixture
def navigation(monkeypatch: pytest.MonkeyPatch) -> list[Run]:
    """GO_TO_STATE runs a transition that waits five seconds, in the run put in here."""
    runs: list[Run] = []

    async def navigate(*_args: Any, **_kwargs: Any) -> bool:
        return (await runs[0].executor.run_action(waiting("t", 5000))).success

    monkeypatch.setattr(navigation_api, "open_states_async", navigate)
    return runs


REPEATED = {"enabled": True, "maxRepeats": 5, "delay": 1000}
ENDED_BY_A_TIMEOUT = {
    "wait": (
        {"act": "WAIT", "waitFor": "time", "duration": 5000},
        "the timeout ended the wait after 500 of 5000 ms",
    ),
    "search": (
        {"act": "CLICK", "target": plain_image("desktop", timeout=5000)},
        "in the 500 ms that the timeout of the action left",
    ),
    "search for several": (
        {"act": "CLICK", "target": plain_image("desktop", timeout=5000, maxMatchesToActOn=2)},
        "in the 500 ms that the timeout of the action left",
    ),
    "vanish": (
        {"act": "VANISH", "target": plain_image("desktop"), "maxWaitTime": 5000},
        "the target is still there after 0.5s",
    ),
    "repetition": (
        {"act": "RUN_WORKFLOW", "workflowId": "quick", "repetition": REPEATED},
        "the timeout ended the repetition after 1 of 6 runs",
    ),
    "repetition until success": (
        {
            "act": "RUN_WORKFLOW",
            "workflowId": "failing",
            "repetition": REPEATED | {"untilSuccess": True},
        },
        "the timeout ended the repetition after 1 of 6 runs; run 1 of 6",
    ),
    "called workflow": (
        {"act": "RUN_WORKFLOW", "workflowId": "slow"},
        "workflow 'slow': action 'in-slow' failed: the timeout ended the wait",
    ),
    "loop": (
        {"act": "LOOP", "loopType": "FOR", "iterations": 9, "actions": ["100 ms"]},
        "the timeout ended the loop after 5 of 9 iterations",
    ),
    "matches": (
        {
            "act": "LOOP",
            "loopType": "FOREACH",
            "collection": {"type": "matches", "target": plain_image("desktop", timeout=5000)},
            "actions": ["100 ms"],
        },
        "the timeout ended the search for the matches after 500 ms",
    ),
    "if": (
        {
            "act": "IF",
            "condition": {"type": "expression", "expression": "True"},
            "thenActions": ["5 s"],
        },
        "action '5 s' failed: the timeout ended the wait",
    ),
    "try": (
        {"act": "TRY_CATCH", "tryActions": ["5 s"]},
        "action '5 s' failed: the timeout ended the wait",
    ),
    "navigation": (
        {"act": "GO_TO_STATE", "stateIds": ["s"]},
        "Navigation failed to reach target states",
    ),
}


def called_workflow(name: str, *actions: Action) -> Workflow:
    steps = zip(actions, actions[1:], strict=False)
    return Workflow(
        id=name,
        name=name,
        version="1.0",
        format="graph",
        actions=list(actions),
        connections={a.id: {"main": to(b.id)} for a, b in steps},
    )


@pytest.fixture
def runner(
    request: pytest.FixtureRequest, looks: list[str], navigation: list[Run]
) -> Any:
    """Builds a Run with these actions and all that ENDED_BY_A_TIMEOUT refers to."""
    if "vanish" in request.node.callspec.id:
        request.getfixturevalue("still_there")

    def build(*nested: Action) -> Run:
        run = Run(
            waiting("100 ms", 100),
            waiting("5 s", 5000),
            *nested,
            quick=called_workflow("quick", setting("in-quick")),
            slow=called_workflow("slow", waiting("in-slow", 5000)),
            failing=called_workflow(
                "failing", waiting("none", 5, execution={"timeout": 1})
            ),
        )
        config = run.executor.context.config
        config.state_map = {"s": SimpleNamespace(name="s", identifying_images=[])}
        run.executor.context.state_executor = SimpleNamespace()
        navigation.append(run)
        return run

    return build


def ended_early(kind: str, timeout: int | None, retries: int = 0) -> Action:
    config = dict(ENDED_BY_A_TIMEOUT[kind][0])
    act = action(config.pop("act"), timeout, retries=retries, **config)
    return act.model_copy(update={"id": "x"})


KINDS = pytest.mark.parametrize("kind", ENDED_BY_A_TIMEOUT)


@KINDS
@pytest.mark.parametrize("own", [None, 9000, 500])
@pytest.mark.parametrize("retries", [0, 3])
def test_what_the_timeout_of_the_loop_ends_makes_the_loop_fail(
    runner: Any, kind: str, own: int | None, retries: int
):
    run = runner(ended_early(kind, own, retries))
    outcome = run(loop(500, "x", iterations=1, breakOnError=False))
    assert not outcome.success
    assert "the timeout ended the loop in iteration 1 of 1: action 'x' failed" in str(
        outcome.error
    )
    assert ENDED_BY_A_TIMEOUT[kind][1] in str(outcome.error)
    assert run.time.elapsed <= 0.505


@KINDS
@pytest.mark.parametrize("around", [None, 9000])
def test_what_its_own_timeout_ends_is_an_ordinary_failure_in_a_loop(
    runner: Any, kind: str, around: int | None
):
    run = runner(ended_early(kind, 500), setting("n"))
    outcome = run(loop(around, "x", "n", iterations=2, breakOnError=False))
    assert outcome.success
    failures = [failure["error"] for failure in outcome.tolerated if failure["action_id"] == "x"]
    assert len(failures) == 2
    assert all(ENDED_BY_A_TIMEOUT[kind][1] in failure for failure in failures)
    assert was_set(run, "n")


@KINDS
def test_what_has_no_time_left_in_finally_actions_makes_the_action_fail(
    runner: Any, kind: str
):
    late = Action(id="late", type="KEY_PRESS", config={"keys": ["a"]})
    run = runner(late, ended_early(kind, None), setting("n"))

    async def press(*_: Any) -> bool:
        run.time.wait(1)
        return True

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(KeyboardActionExecutor, "execute", press)
        outcome = run(guarded("late", timeout=1000, finallyActions=["x", "n"]))
    assert not outcome.success
    assert not outcome.goes_on
    assert "action 'x' failed" in str(outcome.error)
    assert was_set(run, "n")


@pytest.mark.parametrize("signal", [None, "BREAK"])
def test_a_tolerant_loop_in_finally_actions_fails_if_its_wait_is_cut_short(
    signal: str | None,
):
    release = {"finallyActions": ["signal"]} if signal else {}
    run = Run(
        waiting("t", 600),
        waiting("w", 5000),
        Action(id="signal", type=signal or "WAIT", config={}),
        guarded("w", **release),
        loop(None, "try", iterations=1, breakOnError=False),
    )
    outer = guarded("t", timeout=1000, finallyActions=["a"])
    outcome = run(outer.model_copy(update={"id": "outer"}))
    assert not outcome.success
    assert "action 'w' failed: the timeout ended the wait after 400 of 5000 ms" in str(
        outcome.error
    )


@pytest.mark.parametrize("breaks", [True, False])
@pytest.mark.parametrize("around", [None, 9000])
def test_a_signal_does_not_carry_the_inner_timeout_to_the_loop(
    breaks: bool, around: int | None
):
    run = Run(
        waiting("w", 5000),
        Action(id="signal", type="BREAK" if breaks else "CONTINUE", config={}),
        guarded("w", timeout=500, finallyActions=["signal"]),
    )
    outcome = run(loop(around, "try", iterations=3, breakOnError=False))
    assert run.time.elapsed == 0.5
    if breaks:
        assert outcome.success
    else:
        # As after any failure before a CONTINUE in finallyActions
        assert "action: action 'try' failed: action 'w' failed" in str(outcome.error)
        assert "ended the loop" not in str(outcome.error)


@pytest.mark.parametrize("signal", ["BREAK", "CONTINUE"])
def test_a_signal_in_finally_actions_does_not_make_up_for_the_timeout_of_the_loop(
    signal: str,
):
    run = Run(
        waiting("w", 5000),
        Action(id="signal", type=signal, config={}),
        guarded("w", finallyActions=["signal"]),
    )
    outcome = run(loop(500, "try", iterations=3, breakOnError=False))
    assert not outcome.success
    assert "the timeout ended the wait after 500 of 5000 ms" in str(outcome.error)


def repeating(workflow_id: str, **more: Any) -> Action:
    repetition = {"enabled": True, "maxRepeats": 4, **more}
    return Action(
        id=f"call {workflow_id}",
        type="RUN_WORKFLOW",
        config={"workflowId": workflow_id, "repetition": repetition},
        execution={"continueOnError": True},
    )


def test_no_run_starts_after_one_that_was_cut_short():
    """The inner repetition has no time for its delay, but there is some left."""
    run = Run(
        repeating("outer"),
        outer=called_workflow("outer", waiting("w", 100), repeating("inner", delay=5000)),
        inner=called_workflow("inner", setting("n")),
    )
    outcome = run(loop(1000, "call outer", iterations=1, breakOnError=False))
    assert run.time.elapsed == 0.1
    assert not outcome.success
    assert "the timeout ended the loop in iteration 1 of 1" in str(outcome.error)
    assert "run 1 of 5: workflow 'outer': action 'call inner' failed" in str(outcome.error)


@pytest.mark.parametrize(
    "nest",
    [
        {
            "act": "IF",
            "condition": {"type": "expression", "expression": "True"},
            "thenActions": ["k", "w"],
        },
        {"act": "TRY_CATCH", "tryActions": ["k", "w"]},
    ],
)
def test_the_body_of_an_action_names_what_the_timeout_cut_short(
    failing: Action, nest: dict[str, Any]
):
    tolerant = Action(
        id="k", type="KEY_PRESS", config=failing.config, execution={"continueOnError": True}
    )
    config = dict(nest)
    outcome = Run(tolerant, waiting("w", 5000))(action(config.pop("act"), 3000, **config))
    assert "action 'w' failed: the timeout ended the wait after 2000 of 5000 ms (and 1 more)" in str(
        outcome.error
    )


def test_what_cut_an_attempt_short_is_not_said_of_the_next_one(
    monkeypatch: pytest.MonkeyPatch,
):
    run = Run()
    context = run.executor.context
    context.limit_waits(90_000)
    attempts: list[int] = []

    async def attempt(*_: Any) -> bool:
        attempts.append(1)
        if len(attempts) == 1:
            context.cut_short = True
        return False

    monkeypatch.setattr(run.executor, "_delegate_to_executor", attempt)
    outcome = run(action("WAIT", None, retries=1))
    assert len(attempts) == 2
    assert not outcome.cut_short
    assert not outcome.halted


def test_what_cut_an_action_short_is_not_said_of_an_invalid_one_after_it():
    invalid = Action(id="invalid", type="WAIT", config={"waitFor": 5})
    run = Run(waiting("t", 5000), waiting("w", 5000), invalid)
    outcome = run(guarded("t", timeout=1000, finallyActions=["w", "invalid"]))
    assert outcome.children["w"].outcome.cut_short
    assert "Validation failed" in str(outcome.children["invalid"].outcome.error)
    assert not outcome.children["invalid"].outcome.cut_short


def test_what_a_stop_kept_from_starting_was_not_cut_short_by_a_timeout():
    run = Run()
    run.executor.context.stop_event.set()
    outcome = run(waiting("w", 1))
    assert outcome.halted
    assert not outcome.cut_short


def test_an_inner_timeout_is_not_taken_for_that_of_the_loop(failing: Action):
    run = Run(
        waiting("w", 5000, execution={"timeout": 500}),
        failing,
        guarded("w", catchActions=["k"]),
    )
    outcome = run(loop(1200, "try", iterations=1, breakOnError=False))
    assert outcome.success
    assert run.time.elapsed == 1.5
    assert "no keyboard" in outcome.tolerated[-1]["error"]


def test_the_error_names_the_action_that_the_timeout_cut_short(failing: Action):
    run = Run(failing, waiting("w", 5000))
    outcome = run(loop(3000, "k", "w", iterations=1, breakOnError=False))
    assert str(outcome.error).endswith(
        "the timeout ended the loop in iteration 1 of 1: action 'w' failed: "
        "the timeout ended the wait after 2000 of 5000 ms"
    )
    assert [failure["action_id"] for failure in outcome.tolerated] == ["k"]


def test_a_called_workflow_names_the_action_that_the_timeout_cut_short(failing: Action):
    tolerant = Action(
        id="k", type="KEY_PRESS", config=failing.config, execution={"continueOnError": True}
    )
    run = Run(w=called_workflow("w", tolerant, waiting("cut", 5000)))
    outcome = run(action("RUN_WORKFLOW", 3000, workflowId="w"))
    assert "workflow 'w': action 'cut' failed: the timeout ended the wait" in str(
        outcome.error
    )


def test_a_repetition_names_the_run_that_the_timeout_cut_short():
    runs = [
        ActionOutcome(success=False, error=ValueError("no keyboard"), goes_on=True),
        ActionOutcome(success=False, error=ValueError("out of time"), cut_short=True),
    ]
    run = Run(w=called_workflow("w", setting("n")))

    async def once(*_: Any) -> ActionOutcome:
        return runs.pop(0)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(NavigationActionExecutor, "_execute_workflow_once", once)
        repetition = {"enabled": True, "maxRepeats": 1}
        outcome = run(action("RUN_WORKFLOW", 1000, workflowId="w", repetition=repetition))
    assert "run 2 of 2: out of time (2 runs failed)" in str(outcome.error)


def test_the_error_of_catch_actions_names_what_the_timeout_cut_short():
    run = Run(waiting("w", 5000), setting("c"))
    outcome = run(guarded("w", timeout=1000, catchActions=["c"]))
    assert "action 'w' failed: the timeout ended the wait after 1000 of 5000 ms" in str(
        outcome.error
    )
    assert "action 'c' failed: not started" in str(outcome.error)


def test_an_action_after_finally_actions_does_not_start_after_the_timeout(
    monkeypatch: pytest.MonkeyPatch,
):
    press = Action(id="late", type="KEY_PRESS", config={"keys": ["a"]})
    run = Run(press, setting("f"), setting("n"), guarded("late", finallyActions=["f"]))

    async def late(*_: Any) -> bool:
        run.time.wait(1)
        return True

    monkeypatch.setattr(KeyboardActionExecutor, "execute", late)
    assert not run(loop(1000, "try", "n", iterations=1)).success
    assert was_set(run, "f")
    assert not was_set(run, "n")


def test_catch_actions_inside_finally_actions_start_after_the_timeout():
    run = Run(
        waiting("t", 5000), waiting("w", 1), setting("c"), guarded("w", catchActions=["c"])
    )
    outer = guarded("t", timeout=1000, finallyActions=["try"])
    assert not run(outer.model_copy(update={"id": "outer"})).success
    assert was_set(run, "c")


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
