"""Control flow sees what its nested actions do: variables, and the matches it loops over."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from qontinui.action_executors.delegating_executor import ActionOutcome, DelegatingActionExecutor
from qontinui.actions.find import FindAction
from qontinui.config import Action
from qontinui.config.models.nesting import ActionIndex
from qontinui.model.match import Match

from .test_mouse_targets import (
    FakeMouse,
    configure,
    desktop,
    files,
    match_at,
    plain_image,
    register_linked,
    rig,
    state_image,
    state_model,
)

__all__ = ["configure", "desktop", "files", "rig", "state_model"]

SCOPES = pytest.mark.parametrize("scope", ["local", "process", "global"])

Spec = tuple[str, dict[str, Any]]


def set_to(name: str, expression: str, scope: str = "local") -> Spec:
    source = {"type": "expression", "expression": expression}
    return "SET_VARIABLE", {"variableName": name, "valueSource": source, "scope": scope}


def when(name: str, operator: str, value: Any) -> dict[str, Any]:
    return {
        "type": "variable",
        "variableName": name,
        "operator": operator,
        "expectedValue": value,
    }


def loop(loop_type: str, *body: str, **config: Any) -> Spec:
    return "LOOP", {"loopType": loop_type, "actions": list(body), "maxIterations": 6} | config


class Run:
    """Actions of one configuration, run through DelegatingActionExecutor."""

    def __init__(self, **specs: Spec) -> None:
        self.actions = {
            i: Action(id=i, type=action_type, config=config)
            for i, (action_type, config) in specs.items()
        }
        self.executor = DelegatingActionExecutor(
            SimpleNamespace(
                action_index=ActionIndex(
                    [SimpleNamespace(id="main", actions=list(self.actions.values()))]
                ),
            )
        )
        self.variables = self.executor.variable_context
        self.events: list[dict[str, Any]] = []
        self.executor._emit_event = lambda _name, data: self.events.append(data)  # type: ignore[method-assign]

    def run(self, action_id: str) -> ActionOutcome:
        return asyncio.run(self.executor.run_action(self.actions[action_id]))

    def scope(self, name: str) -> dict[str, Any]:
        """The variable's value in each scope that has it."""
        scopes = {
            "local": self.variables.local_vars,
            "process": self.variables.process_vars,
            "global": self.variables.global_vars,
        }
        return {scope: held[name] for scope, held in scopes.items() if name in held}

    def iterations(self, loop_id: str) -> list[int]:
        return [
            e["iterations_completed"]
            for e in self.events
            if e["action_id"] == loop_id and "iterations_completed" in e
        ]


LOOPS = pytest.mark.parametrize(
    "loop_type, config",
    [
        ("FOR", {"iterations": 5}),
        ("WHILE", {"condition": {"type": "expression", "expression": "True"}}),
        ("FOREACH", {"collection": {"type": "range", "end": 5}}),
    ],
    ids=["for", "while", "foreach"],
)


@SCOPES
@LOOPS
def test_break_sees_a_variable_the_body_set(loop_type: str, config: dict[str, Any], scope: str):
    run = Run(
        loop=loop(loop_type, "count", "stop", **config),
        count=set_to("x", "x + 1", scope),
        stop=("BREAK", {"condition": when("x", "==", 2)}),
    )
    run.variables.set("x", 0, scope)

    assert run.run("loop").success

    assert run.iterations("loop") == [2]
    assert run.scope("x") == {scope: 2}


@LOOPS
def test_break_sees_a_variable_that_did_not_exist(loop_type: str, config: dict[str, Any]):
    run = Run(
        loop=loop(loop_type, "set", "stop", **config),
        set=set_to("x", "1", "global"),
        stop=("BREAK", {"condition": when("x", "==", 1)}),
    )
    assert run.run("loop").success
    assert run.iterations("loop") == [1]
    assert run.scope("x") == {"global": 1}


@SCOPES
@pytest.mark.parametrize(
    "condition",
    [when("x", "<", 3), {"type": "expression", "expression": "x < 3"}],
    ids=["variable", "expression"],
)
def test_while_ends_when_its_body_makes_the_condition_false(condition: dict[str, Any], scope: str):
    run = Run(
        loop=loop("WHILE", "count", condition=condition),
        count=set_to("x", "x + 1", scope),
    )
    run.variables.set("x", 0, scope)

    assert run.run("loop").success

    assert run.iterations("loop") == [3]
    assert run.scope("x") == {scope: 3}


@SCOPES
@pytest.mark.parametrize(
    "nest",
    [
        ("IF", {"condition": when("x", "==", 1), "thenActions": ["seen"], "elseActions": []}),
        ("SWITCH", {"expression": "x", "cases": [{"value": 1, "actions": ["seen"]}]}),
        ("TRY_CATCH", {"tryActions": ["check"]}),
    ],
    ids=["if", "switch", "try"],
)
def test_a_nested_branch_sees_a_variable_the_body_set(nest: Spec, scope: str):
    run = Run(
        loop=loop("FOR", "set", "nest", iterations=1),
        set=set_to("x", "1", scope),
        nest=nest,
        check=("IF", {"condition": when("x", "==", 1), "thenActions": ["seen"]}),
        seen=set_to("y", "x + 10", scope),
    )
    run.variables.set("x", 0, scope)

    assert run.run("loop").success

    assert run.scope("x") == {scope: 1}
    assert run.scope("y") == {scope: 11}


@SCOPES
@pytest.mark.parametrize(
    "branch",
    [
        ("IF", {"condition": when("x", "==", 0), "thenActions": ["set", "check"]}),
        ("SWITCH", {"expression": "x", "cases": [{"value": 0, "actions": ["set", "check"]}]}),
        ("TRY_CATCH", {"tryActions": ["set", "check"]}),
        ("TRY_CATCH", {"tryActions": ["bad"], "catchActions": ["set", "check"]}),
        ("TRY_CATCH", {"tryActions": ["set"], "finallyActions": ["check"]}),
    ],
    ids=["if", "switch", "try", "catch", "finally"],
)
def test_a_branch_sees_what_its_own_actions_set(branch: Spec, scope: str):
    run = Run(
        branch=branch,
        set=set_to("x", "1", scope),
        check=("IF", {"condition": when("x", "==", 1), "thenActions": ["seen"]}),
        seen=set_to("y", "x + 10", scope),
        bad=set_to("z", "1 / 0"),
    )
    run.variables.set("x", 0, scope)

    assert run.run("branch").success

    assert run.scope("x") == {scope: 1}
    assert run.scope("y") == {scope: 11}


def test_a_catch_sees_the_error_variable():
    run = Run(
        **{
            "try": (
                "TRY_CATCH",
                {"tryActions": ["bad"], "catchActions": ["keep"], "errorVariable": "error"},
            )
        },
        bad=set_to("z", "1 / 0"),
        keep=set_to("failed", "error['details'][0]['action_id']"),
    )
    assert run.run("try").success
    assert run.variables.get("failed") == "bad"


@SCOPES
def test_nested_loops_share_their_variables(scope: str):
    run = Run(
        outer=loop("FOR", "inner", "stop", iterations=5, iteratorVariable="i"),
        inner=loop("WHILE", "count", condition=when("n", "<", 3), iteratorVariable="j"),
        count=set_to("n", "n + 1", scope),
        stop=("BREAK", {"condition": when("n", "==", 3)}),
    )
    run.variables.set("n", 0, scope)

    assert run.run("outer").success

    assert run.iterations("inner") == [3]
    assert run.iterations("outer") == [1]
    assert run.scope("n") == {scope: 3}
    assert (run.scope("i"), run.scope("j")) == ({"local": 0}, {"local": 2})


def test_control_flow_changes_no_scope_by_itself():
    run = Run(
        loop=loop("FOR", "if", iterations=2, iteratorVariable="i"),
        **{"if": ("IF", {"condition": when("g", "==", 1), "thenActions": ["local"]})},
        local=set_to("l", "g + p"),
    )
    run.variables.set("g", 1, "global")
    run.variables.set("p", 2, "process")

    assert run.run("loop").success

    assert run.variables.local_vars == {"i": 1, "l": 3}
    assert run.variables.process_vars == {"p": 2}
    assert run.variables.global_vars == {"g": 1}


def test_a_variable_the_body_deletes_stays_deleted(monkeypatch: pytest.MonkeyPatch):
    run = Run(loop=loop("FOR", "delete", iterations=1), delete=("WAIT", {}))
    run.variables.set("x", 1)
    delegate = run.executor._delegate_to_executor

    async def delete(action: Action, config: Any) -> bool:
        if action.id == "delete":
            return run.variables.delete("x")
        return await delegate(action, config)

    monkeypatch.setattr(run.executor, "_delegate_to_executor", delete)

    assert run.run("loop").success
    assert not run.variables.exists("x")


# FOREACH over the matches of a target


class Screen:
    """Answers every search with the matches of the image, and records its options."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, run: Run, **found: list[Match]) -> None:
        self.searches: list[tuple[Any, ...]] = []
        self.errors: dict[str, str] = {}
        self.limit_reached = False
        self.mouse = FakeMouse()
        run.executor.context.mouse = self.mouse
        run.executor.context.time = SimpleNamespace(wait=lambda _s: None)

        async def find(_self: Any, pattern: Any, options: Any) -> Any:
            regions = [(r.x, r.y, r.width, r.height) for r in options.search_regions]
            search = (pattern.name, options.similarity, options.monitor_index, regions)
            self.searches.append(search)
            matches = found.get(pattern.name, [])
            error = self.errors.get(pattern.name)
            return SimpleNamespace(
                found=bool(matches),
                matches=matches if options.find_all else matches[:1],
                debug_data={"error": error} if error else None,
                limit_reached=self.limit_reached,
            )

        monkeypatch.setattr(FindAction, "find", find)


def foreach_match(target: dict[str, Any] | None, *body: str, **config: Any) -> Spec:
    collection = {"type": "matches"} | ({"target": target} if target else {})
    return loop("FOREACH", *body, collection=collection, iteratorVariable="m", **config)


CLICK_IT: Spec = ("CLICK", {"target": {"type": "lastFindResult"}})


def three() -> list[Match]:
    return [match_at(10 * n, 20 * n, score=1 - n / 10) for n in (1, 2, 3)]


def test_foreach_acts_on_every_match(monkeypatch: pytest.MonkeyPatch):
    run = Run(
        loop=foreach_match(plain_image("desktop"), "click", "add"),
        click=CLICK_IT,
        add=set_to("seen", "seen + [[m['x'], m['y'], m['width'], m['height'], m['score']]]"),
    )
    run.executor.context.monitor_index = 1  # the primary, whose origin is (0, 0)
    run.variables.set("seen", [])
    screen = Screen(monkeypatch, run, desktop=three())

    assert run.run("loop").success

    assert run.iterations("loop") == [3]
    assert screen.mouse.moves == [(10, 20), (20, 40), (30, 60)]
    assert run.variables.get("seen") == [
        [10, 20, 10, 10, 0.9],
        [20, 40, 10, 10, 0.8],
        [30, 60, 10, 10, 0.7],
    ]


def test_foreach_clicks_on_the_monitor_it_searched(monkeypatch: pytest.MonkeyPatch):
    # The iterator variable is where that monitor's click goes too
    run = Run(
        loop=foreach_match(plain_image("on-left"), "click", "add"),
        click=CLICK_IT,
        add=set_to("seen", "seen + [[m['x'], m['y']]]"),
    )
    run.variables.set("seen", [])
    screen = Screen(monkeypatch, run, **{"on-left": three()})

    assert run.run("loop").success

    assert [s[2] for s in screen.searches] == [0]
    assert screen.mouse.moves == [(-1910, 720), (-1900, 740), (-1890, 760)]
    assert run.variables.get("seen") == [[-1910, 720], [-1900, 740], [-1890, 760]]


def test_a_search_in_the_body_does_not_change_the_next_match(monkeypatch: pytest.MonkeyPatch):
    run = Run(
        loop=foreach_match(plain_image("desktop"), "click", "other", breakOnError=False),
        click=CLICK_IT,
        other=("FIND", {"target": plain_image("off-screen")}),
    )
    run.executor.context.monitor_index = 1
    screen = Screen(monkeypatch, run, desktop=three())
    run.run("loop")
    assert screen.mouse.moves == [(10, 20), (20, 40), (30, 60)]


@pytest.mark.parametrize(
    "options",
    [{}, {"similarity": 0.4}, {"searchRegions": [{"x": 1, "y": 2, "width": 30, "height": 40}]}],
    ids=["configured", "similarity", "region"],
)
def test_foreach_searches_as_find_does(
    monkeypatch: pytest.MonkeyPatch, configure: Any, rig: Any, options: dict[str, Any]
):
    configure(
        state_image(
            "button", "light", {"imageId": "dark", "similarity": 0.55}, threshold=0.6, monitors=[0]
        )
    )
    target = plain_image("button", **options)
    run = Run(loop=foreach_match(target), find=("FIND", {"target": target}))
    run.executor.context.config = SimpleNamespace(
        **vars(rig.context.config) | {"action_index": run.executor.context.config.action_index}
    )
    screen = Screen(monkeypatch, run)

    run.run("find")
    searched_by_find = screen.searches.copy()
    screen.searches.clear()
    assert run.run("loop").success

    assert screen.searches == searched_by_find
    assert [s[0] for s in screen.searches] == ["light", "dark"]


@pytest.mark.parametrize(
    "options, acts",
    [({}, False), ({"maxMatches": 0}, False), ({"maxMatches": 4}, False), ({"maxMatches": 3}, True), ({"maxMatches": 2}, True)],
)
def test_foreach_refuses_to_leave_out_matches(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], acts: bool
):
    run = Run(loop=foreach_match(plain_image("desktop", **options), "click"), click=CLICK_IT)
    screen = Screen(monkeypatch, run, desktop=three())
    screen.limit_reached = True

    outcome = run.run("loop")

    assert outcome.success is acts
    assert bool(screen.mouse.moves) is acts
    if not acts:
        assert "more than the 3 matches that a search returns" in str(outcome.error)


@pytest.mark.parametrize("kind", ["region", "location"])
@pytest.mark.parametrize("monitors, searched, top", [([0], 0, 700), ([0, 1], None, 0)])
def test_foreach_acts_on_a_place_in_every_match_of_its_image(
    monkeypatch: pytest.MonkeyPatch,
    configure: Any,
    rig: Any,
    kind: str,
    monitors: list[int],
    searched: int | None,
    top: int,
):
    configure(state_image("button", "light", monitors=monitors))
    target = register_linked(kind, "button", offset_x=3)
    run = Run(loop=foreach_match(target, "click"), click=CLICK_IT)
    run.executor.context.config = SimpleNamespace(
        **vars(rig.context.config) | {"action_index": run.executor.context.config.action_index}
    )
    run.executor.context.monitor_index = 1
    screen = Screen(monkeypatch, run, light=three())

    assert run.run("loop").success

    assert [s[2] for s in screen.searches] == [searched]
    assert screen.mouse.moves == [(-1907, top + 20), (-1897, top + 40), (-1887, top + 60)]


def test_foreach_takes_as_many_matches_as_it_asks_for(monkeypatch: pytest.MonkeyPatch):
    run = Run(loop=foreach_match(plain_image("desktop", maxMatches=2)))
    Screen(monkeypatch, run, desktop=three())
    assert run.run("loop").success
    assert run.iterations("loop") == [2]


@pytest.mark.parametrize("options, iterations", [({}, 3), ({"maxMatches": 2}, 2)])
def test_foreach_takes_every_match_of_a_state_image(
    monkeypatch: pytest.MonkeyPatch,
    configure: Any,
    rig: Any,
    options: dict[str, Any],
    iterations: int,
):
    configure(state_image("button", "light"))
    target = {"type": "stateImage", "imageIds": ["button"], "searchOptions": options}
    run = Run(loop=foreach_match(target))
    run.executor.context.config = SimpleNamespace(
        **vars(rig.context.config) | {"action_index": run.executor.context.config.action_index}
    )
    screen = Screen(monkeypatch, run, light=three())
    screen.limit_reached = iterations == 2  # As the error of the loop advises

    assert run.run("loop").success

    assert run.iterations("loop") == [iterations]


def test_foreach_fails_when_the_safety_limit_leaves_out_matches(monkeypatch: pytest.MonkeyPatch):
    run = Run(loop=foreach_match(plain_image("desktop"), maxIterations=2))
    Screen(monkeypatch, run, desktop=three())

    outcome = run.run("loop")

    assert "cut short after 2 iterations" in str(outcome.error)
    assert run.iterations("loop") == [2]


def test_foreach_over_the_last_find_result(monkeypatch: pytest.MonkeyPatch):
    run = Run(
        find=("FIND", {"target": plain_image("desktop", maxMatches=9)}),
        loop=foreach_match({"type": "lastFindResult"}),
    )
    Screen(monkeypatch, run, desktop=three())
    assert run.run("find").success
    assert run.run("loop").success
    assert run.iterations("loop") == [3]


def test_foreach_without_a_match_does_nothing(monkeypatch: pytest.MonkeyPatch):
    run = Run(loop=foreach_match(plain_image("desktop"), "click"), click=CLICK_IT)
    screen = Screen(monkeypatch, run)
    assert run.run("loop").success
    assert run.iterations("loop") == [0]
    assert screen.mouse.log == []


@pytest.mark.parametrize(
    "target, why",
    [
        (plain_image("desktop"), "capture broke"),
        (plain_image("no-such-image"), "No image file"),
        ({"type": "currentPosition"}, "Unsupported target type"),
        ({"type": "lastFindResult"}, "there is none"),
        (None, "requires 'target'"),
    ],
    ids=["capture", "no-file", "unsupported", "no-last-result", "no-target"],
)
def test_foreach_fails_when_the_search_could_not_run(
    monkeypatch: pytest.MonkeyPatch, target: dict[str, Any] | None, why: str
):
    run = Run(loop=foreach_match(target))
    Screen(monkeypatch, run).errors = {"desktop": "capture broke"}

    assert not run.run("loop").success

    assert any(why in str(e.get("errors")) for e in run.events)
    assert run.iterations("loop") == [0]
