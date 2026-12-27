"""Workflows that look for a text follow the same rules as those that look for images."""

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from qontinui.json_executor import JSONRunner
from qontinui.wrappers.time_wrapper import TimeWrapper

from ..action_executors.test_text_targets import Screen, screen
from ..cli.test_cli_execution import FakeInput, mouse, to, workflow
from .test_action_environment import code, errors_of, load, steps

__all__ = ["load", "mouse", "screen"]

Load = Callable[..., JSONRunner]
Spec = dict[str, Any]

OK: Spec = {"type": "text", "text": "OK"}
STRING: Spec = {"type": "stateString", "stateId": "s", "stringIds": ["ok-string"]}
STATES = [
    {
        "id": "s",
        "name": "Dialog",
        "isInitial": True,
        "strings": [{"id": "ok-string", "name": "ok", "value": "OK"}],
    }
]
TARGETS = pytest.mark.parametrize("target", [OK, STRING], ids=["text", "string"])


def act(action_type: str, action_id: str = "a", **config: Any) -> Spec:
    return {"id": action_id, "type": action_type, "config": config}


def for_each(target: Spec, *body: str) -> Spec:
    collection = {"type": "matches", "target": target}
    return act(
        "LOOP",
        "loop",
        loopType="FOREACH",
        collection=collection,
        iteratorVariable="m",
        actions=list(body),
    )


def three(screen: Screen) -> None:
    for n in (1, 2, 3):
        screen.write(f"OK {n}", 100, 100 * n)


@TARGETS
def test_a_text_that_is_not_there_is_named_and_looked_for_again(
    load: Load,
    screen: Screen,
    mouse: FakeInput,
    monkeypatch: pytest.MonkeyPatch,
    target: Spec,
):
    monkeypatch.setattr(TimeWrapper, "wait", lambda *_args: True)
    settings = {"execution": {"defaultRetryCount": 2}}
    runner = load(steps(act("CLICK", target=target)), states=STATES, settings=settings)

    [error] = errors_of(runner)

    name = "OK" if target is OK else "ok-string"
    assert f"the {target['type']} target was not found: {name}" in error
    assert len(screen.captured) == 3
    assert mouse.clicks == []


@TARGETS
def test_a_click_is_not_repeated_after_a_screen_that_could_not_be_read(
    load: Load,
    screen: Screen,
    mouse: FakeInput,
    monkeypatch: pytest.MonkeyPatch,
    target: Spec,
):
    monkeypatch.setattr(TimeWrapper, "wait", lambda *_args: True)
    screen.ocr_error = "out of memory"
    settings = {"execution": {"defaultRetryCount": 2}}
    runner = load(steps(act("CLICK", target=target)), states=STATES, settings=settings)

    [error] = errors_of(runner)

    assert "Could not tell whether the text 'OK' is on screen" in error
    assert "out of memory" in error
    assert len(screen.captured) == 1
    assert mouse.clicks == []


@pytest.mark.parametrize("action_type", ["FIND", "VANISH"])
def test_a_search_says_why_the_screen_could_not_be_read(
    load: Load, screen: Screen, action_type: str
):
    screen.ocr_error = "out of memory"
    [error] = errors_of(load(steps(act(action_type, target=OK))))
    assert "out of memory" in error


def test_a_stop_ends_the_wait_for_a_text_to_vanish(
    load: Load, screen: Screen, monkeypatch: pytest.MonkeyPatch
):
    screen.write("OK", 100, 100)
    vanish = act("VANISH", target=OK, maxWaitTime=20_000, pollInterval=20_000)
    runner = load(steps(vanish))
    read = screen.read

    def stop_soon(*args: Any, **kwargs: Any) -> Any:
        threading.Timer(0.2, runner.request_stop).start()
        return read(*args, **kwargs)

    monkeypatch.setattr(screen, "read", stop_soon)
    began = time.monotonic()

    [error] = errors_of(runner)

    assert "a stop was requested" in error
    assert time.monotonic() - began < 10


@TARGETS
def test_foreach_acts_on_every_place_of_a_text(
    load: Load, screen: Screen, mouse: FakeInput, target: Spec
):
    three(screen)
    seen = code("see", "execution_vars.setdefault('seen', []).append(variables['m'])")
    click = act("CLICK", "click", target={"type": "lastFindResult"})
    check = code(
        "check",
        "assert [(m['y'], m['text']) for m in variables['seen']] == "
        "[(110, 'OK'), (210, 'OK'), (310, 'OK')], variables['seen']",
    )
    runner = load(
        workflow(
            for_each(target, "click", "see"),
            seen,
            click,
            check,
            loop={"main": to("check")},
        ),
        states=STATES,
    )

    assert errors_of(runner) == []
    assert [y for _, y in mouse.clicks] == [110, 210, 310]


@TARGETS
@pytest.mark.parametrize("limit, clicks", [(2, 2), (9, 3)])
def test_foreach_takes_as_many_places_of_a_text_as_it_asks_for(
    load: Load,
    screen: Screen,
    mouse: FakeInput,
    caplog: pytest.LogCaptureFixture,
    limit: int,
    clicks: int,
    target: Spec,
):
    three(screen)
    click = act("CLICK", "click", target={"type": "lastFindResult"})
    loop = for_each(target | {"searchOptions": {"maxMatches": limit}}, "click")

    with caplog.at_level(logging.WARNING, "qontinui.action_executors"):
        assert errors_of(load(workflow(loop, click), states=STATES)) == []

    assert len(mouse.clicks) == clicks
    assert "without effect" not in caplog.text


def test_the_strings_of_a_state_are_searched_for_in_the_regions_of_the_action(
    load: Load, screen: Screen, mouse: FakeInput, caplog: pytest.LogCaptureFixture
):
    three(screen)
    region = {"x": -1920, "y": 150, "width": 400, "height": 100}
    options = {"searchRegions": [region], "similarity": 0.9}
    click = act("CLICK", target=STRING | {"searchOptions": options})

    assert errors_of(load(steps(click), states=STATES)) == []

    assert [y for _, y in mouse.clicks] == [210]
    [warning] = [m for m in caplog.messages if "without effect" in m]
    assert warning.endswith(": similarity")


def test_foreach_fails_when_the_screen_could_not_be_read(load: Load, screen: Screen):
    screen.ocr_error = "out of memory"
    [error] = errors_of(load(steps(for_each(OK))))
    assert "out of memory" in error


def test_the_threshold_for_images_does_not_apply_to_texts(load: Load, screen: Screen):
    screen.write("Sign ln", 100, 100, confidence=0.6)
    screen.write("OK", 100, 200, confidence=0.6)
    fuzzy = {"type": "text", "text": "Sign in", "textOptions": {"matchType": "FUZZY"}}
    check = act(
        "IF",
        "if",
        condition={"type": "text_exists", "text": "OK"},
        thenActions=[],
        elseActions=["fail"],
    )
    runner = load(
        workflow(
            act("FIND", "text", target=fuzzy),
            act("FIND", "string", target=STRING),
            check,
            code("fail", "raise ValueError('the condition is false')"),
            text={"main": to("string")},
            string={"main": to("if")},
        ),
        states=STATES,
        settings={"recognition": {"defaultThreshold": 0.99}},
    )

    assert errors_of(runner) == []


def test_code_reads_the_text_that_was_found(load: Load, screen: Screen):
    screen.write("Order 4711", 100, 100)
    find = act(
        "FIND",
        target={"type": "text", "text": r"\d+", "textOptions": {"matchType": "REGEX"}},
    )
    read = "[match] = action_result['matches']\nassert match['text'] == '4711', match"
    runner = load(
        steps(
            find,
            code("read", read, includePreviousResult=True),
        )
    )

    assert errors_of(runner) == []


def test_a_mock_run_reads_no_screen(load: Load, screen: Screen, mouse: FakeInput):
    runner = load(
        steps(act("CLICK", target=OK), for_each(STRING)),
        states=STATES,
        settings={"execution": {"executionMode": "mock"}},
    )

    assert errors_of(runner) == []
    assert screen.captured == []
    assert mouse.clicks == []


@pytest.mark.parametrize("limit, found", [(None, 3), (2, 2)])
def test_find_returns_as_many_matches_as_it_may(
    load: Load, screen: Screen, limit: int | None, found: int
):
    three(screen)
    target = OK | ({"searchOptions": {"maxMatches": limit}} if limit else {})
    read = f"""
assert len(action_result["matches"]) == {found}, action_result
assert action_result["limit_reached"] is {limit is not None}
"""
    runner = load(
        steps(act("FIND", target=target), code("x", read, includePreviousResult=True))
    )
    assert errors_of(runner) == []
