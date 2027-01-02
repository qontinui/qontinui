"""The wait for a target obeys the run that it is part of."""

import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

import pytest
from PIL import Image

from qontinui.action_executors.text_search import TextSearch
from qontinui.actions.find import FindAction, FindOptions
from qontinui.wrappers.time_wrapper import TimeWrapper

from ..cli.test_cli_execution import (
    BUTTON_CENTRE,
    GO_TO_MENU,
    FakeInput,
    FakeScreen,
    click,
    menu_config,
    mouse,
    to,
)
from .test_configuration_settings import (
    BUTTON_TARGET,
    PLACE,
    STATE_IMAGE_TARGET,
    Run,
    Spec,
    action,
    run,
    searches,
    states,
)

__all__ = ["mouse", "run", "searches"]

ABSENT = {"type": "image", "imageIds": ["other"]}


class Clock:
    """Time that passes only by waiting. The button is shown from one second on."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    def now(self) -> datetime:
        return datetime(2026, 1, 1) + timedelta(seconds=sum(self.waits))

    def wait(self, seconds: float, _stop: Any = None) -> bool:
        self.waits.append(seconds)
        return True


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(TimeWrapper, "now", lambda _self: clock.now())
    monkeypatch.setattr(TimeWrapper, "wait", lambda _self, *args: clock.wait(*args))
    shown = FakeScreen.capture_screen
    blank = Image.new("RGB", (800, 600), "grey")
    monkeypatch.setattr(
        FakeScreen,
        "capture_screen",
        lambda self, monitor=None: shown(self, monitor) if sum(clock.waits) >= 1 else blank,
    )
    return clock


def waiting(target: Spec, timeout: int = 60_000, **options: Any) -> Spec:
    return {**target, "searchOptions": {"timeout": timeout, **options}}


def foreach(target: Spec, *body: str) -> Spec:
    collection = {"type": "matches", "target": target}
    return action("LOOP", loopType="FOREACH", collection=collection, actions=list(body))


@pytest.mark.parametrize("target", [BUTTON_TARGET, STATE_IMAGE_TARGET], ids=["image", "stateImage"])
def test_a_click_waits_for_an_image_and_for_one_of_a_state(
    run: Run, mouse: FakeInput, clock: Clock, target: Spec
):
    run(action("CLICK", target=waiting(target)))
    assert mouse.clicks == [BUTTON_CENTRE]
    assert clock.waits[:2] == [0.5, 0.5]


@pytest.mark.parametrize("target", [BUTTON_TARGET, STATE_IMAGE_TARGET], ids=["image", "state"])
def test_foreach_waits_for_the_first_match(run: Run, mouse: FakeInput, clock: Clock, target: Spec):
    run(foreach(waiting(target), "b"), {**click("b", 7)})
    assert mouse.clicks == [(7, 7)]
    assert clock.waits[:2] == [0.5, 0.5]


def test_find_waits_for_the_image_that_a_place_is_linked_to(
    run: Run,
    clock: Clock,
    searches: list[FindOptions],
    caplog: pytest.LogCaptureFixture,
):
    start, menu = states()
    find = action(
        "FIND",
        target={"type": "stateRegion", "regionId": "place"},
        searchOptions={"timeout": 5000, "polling": {"interval": 250}},
    )
    run(find, states=[start, {**menu, "regions": [PLACE]}])
    assert clock.waits == [0.25] * 4
    assert len(searches) == 5
    assert "without effect" not in caplog.text


@pytest.mark.parametrize("timeout, waited", [(1000, [0.7, 0.3]), (None, [0.7, 0.7])])
def test_the_actions_of_a_transition_have_the_timeout_of_the_navigation(
    run: Run, mouse: FakeInput, clock: Clock, timeout: int | None, waited: list[float]
):
    pause = {"type": "WAIT", "config": {"waitFor": "time", "duration": 700}}
    config = menu_config({"id": "x", **pause}, {"id": "y", **pause}, click("z", 5), inline=True)
    opener = config["transitions"][0]["inlineWorkflows"][0]
    opener["connections"] = {"x": {"main": to("y")}, "y": {"main": to("z")}}
    del config["workflows"]
    run({**GO_TO_MENU, "execution": {"timeout": timeout}}, **config)
    assert [round(w, 6) for w in clock.waits if w][:2] == waited
    assert mouse.clicks == ([] if timeout else [(5, 5)])


@pytest.mark.parametrize("act", ["FIND", "CLICK"])
def test_only_an_action_s_own_retry_count_waits_again(
    run: Run,
    clock: Clock,
    searches: list[FindOptions],
    capsys: pytest.CaptureFixture[str],
    act: str,
):
    absent = action(act, target=waiting(ABSENT, timeout=1000))
    settings = {"execution": {"defaultRetryCount": 2}}

    run(absent, settings=settings)
    assert clock.waits == [0.5, 0.5]
    assert len(searches) == 3
    assert "target was not found with a timeout of 1000 ms: other" in capsys.readouterr().out

    clock.waits.clear()
    searches.clear()
    run({**absent, "execution": {"retryCount": 1}}, settings=settings)
    assert clock.waits == [0.5, 0.5, 1, 0.5, 0.5]
    assert len(searches) == 6


@pytest.mark.parametrize("act", ["FIND", "VANISH"])
def test_the_default_retries_do_not_repeat_a_search_without_an_ocr_engine(
    run: Run,
    clock: Clock,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    act: str,
):
    looks: list[str] = []
    find = TextSearch.find

    async def look(self: TextSearch, *args: Any) -> Any:
        looks.append(self._text)
        return await find(self, *args)

    monkeypatch.setattr(TextSearch, "find", look)
    monkeypatch.setitem(sys.modules, "easyocr", None)
    search = action(act, target=waiting({"type": "text", "text": "OK"}))
    settings = {"execution": {"defaultRetryCount": 2}}

    run(search, settings=settings)
    assert (looks, clock.waits) == (["OK"], [])
    assert "EasyOCR is not available" in capsys.readouterr().out

    looks.clear()
    run({**search, "execution": {"retryCount": 1}}, settings=settings)
    assert (looks, clock.waits) == (["OK"] * 2, [1])


def test_a_wait_in_vain_leaves_the_retries_of_the_next_action_alone(
    run: Run, clock: Clock, searches: list[FindOptions]
):
    run(
        action("CLICK", target=waiting(ABSENT, timeout=1000)),
        {**action("CLICK", target=ABSENT), "id": "b"},
        connections={"a": {"main": to("b")}},
        settings={"execution": {"defaultRetryCount": 2, "failureStrategy": "continue"}},
    )
    assert clock.waits == [0.5, 0.5, 1, 1]
    assert len(searches) == 6


def test_the_reason_of_the_last_look_is_in_the_result(
    run: Run, clock: Clock, monkeypatch: pytest.MonkeyPatch
):
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError(f"no screen after {sum(clock.waits)} s")

    monkeypatch.setattr(FakeScreen, "capture_screen", broken)
    for act in ("FIND", "CLICK"):
        clock.waits.clear()
        find = action(act, target=waiting(BUTTON_TARGET, timeout=1000))
        runner = run(find, workflow_runs=False)
        assert runner.config is not None
        summary = runner.execute_workflow(runner.config.workflow_map["wf"])
        [failure] = summary["errors"]
        assert "no screen after 1.0 s" in failure["error"]


WAITS: dict[str, Callable[[Spec], Spec]] = {
    "click": lambda target: action("CLICK", target=target),
    "find": lambda target: action("FIND", target=target),
    "drag": lambda target: action("DRAG", source=BUTTON_TARGET, destination=target),
    "type": lambda target: action("TYPE", text="x", clickTarget=target),
    "foreach": lambda target: foreach(target, "b"),
}


@pytest.mark.parametrize("ending", ["stop", "timeout"])
@pytest.mark.parametrize("wait", WAITS.values(), ids=WAITS.keys())
def test_a_stop_and_the_time_limit_end_a_wait(
    run: Run,
    mouse: FakeInput,
    monkeypatch: pytest.MonkeyPatch,
    wait: Callable[[Spec], Spec],
    ending: str,
):
    stop = threading.Event()
    looks: list[bool] = []
    unlimited: list[float] = []
    find = FindAction.find
    pause = TimeWrapper.wait

    async def recorded(self: FindAction, pattern: Any, options: Any) -> Any:
        looks.append(stop.is_set())
        return await find(self, pattern, options)

    def paused(self: TimeWrapper, seconds: float, given: Any = None) -> bool:
        """Stop the run in the pause between two looks. Skip a pause that ignores its end."""
        if seconds > 2 and ending == "stop":
            stop.set()
        if seconds > 2 and not (stop.is_set() and given is stop):
            unlimited.append(seconds)
            return True
        return pause(self, seconds, given)

    monkeypatch.setattr(FindAction, "find", recorded)
    monkeypatch.setattr(TimeWrapper, "wait", paused)
    target = waiting(ABSENT, polling={"interval": 60_000})
    runner = run(
        wait(target),
        click("b", 7),
        workflow_runs=False,
        connections={"a": {"main": to("b")}},
        settings={"execution": {"defaultRetryCount": 2, "failureStrategy": "continue"}},
    )
    assert runner.config is not None

    began = time.monotonic()
    summary = runner.execute_workflow(
        runner.config.workflow_map["wf"],
        timeout=2 if ending == "timeout" else None,
        stop=stop,
    )

    assert time.monotonic() - began < 20
    assert not summary["success"]
    reason = {"stop": "a stop was requested", "timeout": "the time limit was reached"}
    assert reason[ending] in summary["errors"][0]["error"]
    assert (7, 7) not in mouse.clicks
    assert True not in looks
    assert not unlimited


@pytest.mark.parametrize(
    "searching, names",
    [
        (action("CLICK", target=waiting(BUTTON_TARGET, polling={"interval": 1})), None),
        (foreach(waiting(BUTTON_TARGET, polling={"interval": 1})), None),
        (action("FIND", target=waiting(BUTTON_TARGET, timeout=0)), None),
        (
            action("FIND", target={**BUTTON_TARGET, "searchOptions": {"polling": {"interval": 1}}}),
            "polling",
        ),
        (
            action("VANISH", target=waiting(ABSENT, polling={"interval": 1})),
            "polling, timeout",
        ),
        (
            action(
                "FIND_STATE",
                stateIds=["menu"],
                searchOptions={"timeout": 5, "polling": {"interval": 1}},
            ),
            "polling, timeout",
        ),
        (
            action(
                "FIND",
                target={"type": "coordinates", "coordinates": {"x": 1, "y": 2}},
                searchOptions={"timeout": 5, "polling": {"interval": 1}},
            ),
            "polling, timeout",
        ),
    ],
    ids=["click", "foreach", "zero", "polling-only", "vanish", "find-state", "coordinates"],
)
def test_the_options_of_a_wait_are_named_only_where_nothing_waits(
    run: Run, caplog: pytest.LogCaptureFixture, searching: Spec, names: str | None
):
    run(searching)
    warnings = [m for m in caplog.messages if "without effect" in m]
    assert [w.rsplit(": ", 1)[1] for w in warnings] == ([names] if names else [])
