"""Actions wait for a target as long as the timeout of its search options says.

The clock, the capture and the searches are fakes; no test really waits.
"""

from __future__ import annotations

import asyncio
import importlib.abc
import sys
from collections.abc import Callable
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from qontinui.action_executors.control_flow import ControlFlowExecutorAdapter
from qontinui.action_executors.mouse import MouseActionExecutor
from qontinui.action_executors.text_search import TextSearch
from qontinui.action_executors.vision import VisionActionExecutor
from qontinui.actions.find import FindAction
from qontinui.config import Action, get_typed_config
from qontinui.exceptions import ActionExecutionError, PermanentSearchError

from .test_mouse_targets import (
    Rig,
    desktop,
    image,
    match_at,
    plain_image,
    rig,
    state_model,
)
from .test_text_targets import (
    QUIT,
    SAVE,
    Screen,
    TesseractNotFoundError,
    screen,
    state_string,
    strings,
    text,
)

__all__ = ["desktop", "rig", "screen", "state_model", "strings"]


class Clock:
    """Time that passes only by waiting."""

    def __init__(self) -> None:
        self.waits: list[float] = []
        self._calls = 0
        self._events: list[tuple[float, Callable[[], None]]] = []

    @property
    def elapsed(self) -> float:
        return round(sum(self.waits), 6)

    def now(self) -> datetime:
        return datetime(2026, 1, 1) + timedelta(seconds=self.elapsed)

    def wait(self, seconds: float) -> None:
        self._calls += 1
        assert self._calls < 100, "waits for ever"
        if seconds == 0:
            return
        self.waits.append(seconds)
        for at, event in self._events:
            if self.elapsed >= at:
                event()

    def at(self, seconds: float, event: Callable[[], None]) -> None:
        """Let something happen when this time is reached."""
        if seconds <= 0:
            event()
        else:
            self._events.append((seconds, event))


class Scene:
    """A target that is not on the screen until it is shown."""

    def __init__(self, rig: Rig, screen: Screen, clock: Clock) -> None:
        self.rig, self.screen, self.clock = rig, screen, clock
        rig.on_screen = {}

    def target(self, **search_options: Any) -> dict[str, Any]:
        raise NotImplementedError

    def show(self) -> None:
        raise NotImplementedError

    def break_search(self, broken: bool = True) -> None:
        raise NotImplementedError

    @property
    def looks(self) -> int:
        raise NotImplementedError


class ImageScene(Scene):
    def target(self, **search_options: Any) -> dict[str, Any]:
        return plain_image("desktop", **search_options)

    def show(self) -> None:
        self.rig.on_screen = {"desktop": match_at(65, 72)}

    def break_search(self, broken: bool = True) -> None:
        self.rig.errors = {"desktop": "no capture"} if broken else {}

    @property
    def looks(self) -> int:
        return len(self.rig.searches)


class TextScene(Scene):
    def target(self, **search_options: Any) -> dict[str, Any]:
        target = text("OK")
        if search_options:
            target["searchOptions"] = search_options
        return target

    def show(self) -> None:
        self.screen.write("OK", 300, 400)

    def break_search(self, broken: bool = True) -> None:
        self.screen.ocr_error = "no capture" if broken else None

    @property
    def looks(self) -> int:
        return len(self.screen.captured)


@pytest.fixture
def clock(rig: Rig) -> Clock:
    clock = Clock()
    rig.context.time = clock
    return clock


@pytest.fixture(params=[ImageScene, TextScene], ids=["image", "text"])
def scene(
    request: pytest.FixtureRequest, rig: Rig, screen: Screen, clock: Clock
) -> Scene:
    scene: Scene = request.param(rig, screen, clock)
    return scene


def test_click_waits_until_the_target_appears(rig: Rig, clock: Clock, scene: Scene):
    clock.at(1.0, scene.show)
    action = Action(
        id="a1", type="CLICK", config={"target": scene.target(timeout=5000)}
    )
    executor = MouseActionExecutor(rig.context)
    assert asyncio.run(executor.execute(action, get_typed_config(action))) is True
    assert len(rig.mouse.moves) == 1
    assert "down" in [entry[0] for entry in rig.mouse.log]
    assert scene.looks == 3
    assert clock.waits[:2] == [0.5, 0.5]  # then the pauses of the click itself


def test_find_waits_until_the_target_appears(rig: Rig, clock: Clock, scene: Scene):
    recorded: list[Any] = []
    rig.context.update_last_action_result = recorded.append
    clock.at(1.0, scene.show)
    action = Action(id="a1", type="FIND", config={"target": scene.target(timeout=5000)})
    executor = VisionActionExecutor(rig.context)
    assert asyncio.run(executor.execute(action, get_typed_config(action))) is True
    assert scene.looks == 3
    [result] = recorded  # the misses before it are not recorded
    assert len(result.matches) == 1


def test_a_target_on_the_screen_is_not_waited_for(
    rig: Rig, clock: Clock, scene: Scene
):
    scene.show()
    assert rig.run("MOUSE_MOVE", target=scene.target(timeout=5000)) is True
    assert (scene.looks, clock.waits) == (1, [])


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"timeout": 0},
        {"polling": {"interval": 100, "maxAttempts": 5}},
        {"polling": {"interval": 0, "maxAttempts": 0}},
    ],
    ids=["none", "zero", "polling-only", "unused-polling"],
)
@pytest.mark.parametrize("action_type", ["CLICK", "FIND"])
def test_without_a_timeout_the_screen_is_searched_once(
    rig: Rig, clock: Clock, scene: Scene, action_type: str, options: dict[str, Any]
):
    clock.at(0.01, scene.show)
    assert rig.fails(action_type, target=scene.target(**options))
    assert (scene.looks, clock.waits) == (1, [])
    assert rig.mouse.log == []


@pytest.mark.parametrize(
    "options, waits",
    [
        ({"timeout": 1000}, [0.5, 0.5]),
        ({"timeout": 500}, [0.5]),
        ({"timeout": 200}, [0.2]),
        ({"timeout": 700}, [0.5, 0.2]),
        ({"timeout": 300, "polling": {"interval": 100}}, [0.1, 0.1, 0.1]),
        ({"timeout": 5000, "polling": {"maxAttempts": 3}}, [0.5, 0.5]),
        ({"timeout": 5000, "polling": {"maxAttempts": 1}}, []),
        ({"timeout": 500, "polling": {"maxAttempts": 9}}, [0.5]),
    ],
    ids=str,
)
@pytest.mark.parametrize("action_type", ["CLICK", "FIND"])
def test_a_target_that_never_appears(
    rig: Rig,
    clock: Clock,
    scene: Scene,
    action_type: str,
    options: dict[str, Any],
    waits: list[float],
):
    assert rig.fails(action_type, target=scene.target(**options))
    assert clock.waits == pytest.approx(waits)
    assert scene.looks == len(waits) + 1
    assert rig.mouse.log == []


def test_a_target_that_appears_as_the_timeout_ends_is_found(
    rig: Rig, clock: Clock, scene: Scene
):
    clock.at(0.7, scene.show)
    assert rig.run("CLICK", target=scene.target(timeout=700)) is True


@pytest.mark.parametrize("appears_at", [1.0, 2.6, 2.9])
def test_a_slow_look_does_not_use_up_the_wait(
    rig: Rig, clock: Clock, monkeypatch: pytest.MonkeyPatch, appears_at: float
):
    on_screen = rig.on_screen = {}
    clock.at(appears_at, lambda: on_screen.update(desktop=match_at(65, 72)))
    look = FindAction.find

    async def slow_find(self: Any, pattern: Any, options: Any) -> Any:
        result = await look(self, pattern, options)  # the screen at the start
        clock.wait(2.0)
        return result

    monkeypatch.setattr(FindAction, "find", slow_find)
    target = plain_image("desktop", timeout=3000)
    assert rig.run("MOUSE_MOVE", target=target) is True
    assert len(rig.searches) == (2 if appears_at < 2.5 else 3)


def test_a_slow_miss_ends_after_the_look_at_the_timeout(
    rig: Rig, clock: Clock, monkeypatch: pytest.MonkeyPatch
):
    rig.on_screen = {}
    look = FindAction.find

    async def slow_find(self: Any, pattern: Any, options: Any) -> Any:
        clock.wait(4.0)
        return await look(self, pattern, options)

    monkeypatch.setattr(FindAction, "find", slow_find)
    assert rig.fails("MOUSE_MOVE", target=plain_image("desktop", timeout=3000))
    assert (len(rig.searches), clock.waits) == (2, [4.0, 4.0])


def test_the_deadline_of_the_run_ends_the_wait(rig: Rig, clock: Clock, scene: Scene):
    over = TimeoutError("the time limit was reached")
    rig.context.halt_reason = lambda: over if clock.elapsed >= 1.0 else None
    clock.at(1.5, scene.show)
    assert rig.fails("CLICK", target=scene.target(timeout=60_000))
    assert (scene.looks, clock.elapsed) == (3, 1.0)


@pytest.mark.parametrize(
    "options, name",
    [
        ({"timeout": -1}, "timeout"),
        ({"timeout": 100, "polling": {"interval": 0}}, "polling.interval"),
        ({"timeout": 100, "polling": {"maxAttempts": 0}}, "polling.maxAttempts"),
    ],
    ids=["timeout", "interval", "attempts"],
)
def test_an_option_out_of_range_fails(
    rig: Rig, scene: Scene, options: dict[str, Any], name: str
):
    scene.show()
    with pytest.raises(ActionExecutionError, match=f"{name} must be at least"):
        rig.run("CLICK", target=scene.target(**options))
    assert rig.run("FIND", target=scene.target(**options)) is False
    assert (scene.looks, rig.mouse.log) == (0, [])


def test_a_target_that_is_configured_wrongly_is_not_waited_for(rig: Rig, clock: Clock):
    with pytest.raises(ActionExecutionError, match="No image file"):
        rig.run("CLICK", target=plain_image("unknown", timeout=5000))
    assert clock.waits == []


def test_a_look_that_failed_is_repeated(
    rig: Rig, clock: Clock, scene: Scene, caplog: pytest.LogCaptureFixture
):
    scene.show()
    scene.break_search()
    clock.at(1.0, lambda: scene.break_search(False))
    assert rig.run("CLICK", target=scene.target(timeout=5000)) is True
    assert scene.looks == 3
    warnings = [r for r in caplog.records if "A look for" in r.getMessage()]
    assert len(warnings) == 1  # the same reason is reported once


ENGINES = [
    ("easyocr", "EASYOCR", "EasyOCR"),
    ("paddleocr", "PADDLEOCR", "PaddleOCR"),
    ("pytesseract", "TESSERACT", "Tesseract"),
]


@pytest.mark.parametrize(("package", "engine", "name"), ENGINES)
def test_a_missing_ocr_engine_is_not_waited_for(
    rig: Rig,
    screen: Screen,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    package: str,
    engine: str,
    name: str,
):
    monkeypatch.setitem(sys.modules, package, None)
    target = text("OK", ocrEngine=engine) | {"searchOptions": {"timeout": 60_000}}
    with pytest.raises(ActionExecutionError, match=f"{name} is not available"):
        rig.run("CLICK", target=target)
    assert (len(screen.captured), clock.waits) == (1, [])
    assert rig.mouse.log == []


@pytest.mark.parametrize(("package", "engine", "name"), ENGINES)
def test_an_ocr_engine_that_could_not_be_loaded_is_tried_again(
    rig: Rig,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    package: str,
    engine: str,
    name: str,
):
    class NoMemory(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, *_args: Any) -> None:
            if fullname == package:
                raise OSError("The paging file is too small")

    monkeypatch.delitem(sys.modules, package, raising=False)
    monkeypatch.setattr(sys, "meta_path", [NoMemory(), *sys.meta_path])
    target = text("OK", ocrEngine=engine) | {"searchOptions": {"timeout": 1000}}
    with pytest.raises(ActionExecutionError, match="could not be loaded: The paging"):
        rig.run("CLICK", target=target)
    assert clock.waits == [0.5, 0.5]


def tesseract_fails_to_start(monkeypatch: pytest.MonkeyPatch, error: OSError) -> None:
    """As pytesseract reports it, whatever the error is."""

    def image_to_data(*_args: Any, **_options: Any) -> Any:
        try:
            raise error
        except OSError:
            raise TesseractNotFoundError("tesseract is not in your PATH")  # noqa: B904

    monkeypatch.setattr(sys.modules["pytesseract"], "image_to_data", image_to_data)


def test_a_tesseract_program_that_could_not_be_started_is_tried_again(
    rig: Rig, clock: Clock, monkeypatch: pytest.MonkeyPatch
):
    tesseract_fails_to_start(monkeypatch, OSError(12, "Not enough memory"))
    target = text("OK", ocrEngine="TESSERACT") | {"searchOptions": {"timeout": 1000}}
    with pytest.raises(ActionExecutionError, match="not be started.*Not enough memory"):
        rig.run("CLICK", target=target)
    assert clock.waits == [0.5, 0.5]


def test_a_missing_tesseract_program_is_not_waited_for(
    rig: Rig, screen: Screen, clock: Clock, monkeypatch: pytest.MonkeyPatch
):
    tesseract_fails_to_start(monkeypatch, FileNotFoundError(2, "No such file"))
    target = text("OK", ocrEngine="TESSERACT")
    target["searchOptions"] = {"timeout": 60_000}
    action = Action(id="a1", type="CLICK", config={"target": target})
    executor = MouseActionExecutor(rig.context)
    with pytest.raises(ActionExecutionError, match="Install the tesseract program"):
        asyncio.run(executor.execute(action, get_typed_config(action)))
    assert (len(screen.captured), clock.waits) == (1, [])


def test_strings_without_an_ocr_engine_are_not_waited_for(
    rig: Rig,
    screen: Screen,
    clock: Clock,
    strings: Any,
    monkeypatch: pytest.MonkeyPatch,
):
    strings(SAVE, QUIT)
    monkeypatch.setitem(sys.modules, "easyocr", None)
    target = state_string("save", "quit", searchOptions={"timeout": 60_000})
    with pytest.raises(ActionExecutionError, match="'save'.*'quit'"):
        rig.run("CLICK", target=target)
    assert clock.waits == []


def test_one_string_without_an_ocr_engine_does_not_end_the_wait(
    rig: Rig,
    screen: Screen,
    clock: Clock,
    strings: Any,
    monkeypatch: pytest.MonkeyPatch,
):
    strings(SAVE | {"monitors": [0]}, QUIT | {"monitors": [1]})
    monkeypatch.setitem(sys.modules, "easyocr", None)
    capture = screen.capture

    def capture_only_monitor_1(monitor: int | None = None) -> Any:
        if monitor == 0:
            raise RuntimeError("no capture")
        return capture(monitor)

    def recover() -> None:
        monkeypatch.setitem(sys.modules, "easyocr", screen.easyocr())
        monkeypatch.setattr(screen, "capture", capture)
        screen.write("Save", 300, 400, monitor=0)

    monkeypatch.setattr(screen, "capture", capture_only_monitor_1)
    clock.at(1.0, recover)
    target = state_string("save", "quit", searchOptions={"timeout": 60_000})
    assert rig.run("CLICK", target=target) is True
    assert clock.waits[:2] == [0.5, 0.5]


def test_a_string_that_is_not_on_screen_keeps_the_wait_going(
    rig: Rig, clock: Clock, strings: Any, monkeypatch: pytest.MonkeyPatch
):
    strings(SAVE, QUIT)
    find = TextSearch.find

    async def fail_for_save(self: TextSearch, *args: Any) -> Any:
        if self._text == "Save":
            raise PermanentSearchError("no engine")
        return await find(self, *args)

    monkeypatch.setattr(TextSearch, "find", fail_for_save)
    target = state_string("save", "quit", searchOptions={"timeout": 1000})
    with pytest.raises(ActionExecutionError, match="no engine"):
        rig.run("CLICK", target=target)
    assert clock.waits == [0.5, 0.5]


def test_a_wait_that_ends_with_a_failed_look_says_so(
    rig: Rig, clock: Clock, scene: Scene
):
    clock.at(1.0, scene.break_search)
    with pytest.raises(ActionExecutionError, match="Could not tell whether"):
        rig.run("CLICK", target=scene.target(timeout=1000))
    assert scene.looks == 3


def test_a_wait_that_ends_with_a_miss_forgets_an_earlier_failure(
    rig: Rig, clock: Clock, scene: Scene
):
    scene.break_search()
    clock.at(1.0, lambda: scene.break_search(False))
    # A failed look would raise instead
    assert rig.run("CLICK", target=scene.target(timeout=1000)) is False


def test_vanish_looks_once_per_round(rig: Rig, clock: Clock, scene: Scene):
    scene.show()
    target = scene.target(timeout=60_000)
    config = {"target": target, "maxWaitTime": 1000, "pollInterval": 500}
    assert rig.run("VANISH", **config) is False
    assert (scene.looks, clock.elapsed) == (2, 1.0)


def test_vanish_does_not_wait_for_a_target_that_is_gone(
    rig: Rig, clock: Clock, scene: Scene
):
    assert rig.run("VANISH", target=scene.target(timeout=60_000)) is True
    assert (scene.looks, clock.waits) == (1, [])


@pytest.mark.parametrize(
    "condition",
    [
        {"type": "image_exists", "imageId": "desktop"},
        {"type": "text_exists", "text": "OK"},
    ],
    ids=["image", "text"],
)
def test_a_condition_looks_once(
    rig: Rig, screen: Screen, clock: Clock, condition: dict[str, Any]
):
    rig.on_screen = {}
    action = Action(
        id="if", type="IF", config={"condition": condition, "thenActions": []}
    )
    executor = ControlFlowExecutorAdapter(rig.context)
    outcome = asyncio.run(executor.execute(action, get_typed_config(action)))
    assert outcome.success
    assert (len(rig.searches) + len(screen.captured), clock.waits) == (1, [])


@pytest.mark.parametrize(
    "target",
    [image("desktop"), plain_image("desktop")],
    ids=["state-image", "image"],
)
def test_find_waits_by_its_own_search_options(
    rig: Rig, clock: Clock, target: dict[str, Any]
):
    on_screen = rig.on_screen = {}
    clock.at(0.2, lambda: on_screen.update(desktop=match_at(65, 72)))
    options = {"timeout": 5000, "polling": {"interval": 100}}
    assert rig.run("FIND", target=target, searchOptions=options) is True
    assert clock.waits == [0.1, 0.1]


def test_the_options_of_the_target_go_before_those_of_the_find(rig: Rig, clock: Clock):
    rig.on_screen = {}
    target = plain_image("desktop", timeout=400, polling={"interval": 200})
    own = {"timeout": 5000, "polling": {"interval": 100, "maxAttempts": 2}}
    assert rig.run("FIND", target=target, searchOptions=own) is False
    assert clock.waits == [0.2]  # only maxAttempts is the find's own


def test_type_waits_for_the_target_it_clicks(rig: Rig, clock: Clock, scene: Scene):
    clock.at(1.0, scene.show)
    typed = rig.run("TYPE", text="hi", clickTarget=scene.target(timeout=5000))
    assert typed is True
    assert (scene.looks, rig.typed) == (3, ["hi"])


def test_a_mock_context_without_a_clock_can_still_look_once(rig: Rig):
    rig.context.time = SimpleNamespace()
    assert rig.run("FIND", target=plain_image("desktop")) is True
