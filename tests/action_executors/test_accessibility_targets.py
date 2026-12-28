"""Actions find, click and type into the elements of an accessibility tree.

Tests enter through DelegatingActionExecutor and give every action an event loop
of its own, as the JSON runner does. Captures, mouse and keyboard are fakes.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from qontinui_schemas.accessibility import (
    AccessibilityBackend,
    AccessibilityBounds,
    AccessibilityNode,
    AccessibilityRole,
    AccessibilitySelector,
    AccessibilitySnapshot,
    AccessibilityState,
)

from qontinui.action_executors import (
    ActionOutcome,
    DelegatingActionExecutor,
    accessibility_action,
    function_registry,
)
from qontinui.action_executors.accessibility_action import first_element
from qontinui.config import Action
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.config.models.nesting import ActionIndex
from qontinui.coordinates import CoordinateService
from qontinui.coordinates.virtual_desktop import VirtualDesktopInfo
from qontinui.execution.enhanced_variable_context import EnhancedVariableContext
from qontinui.hal import config as hal_config
from qontinui.hal import initialization
from qontinui.hal.config import HALConfig
from qontinui.hal.implementations.accessibility import uia_capture
from qontinui.hal.implementations.accessibility.rust_backend import RustBackendCapture
from qontinui.hal.interfaces.accessibility_capture import (
    ConnectionLostError,
    IAccessibilityCapture,
)
from qontinui.json_executor.json_runner import JSONRunner
from qontinui.json_executor.state_executor import StateExecutor
from qontinui.mock.mock_mode_manager import MockModeManager
from qontinui.wrappers.keyboard import Keyboard
from tests.fake_runner import MAX_OWN_CONNECTIONS, Element, FakeRunner
from tests.real_browser import RealBrowser

LAST = {"type": "lastFindResult"}


# The one that the rig replaces
CREATE_CAPTURE = initialization._create_accessibility_capture


def node(
    role: str,
    name: str,
    x: int = 0,
    y: int = 0,
    *,
    size: int = 20,
    interactive: bool = True,
    children: tuple[AccessibilityNode, ...] = (),
    **state: bool,
) -> AccessibilityNode:
    """An element whose centre is (x, y)."""
    return AccessibilityNode(
        ref="",
        role=AccessibilityRole(role),
        name=name,
        bounds=AccessibilityBounds(
            x=x - size // 2, y=y - size // 2, width=size, height=size
        ),
        state=AccessibilityState(**state),
        is_interactive=interactive,
        children=list(children),
    )


class FakeCapture(IAccessibilityCapture):
    """Refuses calls from any loop or thread but the one that connected it."""

    def __init__(self, backend: str, elements: list[AccessibilityNode]) -> None:
        self.backend = backend
        self.elements = elements
        self.connectable = True
        self.click_succeeds = True
        self.breaks_when_used = False
        self.log: list[tuple[Any, ...]] = []
        self.captures = 0
        self.connections: list[tuple[str, int]] = []
        self.busy: Callable[[], Any] = lambda: None
        self._home: tuple[Any, int] | None = None
        self._positions: dict[str, AccessibilityBounds | None] = {}
        self.snapshot: AccessibilitySnapshot | None = None

    def _check_home(self) -> None:
        here = (asyncio.get_running_loop(), threading.get_ident())
        assert self._home == here, "called from another event loop or thread"

    async def connect(self, target: Any = None, **options: Any) -> bool:
        if not self.connectable:
            return False
        self._home = (asyncio.get_running_loop(), threading.get_ident())
        self.connections.append((options["host"], options["port"]))
        return True

    async def disconnect(self) -> None:
        if self._home is None:
            return
        self._check_home()
        self._home = None
        self.log.append(("disconnect",))

    def is_connected(self) -> bool:
        return self._home is not None

    def lose_connection(self) -> None:
        self._home = None

    async def capture_tree(self, options: Any = None) -> AccessibilitySnapshot:
        self._check_home()
        if self.breaks_when_used:
            self.breaks_when_used = False
            self.lose_connection()
            raise RuntimeError("Not connected")
        loop = asyncio.get_running_loop()
        # Blocking work must stay on the thread that owns the UIA objects
        assert await loop.run_in_executor(None, threading.get_ident) == self._home[1]  # type: ignore[index]
        await loop.run_in_executor(None, self.busy)
        self.captures += 1
        root = AccessibilityNode(
            ref="@e1",
            role=AccessibilityRole.WINDOW,
            children=[e.model_copy(deep=True) for e in self.elements],
        )
        for i, element in enumerate(root.children, start=2):
            element.ref = f"@e{i}"
            self._positions[element.ref] = element.bounds
            if self.backend == "cdp":
                element.bounds = None
        self.snapshot = AccessibilitySnapshot(
            root=root,
            timestamp=0,
            backend=(
                AccessibilityBackend.CDP
                if self.backend == "cdp"
                else AccessibilityBackend.UIA
            ),
        )
        return self.snapshot

    async def get_node_by_ref(self, ref: str) -> AccessibilityNode | None:
        self._check_home()
        assert self.snapshot is not None
        return self.snapshot.get_node_by_ref(ref)

    async def get_bounds_by_ref(self, ref: str) -> AccessibilityBounds | None:
        self._check_home()
        return self._positions.get(ref)

    async def get_identity_by_ref(self, ref: str) -> str | None:
        return await self._name(ref) if self.backend == "cdp" else None

    async def find_nodes(self, selector: Any) -> list[AccessibilityNode]:
        raise AssertionError("the session matches targets itself")

    async def _name(self, ref: str) -> str | None:
        found = await self.get_node_by_ref(ref)
        assert found is not None
        return found.name

    async def click_by_ref(self, ref: str) -> bool:
        self.log.append(("click", await self._name(ref)))
        return self.click_succeeds

    async def type_by_ref(
        self, ref: str, text: str, *, clear_first: bool = False
    ) -> bool:
        self.log.append(("type", await self._name(ref), text, clear_first))
        return True

    async def insert_text(self, text: str) -> bool:
        self.log.append(("insert", text))
        return True

    async def press_enter(self) -> bool:
        self.log.append(("enter",))
        return True

    async def focus_by_ref(self, ref: str) -> bool:
        raise AssertionError("not used")

    def get_backend_name(self) -> str:
        return self.backend


class FakeInput:
    """Records what the mouse and the keyboard are told to do."""

    def __init__(self) -> None:
        self.log: list[tuple[Any, ...]] = []

    def position(self) -> SimpleNamespace:
        return SimpleNamespace(x=0, y=0)

    def __getattr__(self, operation: str) -> Callable[..., bool]:
        def record(*args: Any, **_kwargs: Any) -> bool:
            self.log.append((operation, *args))
            return True

        return record

    @property
    def moves(self) -> list[tuple[int, int]]:
        return [(e[1], e[2]) for e in self.log if e[0] == "move"]


OK = node("button", "OK", 100, 50)
CANCEL = node("button", "Cancel", 200, 50)
FAR_LEFT = node("button", "Far left", -1500, 900)
NAME = node("edit", "Name", 300, 50)
HELP = node("hyperlink", "Help", 400, 50)
TITLE = node("static_text", "Title", 500, 50, interactive=False)


class Rig:
    def __init__(self) -> None:
        self.desktop = FakeCapture("uia", [OK, CANCEL, FAR_LEFT, NAME, HELP, TITLE])
        self.pages: dict[int, FakeCapture] = {}
        self.created: list[HALConfig] = []
        self.input = FakeInput()
        self.executor = self.new_executor()

    def new_executor(self) -> DelegatingActionExecutor:
        executor = DelegatingActionExecutor(
            SimpleNamespace(workflows=[], state_map={}, states=[])
        )
        time = SimpleNamespace(wait=lambda *_: True, now=executor.time_wrapper.now)
        executor.time_wrapper = time  # type: ignore[assignment]
        executor.context.time = time
        executor.context.mouse = executor.context.keyboard = self.input
        return executor

    def create(self, config: HALConfig) -> FakeCapture | None:
        self.created.append(config)
        if config.accessibility_backend == "none":
            return None
        if config.accessibility_backend == "cdp":
            return self.pages[config.accessibility_cdp_port]
        return self.desktop

    def outcome(self, action_type: str, **config: Any) -> ActionOutcome:
        action = Action(id="a", type=action_type, config=config)
        return asyncio.run(self.executor.run_action(action))

    def run(self, action_type: str, **config: Any) -> bool:
        return self.outcome(action_type, **config).success

    @property
    def matches(self) -> Any:
        result = self.executor.context.last_action_result
        return () if result is None else result.matches


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Iterator[Rig]:
    monkeypatch.setattr(hal_config, "_config", HALConfig(accessibility_backend="uia"))
    monkeypatch.setattr(MockModeManager, "_mock_mode", False)
    monkeypatch.setattr(MockModeManager, "_initialized", True)
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", False)
    monkeypatch.setenv("QONTINUI_ACTION_SPEED_PROFILE", "fast")
    service = CoordinateService.__new__(CoordinateService)
    service._virtual_desktop = VirtualDesktopInfo.from_mss_monitors(
        [
            {"left": -1920, "top": 0, "width": 3840, "height": 1080},
            {"left": -1920, "top": 0, "width": 1920, "height": 1080},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
        ]
    )
    monkeypatch.setattr(CoordinateService, "_instance", service)
    rig = Rig()
    monkeypatch.setattr(initialization, "_create_accessibility_capture", rig.create)
    yield rig
    rig.executor.close()


def on_desktop(**selector: Any) -> dict[str, Any]:
    return {"type": "accessibility", **selector}


def on_page(port: int = 9222, **selector: Any) -> dict[str, Any]:
    return {"type": "accessibility", "cdpPort": port, **selector}


def test_find_reads_the_tab_the_target_names(
    rig: Rig, browser: RealBrowser, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(initialization, "_create_accessibility_capture", CREATE_CAPTURE)
    browser.show(shop="<button>Pay</button>", bank="<button>Sign in</button>")

    def finds(name: str, **target: str) -> bool:
        config = {"target": on_page(browser.port, name=name, **target)}
        action = Action(id="a", type="FIND", config=config)
        return asyncio.run(rig.executor.execute_action(action))

    assert finds("Pay", cdpPageUrl="/shop")
    assert not finds("Sign in", cdpPageUrl="/shop")
    assert finds("Sign in", cdpPageUrl="/bank")
    assert not finds("Pay") and not finds("Sign in")
    error = str(rig.outcome("FIND", target=on_page(browser.port, name="Pay")).error)
    assert "cdpPageUrl" in error
    assert browser.url("/shop") in error and browser.url("/bank") in error


@pytest.mark.parametrize("before", [[CANCEL], []])
def test_find_waits_until_the_element_appears(rig: Rig, before: list[AccessibilityNode]):
    waits: list[float] = []

    def wait(seconds: float, _stop: Any) -> bool:
        waits.append(seconds)
        rig.desktop.elements.append(OK)
        return True

    rig.desktop.elements[:] = before
    rig.executor.context.time.wait = wait
    options = {"timeout": 60_000, "polling": {"interval": 200}}
    assert rig.run("FIND", target=on_desktop(name="OK"), searchOptions=options)
    assert waits == [0.2]


@pytest.mark.parametrize(
    ("action", "config"),
    [
        ("CLICK", {"target": {"type": "accessibility", "name": "OK"}}),
        ("RIGHT_CLICK", {"target": {"type": "accessibility", "name": "OK"}}),
        ("TYPE", {"text": "x", "clickTarget": {"type": "accessibility", "name": "OK"}}),
    ],
)
def test_the_default_retry_looks_again_for_an_element(
    rig: Rig, action: str, config: dict[str, Any]
):
    rig.desktop.elements[:] = [CANCEL]

    def wait(*_args: Any) -> bool:
        rig.desktop.elements[:] = [OK]
        return True

    rig.executor.context.time.wait = wait
    rig.executor.config.execution_settings = SimpleNamespace(
        default_retry_count=2, action_delay=0
    )
    assert rig.run(action, **config)


@pytest.mark.parametrize("action", ["CLICK", "TYPE"])
def test_the_search_options_of_the_target_make_it_wait(
    rig: Rig, action: str, caplog: pytest.LogCaptureFixture
):
    options = {"timeout": 60_000, "polling": {"interval": 200}}
    target = on_desktop(name="OK", searchOptions=options)
    rig.desktop.elements[:] = [CANCEL]
    waits: list[float] = []

    def wait(seconds: float, _stop: Any) -> bool:
        waits.append(seconds)
        rig.desktop.elements[:] = [OK]
        return True

    rig.executor.context.time.wait = wait
    config = (
        {"target": target}
        if action == "CLICK"
        else {"text": "x", "clickTarget": target}
    )
    assert rig.run(action, **config)
    assert waits[0] == 0.2
    assert ("click", "OK") in rig.desktop.log
    assert "without effect" not in caplog.text


def test_max_matches_of_the_target_limits_the_elements(
    rig: Rig, caplog: pytest.LogCaptureFixture
):
    rig.desktop.elements[:] = [OK, CANCEL]
    target = on_desktop(role="button", searchOptions={"maxMatches": 1})
    assert rig.run("FIND", target=target)
    assert "without effect" not in caplog.text
    assert rig.run("CLICK", target={"type": "resultIndex", "index": 0})
    assert not rig.run("CLICK", target={"type": "resultIndex", "index": 1})
    assert rig.desktop.log == [("click", "OK")]


def test_as_many_elements_are_clicked_as_the_options_say(
    rig: Rig, caplog: pytest.LogCaptureFixture
):
    rig.desktop.elements[:] = [OK, CANCEL]
    target = on_desktop(role="button", searchOptions={"maxMatchesToActOn": 2})
    assert rig.run("CLICK", target=target)
    assert rig.desktop.log == [("click", "OK"), ("click", "Cancel")]
    assert "without effect" not in caplog.text


def test_an_element_that_is_not_there_is_named(rig: Rig):
    missing = rig.outcome("CLICK", target=on_desktop(role="button", name="Nowhere"))
    assert missing.did_nothing
    assert "accessibility target was not found: button, Nowhere" in str(missing.error)


@pytest.mark.parametrize("in_page", [False, True])
@pytest.mark.parametrize("click", [{}, {"target": LAST}])
def test_foreach_clicks_each_element(rig: Rig, click: dict[str, Any], in_page: bool):
    capture = FakeCapture("cdp", []) if in_page else rig.desktop
    if in_page:
        rig.pages[9222] = capture
    capture.elements[:] = [OK, CANCEL]
    find = on_page(role="button") if in_page else on_desktop(role="button")
    body = Action(id="c", type="CLICK", config=click)
    loop = Action(
        id="l",
        type="LOOP",
        config={
            "loopType": "FOREACH",
            "collection": {"type": "matches", "target": find},
            "iteratorVariable": "item",
            "actions": ["c"],
        },
    )
    workflow = SimpleNamespace(id="w", name="w", actions=[body, loop])
    rig.executor.context.config.action_index = ActionIndex([workflow])
    assert asyncio.run(rig.executor.run_action(loop)).success
    assert [entry for entry in capture.log if entry[0] == "click"] == [
        ("click", "OK"),
        ("click", "Cancel"),
    ]


def test_the_wait_options_of_a_find_have_an_effect(
    rig: Rig, caplog: pytest.LogCaptureFixture
):
    options = {"timeout": 60_000, "polling": {"interval": 200}}
    assert rig.run("FIND", target=on_desktop(name="OK"), searchOptions=options)
    assert "without effect" not in caplog.text


def test_click_after_find_clicks_the_element_find_matched(rig: Rig):
    assert rig.run("FIND", target=on_desktop(role="button", name="Cancel"))
    assert rig.run("CLICK", target=LAST)
    assert rig.desktop.log == [("click", "Cancel")]
    assert rig.input.log == []


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"target": {"type": "allResults"}},
        {"target": {"type": "resultIndex", "index": 0}},
    ],
)
def test_every_way_to_name_the_first_match_clicks_the_element(
    rig: Rig, config: dict[str, Any]
):
    rig.run("FIND", target=on_desktop(name="OK"))
    assert rig.run("CLICK", **config)
    assert rig.desktop.log == [("click", "OK")]


@pytest.mark.parametrize(
    "role, interactive",
    [("heading", False), ("dialog", True), ("window", True), ("document", True)],
)
def test_a_name_means_a_control_before_what_is_around_it(
    rig: Rig, role: str, interactive: bool
):
    around = node(role, "OK or not", 300, 300, interactive=interactive)
    rig.desktop.elements[:] = [around, OK]
    assert rig.run("CLICK", target=on_desktop(nameContains="OK"))
    # What is asked for by its role is still found
    assert rig.run("CLICK", target=on_desktop(role=role, nameContains="OK"))
    assert rig.desktop.log == [("click", "OK"), ("click", "OK or not")]


def test_a_later_match_is_clicked_as_an_element_too(rig: Rig):
    rig.desktop.elements[:] = [CANCEL, OK]
    rig.run("FIND", target=on_desktop(role="button"))
    assert rig.run("CLICK", target={"type": "resultIndex", "index": 1})
    assert rig.run("CLICK")
    assert rig.desktop.log == [("click", "OK")] * 2


MOVES_AWAY: list[Any] = [
    ("MOUSE_MOVE", {"target": {"type": "coordinates", "coordinates": {"x": 9, "y": 9}}}),
    ("CLICK", {"target": {"type": "coordinates", "coordinates": {"x": 9, "y": 9}}}),
    ("SCROLL", {"target": {"type": "coordinates", "coordinates": {"x": 9, "y": 9}}, "direction": "down"}),
    ("MOUSE_UP", {"target": {"type": "coordinates", "coordinates": {"x": 9, "y": 9}}}),
]


@pytest.mark.parametrize("action, config", MOVES_AWAY)
def test_a_click_without_a_target_is_where_the_mouse_went_since(
    rig: Rig, action: str, config: dict[str, Any]
):
    rig.run("FIND", target=on_desktop(name="OK"))
    assert rig.run(action, **config)
    rig.input.log.clear()
    assert rig.run("CLICK")
    assert rig.desktop.log == [] and rig.input.moves == []
    assert "down" in [e[0] for e in rig.input.log]
    assert rig.run("CLICK", target=LAST)
    rig.run("FIND", target=on_desktop(name="Cancel"))
    assert rig.run("CLICK")
    assert rig.desktop.log == [("click", "OK"), ("click", "Cancel")]


def test_a_click_without_a_target_repeats_the_last_click(rig: Rig):
    rig.run("FIND", target=on_desktop(name="OK"))
    assert rig.run("CLICK", target=on_desktop(name="Cancel"))
    assert rig.run("CLICK")
    assert rig.desktop.log == [("click", "Cancel"), ("click", "Cancel")]
    assert rig.input.log == []


def test_nothing_starts_until_an_accessibility_target_is_used(rig: Rig):
    target = {"type": "coordinates", "coordinates": {"x": 1, "y": 2}}
    assert rig.run("CLICK", target=target)
    assert rig.created == []
    assert not [t for t in threading.enumerate() if t.name == "accessibility"]


class TestFind:
    @pytest.mark.parametrize(
        "selector, names",
        [
            ({"role": "button"}, ["OK", "Cancel", "Far left"]),
            ({"role": ["button", "edit"], "nameContains": "a"}, ["Cancel", "Far left", "Name"]),
            ({"role": "textbox"}, ["Name"]),
            ({"role": "link"}, ["Help"]),
            ({"role": ["textbox", "link"]}, ["Name", "Help"]),
            ({"role": "Button", "name": "OK"}, ["OK"]),
            ({"nameContains": "Tit"}, ["Title"]),
            ({"isInteractive": False, "role": "static_text"}, ["Title"]),
        ],
    )
    def test_matches_every_element_the_target_selects(
        self, rig: Rig, selector: dict[str, Any], names: list[str]
    ):
        assert rig.run("FIND", target=on_desktop(**selector))
        snapshot = rig.desktop.snapshot
        assert snapshot is not None
        found = [m.match_object.metadata.backend_metadata["ref"] for m in rig.matches]
        assert [snapshot.get_node_by_ref(ref).name for ref in found] == names  # type: ignore[union-attr]

    def test_collapsed_elements_beside_a_shown_one_are_skipped(self, rig: Rig):
        rig.desktop.elements.insert(0, node("button", "OK", size=0))
        assert rig.run("FIND", target=on_desktop(name="OK"))
        assert [(m.x, m.y) for m in rig.matches] == [(100, 50)]

    def test_elements_that_are_not_shown_are_skipped(self, rig: Rig):
        rig.desktop.elements.insert(0, node("button", "OK", 9, 9, is_hidden=True))
        assert rig.run("FIND", target=on_desktop(name="OK"))
        assert [(m.x, m.y) for m in rig.matches] == [(100, 50)]

    def test_connection_found_lost_when_used_is_opened_again(self, rig: Rig):
        assert rig.run("FIND", target=on_desktop(name="OK"))
        rig.desktop.breaks_when_used = True
        assert rig.run("FIND", target=on_desktop(name="OK"))
        assert len(rig.desktop.connections) == 2

    def test_missing_element_is_no_match(self, rig: Rig, caplog: Any):
        assert rig.run("FIND", target=on_desktop(name="Nowhere")) is False
        assert "target was not found" in caplog.text
        assert rig.matches == ()

    def test_result_is_in_screen_coordinates(self, rig: Rig):
        rig.run("FIND", target=on_desktop(name="Far left"))
        result = rig.executor.context.last_action_result
        assert result is not None and result.in_screen_coordinates
        assert (rig.matches[0].x, rig.matches[0].y) == (-1500, 900)
        assert rig.matches[0].in_screen_coordinates

    def test_capture_first_off_reuses_the_snapshot(self, rig: Rig):
        rig.run("FIND", target=on_desktop(name="OK"))
        assert rig.run("FIND", target=on_desktop(name="Cancel", captureFirst=False))
        assert rig.desktop.captures == 1
        assert rig.run("FIND", target=on_desktop(name="Cancel"))
        assert rig.desktop.captures == 2

    def test_ref_reads_the_snapshot_it_came_from(self, rig: Rig):
        rig.run("FIND", target=on_desktop(name="OK"))
        assert rig.run("CLICK", target=on_desktop(ref="@e3"))
        assert rig.desktop.captures == 1
        assert rig.desktop.log == [("click", "Cancel")]

    @pytest.mark.parametrize("selector", [{"ref": "@e2"}, {"name": "OK", "captureFirst": False}])
    def test_without_a_snapshot_there_is_nothing_to_read(
        self, rig: Rig, selector: dict[str, Any]
    ):
        outcome = rig.outcome("CLICK", target=on_desktop(**selector))
        assert "no accessibility snapshot" in str(outcome.error)

    def test_config_that_names_the_page_reads_the_page(self, rig: Rig):
        rig.pages[9222] = FakeCapture("cdp", [OK])
        assert rig.run("FIND", target=on_page(9222, name="OK"))
        assert rig.pages[9222].captures == 1
        assert rig.desktop.captures == 0

    def test_target_needs_a_selector(self):
        from qontinui.config import AccessibilityTarget

        with pytest.raises(ValidationError, match="needs a ref, role, name"):
            AccessibilityTarget.model_validate({"type": "accessibility"})

    @pytest.mark.parametrize(
        "empty",
        [
            {"name": ""},
            {"nameContains": ""},
            {"ref": ""},
            {"role": ["button", ""]},
            {"cdpPageUrl": ""},
        ],
    )
    def test_an_empty_selector_is_refused(self, empty: dict[str, Any]):
        from qontinui.config import AccessibilityTarget

        target = {"type": "accessibility", "role": "button", **empty}
        with pytest.raises(ValidationError, match="must not be empty"):
            AccessibilityTarget.model_validate(target)

    def test_a_tree_that_cannot_be_read_in_time_fails(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ):
        module = "qontinui.hal.services.accessibility_session"
        monkeypatch.setattr(f"{module}._TIMEOUT_S", 0.05)
        rig.desktop.busy = lambda: time.sleep(0.5)
        outcome = rig.outcome("CLICK", target=on_desktop(name="OK"))
        assert "did not answer in" in str(outcome.error)

    def test_a_click_that_hangs_fails(self, rig: Rig, monkeypatch: pytest.MonkeyPatch):
        rig.run("FIND", target=on_desktop(name="OK"))

        async def hang(_ref: str) -> bool:
            await asyncio.sleep(5)
            return True

        monkeypatch.setattr(rig.desktop, "click_by_ref", hang)
        module = "qontinui.hal.services.accessibility_session"
        monkeypatch.setattr(f"{module}._TIMEOUT_S", 0.05)
        assert "did not answer in" in str(rig.outcome("CLICK").error)
        assert rig.input.log == []

    def test_refs_are_not_kept_on_disk(self, rig: Rig):
        assert rig.desktop.saves_refs
        rig.run("FIND", target=on_desktop(name="OK"))
        assert not rig.desktop.saves_refs


UNKNOWN: list[Any] = [
    pytest.param(
        lambda rig: rig.desktop.elements.clear(), {"name": "OK"}, id="only-a-root"
    ),
    pytest.param(
        lambda rig: setattr(rig.desktop, "connectable", False),
        {"name": "OK"},
        id="no-connection",
    ),
    pytest.param(
        lambda _rig: setattr(hal_config.get_config(), "accessibility_backend", "none"),
        {"name": "OK"},
        id="no-capture",
    ),
    pytest.param(lambda _rig: None, {"role": "knob"}, id="unknown-role"),
    pytest.param(
        lambda rig: rig.desktop.elements.append(node("button", "Flat", size=0)),
        {"name": "Flat"},
        id="no-bounds",
    ),
]


class TestVanish:
    def test_waits_until_a_new_snapshot_lacks_the_element(self, rig: Rig):
        rig.run("FIND", target=on_desktop(name="OK"))
        rig.desktop.elements.remove(OK)
        target = on_desktop(name="OK", captureFirst=False)
        assert rig.run("VANISH", target=target, maxWaitTime=1000)
        assert rig.desktop.captures == 2

    def test_an_element_no_longer_shown_has_vanished(self, rig: Rig):
        rig.desktop.elements[:] = [node("button", "OK", 100, 50, is_hidden=True)]
        assert rig.run("VANISH", target=on_desktop(name="OK"), maxWaitTime=50)

    def test_the_title_of_the_page_is_not_the_element(self, rig: Rig):
        rig.desktop.elements[:] = [node("document", "Login", 100, 50), CANCEL]
        assert rig.run("VANISH", target=on_desktop(name="Login"), maxWaitTime=50)
        editor = node("document", "Login", 100, 50, is_editable=True)
        rig.desktop.elements[:] = [editor]
        target = on_desktop(name="Login")
        assert rig.run("VANISH", target=target, maxWaitTime=50) is False

    @pytest.mark.parametrize(
        "role, shown", [("edit", "textbox"), ("hyperlink", "link"), ("link", "hyperlink")]
    )
    def test_the_role_has_the_name_another_backend_gives_it(
        self, rig: Rig, role: str, shown: str
    ):
        rig.desktop.elements[:] = [node(shown, "It", 100, 50)]
        assert rig.run("VANISH", target=on_desktop(role=role), maxWaitTime=50) is False

    def test_refuses_a_ref(self, rig: Rig):
        rig.run("FIND", target=on_desktop(name="OK"))
        assert rig.run("VANISH", target=on_desktop(ref="@e99"), maxWaitTime=50) is False

    @pytest.mark.parametrize("arrange, selector", UNKNOWN)
    def test_unknown_is_not_vanished(
        self, rig: Rig, arrange: Callable[[Rig], Any], selector: dict[str, Any]
    ):
        arrange(rig)
        assert rig.run("VANISH", target=on_desktop(**selector), maxWaitTime=50) is False

    def test_a_tree_read_in_part_does_not_show_that_it_is_gone(self, rig: Rig):
        rig.desktop.elements[:] = [CANCEL]
        rig.desktop.is_partial = True
        assert rig.run("VANISH", target=on_desktop(name="OK"), maxWaitTime=50) is False
        rig.desktop.is_partial = False
        assert rig.run("VANISH", target=on_desktop(name="OK"), maxWaitTime=50)

    @pytest.mark.parametrize("unknown", [[], [node("button", "OK", size=0)]])
    def test_what_is_unknown_is_looked_at_again(
        self, rig: Rig, unknown: list[AccessibilityNode]
    ):
        """An empty tree while a page loads; no position while it collapses."""
        states = [unknown, [OK], unknown, [CANCEL]]

        def next_state() -> None:
            rig.desktop.elements[:] = states[rig.desktop.captures]

        rig.desktop.busy = next_state
        assert rig.run("VANISH", target=on_desktop(name="OK"), maxWaitTime=5000)
        assert rig.desktop.captures == 4


    @pytest.mark.parametrize("action", ["FIND", "VANISH"])
    def test_a_page_that_is_being_replaced_is_looked_at_again(
        self, rig: Rig, action: str
    ):
        def navigate() -> None:
            if rig.desktop.captures == 0:
                rig.desktop.captures = 1
                raise RuntimeError("Not attached to an active page")

        rig.desktop.busy = navigate
        name = "OK" if action == "FIND" else "Gone"
        wait: dict[str, Any] = {"maxWaitTime": 5000}
        if action == "FIND":
            wait = {"searchOptions": {"timeout": 60_000}}
        assert rig.run(action, target=on_desktop(name=name), **wait)
        assert rig.desktop.captures == 2


@pytest.fixture
def settle_waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The pauses that follow an element click, in seconds."""
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(accessibility_action, "asyncio", SimpleNamespace(sleep=sleep))
    return waits


class TestClick:
    @pytest.mark.parametrize(
        ("role", "seconds"),
        [
            ("button", 0.09),
            ("menuitem", 0.1),
            ("menuitemcheckbox", 0.05),
            ("treeitem", 0.1),
            ("tab", 0.05),
            ("combobox", 0.15),
            ("checkbox", 0.05),
            ("slider", 0.1),
            ("textbox", 0.03),
            ("hyperlink", 0.05),
        ],
    )
    def test_the_pause_after_an_element_click_depends_on_the_role(
        self,
        rig: Rig,
        monkeypatch: pytest.MonkeyPatch,
        settle_waits: list[float],
        role: str,
        seconds: float,
    ):
        monkeypatch.delenv("QONTINUI_ACTION_SPEED_PROFILE")
        rig.desktop.elements[:] = [node(role, "Target", 100, 50)]
        assert rig.run("CLICK", target=on_desktop(name="Target"))
        assert rig.desktop.log == [("click", "Target")]
        assert settle_waits == [pytest.approx(seconds)]

    @pytest.mark.parametrize(
        ("profile", "factor"),
        [("fast", 0.5), ("default", 1.0), ("slow", 3.0), ("unheard of", 1.0)],
    )
    def test_the_speed_profile_scales_the_pause_after_an_element_click(
        self,
        rig: Rig,
        monkeypatch: pytest.MonkeyPatch,
        settle_waits: list[float],
        profile: str,
        factor: float,
    ):
        monkeypatch.setenv("QONTINUI_ACTION_SPEED_PROFILE", profile)
        assert rig.run("CLICK", target=on_desktop(name="OK"))
        assert settle_waits == [pytest.approx(0.09 * factor)]

    @pytest.mark.parametrize(
        ("answer", "reason"),
        [
            (False, "click_by_ref returned False for @e2"),
            (RuntimeError("the page went away"), "the page went away"),
        ],
        ids=["refused", "raised"],
    )
    def test_an_element_click_that_fails_is_logged_as_a_failed_action(
        self,
        rig: Rig,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        settle_waits: list[float],
        answer: bool | Exception,
        reason: str,
    ):
        clicks: list[str] = []

        async def click(ref: str) -> bool:
            clicks.append(ref)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(rig.desktop, "click_by_ref", click)
        outcome = rig.outcome("CLICK", target=on_desktop(name="OK"))
        assert not outcome.success
        assert "accessibility_click" in str(outcome.error)
        assert f"Accessibility click failed: {reason}" in caplog.text
        assert clicks == ["@e2"]
        assert rig.input.log == [] and settle_waits == []

    def test_the_pause_after_release_follows_an_element_click(self, rig: Rig):
        waits: list[float] = []
        rig.executor.context.time.wait = lambda seconds, *_: waits.append(seconds)
        assert rig.run("CLICK", target=on_desktop(name="OK"), pauseAfterRelease=700)
        assert rig.desktop.log[-1] == ("click", "OK")
        assert waits == [0.7]

    def test_by_selector_captures_and_clicks(self, rig: Rig):
        assert rig.run("CLICK", target=on_desktop(name="OK"))
        assert rig.desktop.log == [("click", "OK")]
        assert rig.input.log == []

    def test_what_was_asked_for_counts_for_that_click_only(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ):
        click = rig.desktop.click_by_ref
        answers: list[Any] = []

        async def noted(ref: str) -> bool:
            is_meant = rig.desktop.is_meant
            answers.append(is_meant and [is_meant(n) for n in (OK, CANCEL, HELP)])
            return await click(ref)

        monkeypatch.setattr(rig.desktop, "click_by_ref", noted)
        assert rig.run("CLICK", target=on_desktop(role="button"))
        assert rig.desktop.is_meant is None
        rig.desktop.elements[:] = [OK, HELP]  # one button now, so its name may change
        assert rig.run("CLICK", target=on_desktop(role="button"))
        assert rig.run("CLICK", target=on_desktop(ref="@e2", role="button"))
        assert answers == [[True, False, False], [True, True, False], None]

    def test_missing_element_fails(self, rig: Rig):
        assert rig.run("CLICK", target=on_desktop(name="Nowhere")) is False
        assert rig.input.log == []

    def test_after_a_newer_snapshot_the_mouse_clicks_the_found_point(self, rig: Rig):
        rig.run("FIND", target=on_desktop(name="Far left"))
        rig.desktop.elements.insert(0, TITLE)  # every ref now names another element
        assert rig.run("CLICK", target=on_desktop(name="OK"))
        assert rig.run("CLICK", target=LAST)
        assert rig.desktop.log == [("click", "OK")]
        assert rig.input.moves == [(-1500, 900)]

    def test_lost_connection_falls_back_to_the_mouse(self, rig: Rig):
        rig.run("FIND", target=on_desktop(name="OK"))
        rig.desktop.lose_connection()
        assert rig.run("CLICK", target=LAST)
        assert rig.desktop.log == []
        assert rig.input.moves == [(100, 50)]

    def test_a_connection_lost_during_the_click_falls_back_to_the_mouse(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ):
        async def lost(ref: str) -> bool:
            raise ConnectionLostError("The runner no longer has the connection")

        rig.run("FIND", target=on_desktop(name="OK"))
        monkeypatch.setattr(rig.desktop, "click_by_ref", lost)
        assert rig.run("CLICK", target=LAST)
        assert rig.input.moves == [(100, 50)]

    def test_an_element_that_is_gone_is_not_clicked(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(rig.desktop, "get_identity_by_ref", rig.desktop._name)
        rig.run("FIND", target=on_desktop(name="OK"))
        rig.desktop.elements[:] = [CANCEL]
        assert rig.run("VANISH", target=on_desktop(name="OK"), maxWaitTime=50)
        assert "is gone" in str(rig.outcome("CLICK").error)
        assert rig.desktop.log == [] and rig.input.log == []

    @pytest.mark.parametrize("hidden", [True, False])
    def test_an_element_without_identity_that_is_gone_is_not_clicked(
        self, rig: Rig, hidden: bool
    ):
        rig.run("FIND", target=on_desktop(name="OK"))
        left = OK.model_copy(deep=True)
        left.state.is_hidden = True
        rig.desktop.elements[:] = [CANCEL, left] if hidden else [CANCEL]
        assert rig.run("VANISH", target=on_desktop(name="OK"), maxWaitTime=50)
        assert "is gone" in str(rig.outcome("CLICK").error)
        assert rig.desktop.log == [] and rig.input.log == []

    @pytest.mark.parametrize("config", [{}, {"mouseButton": "RIGHT"}])
    def test_nothing_is_clicked_after_the_tree_could_not_be_read(
        self, rig: Rig, config: dict[str, Any]
    ):
        rig.run("FIND", target=on_desktop(name="OK"))
        rig.desktop.elements.clear()
        assert not rig.run("VANISH", target=on_desktop(name="OK"), maxWaitTime=50)
        assert "could not be read since" in str(rig.outcome("CLICK", **config).error)
        assert rig.desktop.log == [] and rig.input.log == []

    def test_a_retried_click_is_still_meant_for_the_element(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ):
        rig.run("FIND", target=on_desktop(name="OK"))
        with monkeypatch.context() as broken:
            broken.setattr(rig.input, "position", lambda: 1 / 0)
            assert not rig.run("CLICK", numberOfClicks=2)
        assert rig.run("CLICK", numberOfClicks=2)
        assert rig.input.moves == [(100, 50)]

    def test_a_backend_that_is_gone_is_chosen_again(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ):
        gone = FakeCapture("rust", [OK])
        gone.connectable = False
        choices = [gone, rig.desktop]
        monkeypatch.setattr(
            initialization, "_create_accessibility_capture", lambda _config: choices.pop(0)
        )
        assert not rig.run("FIND", target=on_desktop(name="OK"))
        assert rig.run("FIND", target=on_desktop(name="OK"))

    def test_a_disabled_element_is_not_clicked(self, rig: Rig):
        rig.desktop.elements.append(node("button", "Submit", is_disabled=True))
        outcome = rig.outcome("CLICK", target=on_desktop(name="Submit"))
        assert "'Submit' was disabled" in str(outcome.error)
        assert rig.desktop.log == [] and rig.input.log == []

    def test_failed_click_is_not_repeated_with_the_mouse(self, rig: Rig):
        rig.desktop.click_succeeds = False
        rig.run("FIND", target=on_desktop(name="OK"))
        refused = rig.outcome("CLICK", target=LAST)
        assert not refused.success
        assert "accessibility_click" in str(refused.error)
        assert rig.desktop.log == [("click", "OK")]
        assert rig.input.log == []

    def test_a_shared_connection_leaves_the_click_to_the_mouse(self, rig: Rig):
        rig.desktop.is_shared = True
        assert rig.run("CLICK", target=on_desktop(name="OK"))
        assert rig.desktop.log == []
        assert rig.input.moves == [(100, 50)]

    @pytest.mark.parametrize(
        "config", [{"mouseButton": "RIGHT"}, {"numberOfClicks": 2}]
    )
    @pytest.mark.parametrize("target", [on_desktop(name="OK"), None])
    def test_other_clicks_use_the_mouse(
        self, rig: Rig, config: dict[str, Any], target: dict[str, Any] | None
    ):
        rig.run("FIND", target=on_desktop(name="OK"))
        assert rig.run("CLICK", target=target, **config)
        assert rig.desktop.log == []
        assert rig.input.moves == [(100, 50)]

    @pytest.mark.parametrize("action", ["CLICK", "MOUSE_MOVE"])
    def test_an_element_on_no_monitor_is_refused(self, rig: Rig, action: str):
        rig.desktop.elements.append(node("button", "Minimized", -31990, -31990))
        outcome = rig.outcome(action, target=on_desktop(name="Minimized"))
        assert "is on no monitor" in str(outcome.error)
        assert rig.desktop.log == [] and rig.input.moves == []

    @pytest.mark.parametrize("interactive", [True, False])
    def test_a_heading_is_not_clicked_for_its_disabled_button(
        self, rig: Rig, interactive: bool
    ):
        """A browser page does not call a disabled button interactive."""
        rig.desktop.elements[:] = [
            node("heading", "Save", interactive=False),
            node("button", "Save", interactive=interactive, is_disabled=True),
        ]
        outcome = rig.outcome("CLICK", target=on_desktop(name="Save"))
        assert "was disabled" in str(outcome.error)
        rig.desktop.elements.append(node("button", "Save", 40, 40))
        assert rig.run("FIND", target=on_desktop(name="Save"))
        assert (rig.matches[0].x, rig.matches[0].y) == (40, 40)
        assert rig.desktop.log == [] and rig.input.log == []

    def test_click_leaves_the_last_result_unchanged(self, rig: Rig):
        rig.run("FIND", target=on_desktop(name="OK"))
        before = rig.matches
        rig.run("CLICK", target=on_desktop(name="Cancel"))
        assert rig.matches is before

    def test_mouse_moves_to_an_element(self, rig: Rig):
        assert rig.run("MOUSE_MOVE", target=on_desktop(name="Far left"))
        assert rig.input.moves == [(-1500, 900)]


class TestTypeOnTheDesktop:
    def test_after_a_find_the_keyboard_types(self, rig: Rig):
        rig.run("FIND", target=on_desktop(role="textbox"))
        assert rig.run("TYPE", text="hi")
        assert rig.desktop.log == []
        assert ("type", "hi") in [e[:2] for e in rig.input.log]

    def test_click_target_is_clicked_first(self, rig: Rig):
        assert rig.run("TYPE", text="hi", clickTarget=on_desktop(role="textbox"))
        assert rig.desktop.log == [("click", "Name")]
        assert [e[:2] for e in rig.input.log] == [("type", "hi")]

    def test_click_target_on_no_monitor_types_nothing(self, rig: Rig):
        rig.desktop.elements[:] = [node("edit", "Name", -31990, -31990)]
        target = on_desktop(name="Name")
        assert rig.run("TYPE", text="hi", clickTarget=target) is False
        assert rig.desktop.log == [] and rig.input.log == []

    def test_click_target_that_is_missing_types_nothing(self, rig: Rig):
        target = on_desktop(name="Nowhere")
        assert rig.run("TYPE", text="hi", clickTarget=target) is False
        assert rig.input.log == []


FIELD = node("textbox", "Email", 30, 40)
SEND = node("button", "Send", 60, 40)
LOCKED = node("textbox", "Locked", 90, 40, is_readonly=True)


class TestBrowserPage:
    @pytest.fixture(autouse=True)
    def page(self, rig: Rig) -> FakeCapture:
        rig.pages[9222] = FakeCapture("cdp", [FIELD, SEND, LOCKED])
        return rig.pages[9222]

    def test_find_click_and_type_stay_in_the_page(self, rig: Rig, page: FakeCapture):
        assert rig.run("FIND", target=on_page(role="textbox", name="Email"))
        assert rig.run("CLICK", target=LAST)
        assert rig.run("TYPE", text="hi", clearBefore=True, pressEnter=True)
        assert page.log == [
            ("click", "Email"),
            ("type", "Email", "hi", True),
            ("enter",),
        ]
        assert rig.input.log == []

    @pytest.mark.parametrize(
        "action, config",
        [
            ("MOUSE_MOVE", {"target": LAST}),
            ("MOUSE_MOVE", {"target": on_page(name="Send")}),
            ("CLICK", {"target": LAST, "mouseButton": "RIGHT"}),
            ("CLICK", {"target": LAST, "numberOfClicks": 2}),
            ("SCROLL", {"target": LAST, "direction": "down"}),
        ],
    )
    def test_action_that_needs_a_screen_point_fails(
        self, rig: Rig, page: FakeCapture, action: str, config: dict[str, Any]
    ):
        rig.run("FIND", target=on_page(name="Send"))
        outcome = rig.outcome(action, **config)
        assert "in a browser page" in str(outcome.error)
        assert rig.input.moves == [] and page.log == []

    @pytest.mark.parametrize("name", ["Send", "Locked"])
    def test_type_needs_a_text_field(self, rig: Rig, page: FakeCapture, name: str):
        rig.run("FIND", target=on_page(name=name))
        assert rig.run("TYPE", text="hi") is False
        assert page.log == [] and rig.input.log == []

    @pytest.mark.parametrize("action", ["CLICK", "TYPE"])
    def test_element_that_left_the_page_is_not_used(
        self, rig: Rig, page: FakeCapture, action: str, caplog: Any
    ):
        rig.run("FIND", target=on_page(name="Email"))
        page.elements.remove(FIELD)
        rig.run("MOUSE_MOVE", target=on_page(name="Send"))  # takes a new snapshot
        assert page.captures == 2
        config = {"text": "hi"} if action == "TYPE" else {}
        assert rig.run(action, **config) is False
        assert "is gone" in caplog.text
        assert page.log == [] and rig.input.log == []

    def test_type_goes_to_the_field_that_was_clicked(self, rig: Rig, page: FakeCapture):
        assert rig.run("CLICK", target=on_page(name="Email"))
        assert rig.run("FIND", target=on_desktop(name="OK"))
        assert rig.run("TYPE", text="hi")
        assert page.log == [("click", "Email"), ("type", "Email", "hi", False)]
        assert rig.input.log == []

    def test_no_key_is_pressed_after_typing_that_failed(
        self, rig: Rig, page: FakeCapture, monkeypatch: pytest.MonkeyPatch
    ):
        async def refuse() -> bool:
            return False

        monkeypatch.setattr(page, "press_enter", refuse)
        rig.run("FIND", target=on_page(name="Email"))
        assert rig.run("TYPE", text="hi", pressEnter=True) is False
        assert rig.run("KEY_PRESS", keys=["enter"]) is False
        assert rig.input.log == []

    def test_a_click_by_the_mouse_takes_the_typing_out_of_the_page(
        self, rig: Rig, page: FakeCapture
    ):
        rig.desktop.is_shared = True  # leaves the click to the mouse
        rig.desktop.elements.append(FIELD)
        assert rig.run("CLICK", target=on_page(name="Email"))
        assert rig.run("TYPE", text="hi", clickTarget=on_desktop(name="Email"))
        assert rig.run("TYPE", text="more")
        assert page.log == [("click", "Email")]
        assert [entry[0] for entry in rig.input.log] == ["click", "type", "type"]

    def test_a_failed_click_on_the_desktop_leaves_the_focus_in_the_page(
        self, rig: Rig, page: FakeCapture
    ):
        rig.desktop.click_succeeds = False
        assert rig.run("CLICK", target=on_page(name="Email"))
        assert rig.run("CLICK", target=on_desktop(name="OK")) is False
        assert rig.run("KEY_PRESS", keys=["enter"]) is False
        assert rig.run("TYPE", text="hi")
        assert page.log[-1] == ("type", "Email", "hi", False) and rig.input.log == []

    @pytest.mark.parametrize(
        "config", [{"mouseButton": "RIGHT"}, {"numberOfClicks": 2}]
    )
    def test_other_clicks_after_a_find_are_refused(
        self, rig: Rig, page: FakeCapture, config: dict[str, Any]
    ):
        rig.run("FIND", target=on_page(name="Email"))
        assert "browser page" in str(rig.outcome("CLICK", **config).error)
        assert page.log == [] and rig.input.log == []

    def test_a_find_never_moves_typing_from_the_field_that_was_clicked(
        self, rig: Rig, page: FakeCapture
    ):
        page.elements.insert(0, node("textbox", "Password", 10, 40))
        assert rig.run("CLICK", target=on_page(name="Email"))
        assert rig.run("FIND", target=on_page(name="Password"))
        assert rig.run("TYPE", text="a")
        assert rig.run("FIND", target=on_desktop(name="OK"))
        assert rig.run("TYPE", text="b")
        assert page.log[1:] == [
            ("type", "Email", "a", False),
            ("type", "Email", "b", False),
        ]
        assert rig.input.log == []

    def test_each_field_found_gets_its_own_text(self, rig: Rig, page: FakeCapture):
        page.elements.append(node("textbox", "Password", 10, 40))
        for name, text in (("Email", "me"), ("Password", "secret")):
            assert rig.run("FIND", target=on_page(name=name))
            assert rig.run("TYPE", text=text)
        assert page.log == [
            ("type", "Email", "me", False),
            ("type", "Password", "secret", False),
        ]

    @pytest.mark.parametrize("click_each", [True, False])
    def test_typing_in_a_loop_over_fields(
        self, rig: Rig, page: FakeCapture, click_each: bool
    ):
        page.elements.append(node("textbox", "Password", 10, 40))
        assert rig.run("CLICK", target=on_page(name="Password"))
        click = Action(id="c", type="CLICK", config={})
        type_ = Action(id="t", type="TYPE", config={"text": "hi"})
        find = on_page(role="textbox", nameContains="a")  # Email and Password
        loop = Action(
            id="l",
            type="LOOP",
            config={
                "loopType": "FOREACH",
                "collection": {"type": "matches", "target": find},
                "iteratorVariable": "item",
                "actions": ["c", "t"] if click_each else ["t"],
            },
        )
        workflow = SimpleNamespace(id="w", name="w", actions=[click, type_, loop])
        rig.executor.context.config.action_index = ActionIndex([workflow])
        assert asyncio.run(rig.executor.run_action(loop)).success
        # A CLICK without a target clicks the loop's element. TYPE alone stays in
        # the field that was clicked before the loop, here not the first match.
        fields = ["Email", "Password"] if click_each else ["Password", "Password"]
        assert [entry[1] for entry in page.log if entry[0] == "type"] == fields
        assert rig.input.log == []

    @pytest.mark.parametrize(
        "target, found", [(on_page(name="Nowhere"), False), (on_desktop(name="OK"), True)]
    )
    def test_text_for_a_field_not_found_goes_nowhere(
        self, rig: Rig, page: FakeCapture, target: dict[str, Any], found: bool
    ):
        rig.run("FIND", target=on_page(name="Email"))
        assert rig.run("TYPE", text="me")
        assert rig.run("FIND", target=target) is found
        assert rig.run("TYPE", text="secret") is False
        assert page.log == [("type", "Email", "me", False)] and rig.input.log == []

    @pytest.mark.parametrize(
        "action, config",
        [
            ("CODE_BLOCK", {"language": "python", "code": "result = 1"}),
            ("VANISH", {"target": on_page(name="Spinner"), "maxWaitTime": 50}),
        ],
    )
    def test_the_field_found_is_kept_over_other_actions(
        self, rig: Rig, page: FakeCapture, action: str, config: dict[str, Any]
    ):
        rig.run("FIND", target=on_page(name="Email"))
        assert rig.run(action, **config)
        assert rig.run("TYPE", text="hi")
        assert page.log == [("type", "Email", "hi", False)] and rig.input.log == []

    def test_slow_typing_has_time_for_its_text(
        self, rig: Rig, page: FakeCapture, monkeypatch: pytest.MonkeyPatch
    ):
        rig.run("CLICK", target=on_page(name="Email"))
        module = "qontinui.hal.services.accessibility_session"
        monkeypatch.setattr(f"{module}._TIMEOUT_S", 0.2)
        assert rig.run("TYPE", text="abcdef", typeDelay=80)

    def test_closing_stops_slow_typing(self, rig: Rig, page: FakeCapture):
        rig.run("CLICK", target=on_page(name="Email"))
        typing = threading.Thread(
            target=lambda: rig.run("TYPE", text="a" * 100, typeDelay=20)
        )
        typing.start()
        while len(page.log) < 4:
            time.sleep(0.005)
        rig.executor.close()
        assert page.log[-1] == ("disconnect",) and len(page.log) < 50
        typing.join(5)
        assert not typing.is_alive()

    def test_a_field_found_after_a_click_on_the_desktop_gets_the_text(
        self, rig: Rig, page: FakeCapture
    ):
        assert rig.run("CLICK", target=on_desktop(name="OK"))
        assert rig.run("FIND", target=on_page(name="Email"))
        assert rig.run("TYPE", text="hi")
        assert page.log == [("type", "Email", "hi", False)] and rig.input.log == []

    def test_the_element_is_found_again_in_a_later_snapshot(
        self, rig: Rig, page: FakeCapture
    ):
        assert rig.run("CLICK", target=on_page(name="Email"))
        page.elements.insert(0, TITLE)  # every ref now names another element
        assert rig.run("VANISH", target=on_page(name="Spinner"), maxWaitTime=50)
        assert rig.run("TYPE", text="hi", pressEnter=True)
        assert page.log == [
            ("click", "Email"),
            ("type", "Email", "hi", False),
            ("enter",),
        ]

    def test_an_element_of_one_page_is_not_looked_for_in_another(
        self, rig: Rig, page: FakeCapture
    ):
        other = rig.pages[9333] = FakeCapture("cdp", [FIELD])
        assert rig.run("CLICK", target=on_page(9222, name="Email"))
        page.elements.remove(FIELD)
        assert rig.run("VANISH", target=on_page(9222, name="Email"), maxWaitTime=50)
        assert rig.run("FIND", target=on_page(9333, name="Email"))
        assert rig.run("TYPE", text="hi") is False
        assert page.log == [("click", "Email")]
        assert other.log == [] and rig.input.log == []

    @pytest.mark.parametrize(
        "action, config",
        [
            ("KEY_PRESS", {"keys": ["tab"]}),
            ("KEY_DOWN", {"keys": ["shift"]}),
            ("HOTKEY", {"hotkey": "ctrl+a"}),
        ],
    )
    @pytest.mark.parametrize("typed", [False, True])
    def test_keys_are_refused_while_the_page_has_the_focus(
        self, rig: Rig, action: str, config: dict[str, Any], typed: bool
    ):
        if typed:
            assert rig.run("FIND", target=on_page(name="Email"))
            assert rig.run("TYPE", text="hi")
        else:
            assert rig.run("CLICK", target=on_page(name="Email"))
        outcome = rig.outcome(action, **config)
        assert "browser page" in str(outcome.error)
        assert rig.input.log == []
        assert rig.run("CLICK", target=on_desktop(name="OK"))
        assert rig.run(action, **config)

    @pytest.mark.parametrize("first", ["FIND", "CLICK"])
    @pytest.mark.parametrize(
        "action, config",
        [
            ("CLICK", {"target": {"type": "coordinates", "coordinates": {"x": 1, "y": 2}}}),
            ("CLICK", {"target": {"type": "currentPosition"}}),
            ("CLICK", {"target": on_desktop(name="OK")}),
            ("RIGHT_CLICK", {"target": on_desktop(name="OK")}),
            ("MOUSE_DOWN", {"coordinates": {"x": 1, "y": 2}}),
        ],
    )
    def test_a_click_elsewhere_takes_typing_out_of_the_page(
        self,
        rig: Rig,
        page: FakeCapture,
        first: str,
        action: str,
        config: dict[str, Any],
    ):
        assert rig.run(first, target=on_page(name="Email"))
        assert rig.run(action, **config)
        page.log.clear()
        assert rig.run("TYPE", text="hi")
        assert page.log == [] and ("type", "hi") in [e[:2] for e in rig.input.log]

    @pytest.mark.parametrize("first", ["FIND", "CLICK", "TYPE"])
    def test_text_does_not_go_to_a_field_that_lost_the_focus_unseen(
        self, rig: Rig, page: FakeCapture, first: str
    ):
        given = {"clickTarget": on_page(name="Email"), "text": "a"}
        assert rig.run(first, **(given if first == "TYPE" else {"target": on_page(name="Email")}))
        page.log.clear()
        rig.executor.context.note_focus_in_page()
        assert not rig.run("TYPE", text="s3cret")
        assert rig.run("FIND", target=on_page(name="Email"))
        assert not rig.run("TYPE", text="s3cret") and not rig.run("HOTKEY", hotkey="enter")
        assert page.log == [] and rig.input.log == []
        assert rig.run("TYPE", text="hi", clickTarget=on_page(name="Email"))
        assert page.log

    @pytest.mark.parametrize("name, found", [("Email", True), ("Nowhere", False)])
    def test_a_new_run_types_wherever_the_focus_is(
        self, rig: Rig, page: FakeCapture, name: str, found: bool
    ):
        if found:
            assert rig.run("TYPE", text="a", clickTarget=on_page(name="Email"))
        assert rig.run("FIND", target=on_page(name=name)) is found
        page.log.clear()
        rig.executor.context.forget_focus()
        assert rig.run("TYPE", text="hi")
        assert page.log == [] and ("type", "hi") in [e[:2] for e in rig.input.log]
        # A FIND says again where the text goes
        assert rig.run("FIND", target=on_page(name="Email"))
        assert rig.run("TYPE", text="hi") and page.log

    def test_text_does_not_go_to_the_field_before_the_element_clicked_last(
        self, rig: Rig, page: FakeCapture
    ):
        assert rig.run("TYPE", text="a", clickTarget=on_page(name="Email"))
        assert rig.run("CLICK", target=on_page(name="Send"))
        page.log.clear()
        assert not rig.run("TYPE", text="s3cret")
        assert page.log == [] and rig.input.log == []

    @pytest.mark.parametrize("name, found", [("OK", True), ("Nowhere", False)])
    def test_a_later_find_replaces_a_page_field_never_clicked(
        self, rig: Rig, page: FakeCapture, name: str, found: bool
    ):
        rig.run("FIND", target=on_page(name="Email"))
        assert rig.run("FIND", target=on_desktop(name=name)) is found
        assert rig.run("TYPE", text="hi")
        assert page.log == [] and ("type", "hi") in [e[:2] for e in rig.input.log]

    @pytest.mark.parametrize("earlier", [None, "Email"])
    @pytest.mark.parametrize("readable", [True, False])
    def test_text_for_a_page_field_that_was_not_found_is_not_typed(
        self,
        rig: Rig,
        page: FakeCapture,
        caplog: pytest.LogCaptureFixture,
        earlier: str | None,
        readable: bool,
    ):
        if earlier:
            assert rig.run("FIND", target=on_page(name=earlier))
        if not readable:
            page.elements.clear()
        assert not rig.run("FIND", target=on_page(name="Password"))
        assert not rig.run("TYPE", text="s3cret")
        assert "looked for last was not found" in caplog.text
        assert page.log == [] and rig.input.log == []
        # A click says where the text goes
        assert rig.run("CLICK", target=on_desktop(name="OK"))
        assert rig.run("TYPE", text="hi")

    @pytest.mark.parametrize("connectable", [True, False])
    def test_a_page_that_was_chosen_automatically_is_a_page(
        self,
        rig: Rig,
        page: FakeCapture,
        monkeypatch: pytest.MonkeyPatch,
        connectable: bool,
    ):
        config = HALConfig(accessibility_backend="auto")
        monkeypatch.setattr(hal_config, "_config", config)
        rig.desktop = page
        page.connectable = connectable
        assert not rig.run("FIND", target=on_desktop(name="Password"))
        assert not rig.run("TYPE", text="s3cret")
        assert page.log == [] and rig.input.log == []

    def test_typed_text_is_not_logged(
        self, rig: Rig, page: FakeCapture, caplog: pytest.LogCaptureFixture
    ):
        caplog.set_level(logging.DEBUG)
        context = rig.executor.context
        string = SimpleNamespace(id="pw", value="s3cret")
        context.config.state_map["login"] = SimpleNamespace(state_strings=[string])
        context.variable_context.set("pw", "s3cret")
        source = {"stateId": "login", "stringIds": ["pw"]}
        assert rig.run("TYPE", textSource=source, clickTarget=on_page(name="Email"))
        assert rig.run("TYPE", text="${pw}", clickTarget=on_page(name="Send")) is False
        assert rig.run("TYPE", text="s3cret", clickTarget=on_page(name="Email"))
        variable = {"variableName": "pw", "scope": "local"}
        assert rig.run("SET_VARIABLE", value="s3cret", **variable)
        expression = {"type": "expression", "expression": "pw"}
        assert not rig.run("SET_VARIABLE", value="s3cret", type="number", **variable)
        assert rig.run("SET_VARIABLE", valueSource=expression, **variable)
        assert context.variable_context.get("pw") == "s3cret"
        assert "s3cret" not in caplog.text

    def test_type_clicks_its_page_target_first(self, rig: Rig, page: FakeCapture):
        target = on_page(name="Email")
        assert rig.run(
            "TYPE", text="hi", typeDelay=1, clearBefore=True, clickTarget=target
        )
        assert page.log == [
            ("click", "Email"),
            ("type", "Email", "h", True),
            ("insert", "i"),
        ]
        assert rig.input.log == []

    def test_modifiers_never_reach_the_keyboard(self, rig: Rig, page: FakeCapture):
        rig.run("FIND", target=on_page(name="Email"))
        assert rig.run("TYPE", text="a", modifiers=["ctrl"]) is False
        assert page.log == [] and rig.input.log == []

    def test_two_pages_keep_their_own_snapshots(self, rig: Rig, page: FakeCapture):
        other = rig.pages[9333] = FakeCapture("cdp", [SEND, FIELD])
        assert rig.run("FIND", target=on_page(9222, name="Send"))
        assert rig.run("CLICK", target=on_page(9333, name="Email"))
        assert rig.run("CLICK", target=LAST)
        assert page.log == [("click", "Send")]
        assert other.log == [("click", "Email")]
        assert page.connections == [("localhost", 9222)]
        assert other.connections == [("localhost", 9333)]

    @pytest.mark.parametrize("written, reads_page", [("/shop", True), (None, False)])
    def test_the_tab_alone_selects_the_page(
        self, rig: Rig, page: FakeCapture, written: str | None, reads_page: bool
    ):
        target = on_desktop(role="button", cdpPageUrl=written)
        assert rig.run("FIND", target=target)
        assert (page.captures, rig.desktop.captures) == (reads_page, not reads_page)
        assert rig.created[0].accessibility_cdp_page_url == written

    def test_code_actions_see_that_there_is_no_screen_position(self, rig: Rig):
        code = {
            "language": "python",
            "code": "result = action_result['has_screen_position']",
            "outputVariable": "seen",
            "includePreviousResult": True,
        }
        for target, seen in ((on_page(name="Send"), False), (on_desktop(name="OK"), True)):
            rig.run("FIND", target=target)
            assert rig.run("CODE_BLOCK", **code)
            assert rig.executor.context.variable_context.get("seen") is seen

    def test_a_custom_function_sees_it_too(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ):
        seen = []
        monkeypatch.setattr(function_registry, "_function_registry", {})
        function_registry.register_function("look")(
            lambda context: seen.append(context.previous_result["has_screen_position"])
        )
        rig.run("FIND", target=on_page(name="Send"))
        assert rig.run("CUSTOM_FUNCTION", functionId="look", functionName="look")
        assert seen == [False]


class TestMockRun:
    @pytest.fixture(
        autouse=True, params=["mock-mode-manager", "framework-settings", "environment"]
    )
    def mock_run(self, request: Any, rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
        if request.param == "mock-mode-manager":
            monkeypatch.setattr(MockModeManager, "_mock_mode", True)
        elif request.param == "framework-settings":
            monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", True)
        else:
            from qontinui.config import execution_mode as module

            mode = module.ExecutionModeConfig(module.MockMode.MOCK)
            monkeypatch.setattr(module, "_execution_mode", mode)

    def test_refuses_accessibility_targets(self, rig: Rig):
        outcome = rig.outcome("CLICK", target=on_desktop(name="OK"))
        assert "mock run" in str(outcome.error)
        assert rig.created == [] and rig.input.log == []


class TestLifetime:
    def test_close_disconnects_on_the_thread_that_connected(self, rig: Rig):
        rig.run("FIND", target=on_desktop(name="OK"))
        rig.executor.close()
        rig.executor.close()
        assert rig.desktop.log == [("disconnect",)]
        outcome = rig.outcome("CLICK", target=on_desktop(name="OK"))
        assert "session is closed" in str(outcome.error)

    def test_close_lets_the_operation_in_progress_finish(self, rig: Rig):
        started = threading.Event()

        def busy() -> None:
            started.set()
            time.sleep(0.2)

        rig.desktop.busy = busy
        results: list[bool] = []
        find = threading.Thread(
            target=lambda: results.append(
                rig.run("FIND", target=on_desktop(name="OK"))
            )
        )
        find.start()
        assert started.wait(5)
        rig.executor.close()
        find.join(5)
        assert results == [True]
        assert rig.desktop.log == [("disconnect",)]

    def test_an_action_begun_before_close_finishes(self, rig: Rig, monkeypatch: pytest.MonkeyPatch):
        rig.run("FIND", target=on_desktop(name="OK"))
        session = rig.executor.context.accessibility
        assert session is not None
        submit = asyncio.run_coroutine_threadsafe
        closing: list[threading.Thread] = []

        def close_first(operation: Any, loop: Any) -> Any:
            monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", submit)
            closing.append(threading.Thread(target=session.close))
            closing[0].start()
            closing[0].join(0.3)  # time for close() to overtake the action
            return submit(operation, loop)

        monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", close_first)
        assert rig.run("FIND", target=on_desktop(name="OK"))
        closing[0].join(5)
        assert rig.desktop.log == [("disconnect",)]

    @pytest.mark.parametrize("ends_later", [False, True])
    def test_an_operation_that_ends_as_the_session_closes_has_its_result(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch, ends_later: bool
    ):
        assert rig.run("FIND", target=on_desktop(name="OK"))
        session, element = found_element(rig)
        module = "qontinui.hal.services.accessibility_session"
        monkeypatch.setattr(f"{module}._TIMEOUT_S", 3)
        release = threading.Event()
        session._loop.call_soon_threadsafe(release.wait, 10)
        # Both wait for the loop, which then takes their first steps in one turn
        submitted = threading.Semaphore(0)
        submit = asyncio.run_coroutine_threadsafe

        def submit_and_tell(operation: Any, loop: Any) -> Any:
            future = submit(operation, loop)
            submitted.release()
            return future

        monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", submit_and_tell)
        results: list[Any] = []

        async def click() -> Any:
            clicked = await session._click(element)
            if ends_later:  # and without the lock
                await asyncio.sleep(0.1)
            return clicked

        def run() -> None:
            try:
                results.append(asyncio.run(session._run(click)).success)
            except RuntimeError as e:
                results.append(e)

        clicking = threading.Thread(target=run)
        clicking.start()
        assert submitted.acquire(timeout=5)
        closing = threading.Thread(target=session.close)
        closing.start()
        assert submitted.acquire(timeout=5)
        release.set()
        clicking.join(5)
        closing.join(5)
        assert results == [True]
        assert rig.desktop.log == [("click", "OK"), ("disconnect",)]

    def test_captures_are_disconnected_together(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ):
        module = "qontinui.hal.services.accessibility_session"
        monkeypatch.setattr(f"{module}._CLOSE_TIMEOUT_S", 1)
        both = asyncio.Barrier(2)
        left: list[str] = []

        async def disconnect() -> None:
            await both.wait()
            left.append("disconnected")

        rig.pages = {port: FakeCapture("cdp", [OK]) for port in (9222, 9223)}
        for port, page in rig.pages.items():
            monkeypatch.setattr(page, "disconnect", disconnect)
            assert rig.run("FIND", target=on_page(port, name="OK"))
        rig.executor.close()
        assert left == ["disconnected"] * 2

    def test_an_operation_that_was_given_up_ends_before_the_connection(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ):
        rig.run("FIND", target=on_desktop(name="OK"))

        async def end_slowly(_ref: str) -> bool:
            try:
                await asyncio.sleep(5)
            finally:
                await asyncio.sleep(0.3)
                rig.desktop.log.append(("ended",))
            return True

        monkeypatch.setattr(rig.desktop, "click_by_ref", end_slowly)
        module = "qontinui.hal.services.accessibility_session"
        monkeypatch.setattr(f"{module}._TIMEOUT_S", 0.05)
        assert "did not answer in" in str(rig.outcome("CLICK").error)
        rig.executor.close()
        assert rig.desktop.log == [("ended",), ("disconnect",)]

    def test_an_operation_that_ended_is_forgotten(self, rig: Rig):
        rig.run("FIND", target=on_desktop(name="OK"))
        session = rig.executor.context.accessibility
        assert session is not None and session._operations == set()

    def test_dropped_executor_disconnects(self, rig: Rig):
        rig.run("FIND", target=on_desktop(name="OK"))
        dropped = weakref.ref(rig.executor.context.accessibility)
        rig.executor = rig.new_executor()
        gc.collect()
        assert dropped() is None
        assert rig.desktop.log == [("disconnect",)]

    def test_a_runner_closes_the_executor_it_replaces_and_no_other(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        closed: list[StateExecutor] = []
        monkeypatch.setattr(StateExecutor, "close", lambda self: closed.append(self))
        path = tmp_path / "config.json"
        path.write_text(
            json.dumps(
                {
                    "version": "2.0.0",
                    "metadata": {"name": "Test"},
                    "states": [
                        {"id": "s", "name": "S", "position": {"x": 0, "y": 0}, "isInitial": True}
                    ],
                    "workflows": [],
                    "transitions": [],
                    "images": [],
                }
            )
        )
        runner = JSONRunner()
        assert runner.load_configuration(str(path))
        first = runner.state_executor
        assert runner.load_configuration(str(tmp_path / "missing.json")) is False
        assert closed == []

        second = runner.reset()
        assert closed == [first]
        assert runner.load_configuration(str(path))
        third = runner.state_executor
        assert second in closed and third not in closed
        runner.cleanup()
        assert third in closed

    def test_state_executor_closes_its_action_executor(self, rig: Rig):
        state_executor = StateExecutor.__new__(StateExecutor)
        state_executor.action_executor = rig.executor
        rig.run("FIND", target=on_desktop(name="OK"))
        state_executor.close()
        assert rig.desktop.log == [("disconnect",)]


class TestWindowsCapture:
    """The real UI Automation capture on a stand-in for the uiautomation module."""

    @pytest.fixture
    def uia(self, rig: Rig, monkeypatch: pytest.MonkeyPatch) -> Any:
        log: list[Any] = []

        def control(name: str, x: int, y: int, offscreen: bool = False) -> Any:
            return SimpleNamespace(
                ControlType=50000,  # Button
                Name=name,
                BoundingRectangle=SimpleNamespace(
                    left=x - 10, top=y - 10, right=x + 10, bottom=y + 10
                ),
                IsOffscreen=offscreen,
                NativeWindowHandle=0,
                GetParentControl=lambda: SimpleNamespace(NativeWindowHandle=x),
                GetRuntimeId=lambda: [42, x],
                GetChildren=list,
            )

        class Initializer:
            def __init__(self) -> None:
                self.thread = threading.get_ident()

            def Uninitialize(self) -> None:
                log.append(("uninitialize", threading.get_ident() == self.thread))

        controls = [
            control("Off", 50, 60, offscreen=True),
            control("Minimized", -31990, -31990),
            control("Shown", 70, 80),
        ]
        module = SimpleNamespace(
            log=log,
            GetRootControl=lambda: SimpleNamespace(
                ControlType=50032, Name="", GetChildren=lambda: controls
            ),
            Click=lambda x, y: log.append(("click", x, y)),
            on_top=70,
            WindowFromPoint=lambda _x, _y: module.on_top,
            # Every window has the same owner, as dialogs of one application
            GetAncestor=lambda window, flag: window // 10 if flag == 2 else 1,
            UIAutomationInitializerInThread=Initializer,
        )
        monkeypatch.setitem(sys.modules, "uiautomation", module)
        monkeypatch.setattr(uia_capture, "_is_windows", lambda: True)
        monkeypatch.setattr(
            "qontinui.hal.services.accessibility_session.sys",
            SimpleNamespace(platform="win32"),
        )
        rig.desktop = uia_capture.UIAAccessibilityCapture()  # type: ignore[assignment]
        return module

    def test_only_a_shown_element_on_a_monitor_is_clicked(self, rig: Rig, uia: Any):
        assert rig.run("CLICK", target=on_desktop(name="Off")) is False
        assert rig.run("CLICK", target=on_desktop(name="Minimized")) is False
        assert uia.log == []
        assert rig.run("CLICK", target=on_desktop(name="Shown"))
        assert uia.log == [("click", 70, 80)]

    def test_a_window_that_does_not_answer_ends_the_reading(
        self, rig: Rig, uia: Any, monkeypatch: pytest.MonkeyPatch
    ):
        now = [0.0]
        clock = SimpleNamespace(monotonic=lambda: now[0], time=lambda: 0.0)
        monkeypatch.setattr(uia_capture, "time", clock)

        def answer_late() -> list[Any]:
            now[0] += 100
            return []

        slow, shown = uia.GetRootControl().GetChildren()[1:]
        slow.GetChildren = answer_late
        target = on_desktop(name="Shown")
        assert rig.run("CLICK", target=target) is False
        assert rig.run("VANISH", target=target, maxWaitTime=50) is False
        # What was read before that is still used
        uia.GetRootControl().GetChildren()[1:] = [shown, slow]
        assert rig.run("CLICK", target=target)

    @pytest.mark.parametrize("on_top, clicks", [(75, 1), (0, 0), (90, 0)])
    def test_an_element_under_another_window_is_not_clicked(
        self, rig: Rig, uia: Any, on_top: int, clicks: int
    ):
        """75 belongs to the element's window; 0 is a point off the desktop."""
        uia.on_top = on_top
        assert rig.run("CLICK", target=on_desktop(name="Shown")) is bool(clicks)
        assert len(uia.log) == clicks and rig.input.log == []

    @pytest.mark.parametrize(
        "action, config",
        [
            ("CLICK", {"mouseButton": "RIGHT"}),
            ("CLICK", {"numberOfClicks": 2}),
            ("DOUBLE_CLICK", {}),
            ("RIGHT_CLICK", {}),
            ("MOUSE_DOWN", {}),
        ],
    )
    def test_the_mouse_goes_to_an_element_where_it_is_now(
        self, rig: Rig, uia: Any, action: str, config: dict[str, Any]
    ):
        rig.run("FIND", target=on_desktop(name="Shown"))
        shown = uia.GetRootControl().GetChildren()[-1]
        rect = shown.BoundingRectangle
        rect.top, rect.bottom = rect.top + 100, rect.bottom + 100
        assert rig.run(action, target=LAST, **config)
        done = list(rig.input.log)
        # A press without a point is where the mouse was moved to
        points = {e[1:3] for e in done if e[0] in ("move", "down") and len(e) > 2}
        assert points == {(70, 180)}
        uia.on_top = 90
        outcome = rig.outcome(action, target=LAST, **config)
        assert "covered by another window" in str(outcome.error)
        uia.on_top, shown.IsOffscreen = 70, True
        assert rig.run(action, target=LAST, **config) is False
        assert rig.input.log == done and uia.log == []

    def test_a_drag_starts_and_ends_at_uncovered_elements(self, rig: Rig, uia: Any):
        shown = on_desktop(name="Shown")
        place = {"type": "coordinates", "coordinates": {"x": 5, "y": 6}}
        uia.on_top = 90
        assert rig.run("DRAG", source=shown, destination=place) is False
        assert rig.run("DRAG", source=place, destination=shown) is False
        assert rig.input.log == []

    def test_a_click_that_was_given_up_is_not_made_later(
        self, rig: Rig, uia: Any, monkeypatch: pytest.MonkeyPatch
    ):
        rig.run("FIND", target=on_desktop(name="Shown"))
        reads: list[bool] = []

        def on_top(_x: int, _y: int) -> int:
            reads.append(True)
            if len(reads) == 2:  # the check before the click
                time.sleep(0.5)
            return 70

        uia.WindowFromPoint = on_top
        module = "qontinui.hal.services.accessibility_session"
        monkeypatch.setattr(f"{module}._TIMEOUT_S", 0.2)
        assert "did not answer in" in str(rig.outcome("CLICK").error)
        rig.executor.close()  # waits for what is still running
        assert len(reads) == 2
        assert [e for e in uia.log if e[0] == "click"] == [] and rig.input.log == []

    def test_text_is_typed_only_into_an_element_with_the_focus(self, rig: Rig, uia: Any):
        uia.SendKeys = lambda keys, **_options: uia.log.append(("keys", keys))

        async def type_into_shown() -> bool:
            capture: Any = rig.desktop
            await capture.connect()
            await capture.capture_tree()
            [shown] = await capture.find_nodes(AccessibilitySelector(name="Shown"))
            return await capture.type_by_ref(shown.ref, "a{Enter}")

        assert asyncio.run(type_into_shown())
        assert uia.log == [("click", 70, 80), ("keys", "a{{}Enter{}}")]
        uia.on_top = 90
        assert asyncio.run(type_into_shown()) is False
        assert len(uia.log) == 2

    @pytest.mark.parametrize("newer", [False, True])
    def test_a_found_element_is_clicked_where_it_is_now(
        self, rig: Rig, uia: Any, newer: bool
    ):
        rig.run("FIND", target=on_desktop(name="Shown"))
        if newer:
            assert rig.run("VANISH", target=on_desktop(name="Gone"), maxWaitTime=50)
        shown = uia.GetRootControl().GetChildren()[-1]
        rect = shown.BoundingRectangle
        rect.top, rect.bottom = rect.top + 100, rect.bottom + 100
        assert rig.run("CLICK")
        assert uia.log == [("click", 70, 180)]
        uia.on_top = 90
        assert rig.run("CLICK") is False
        uia.on_top, shown.IsOffscreen = 70, True
        assert rig.run("CLICK") is False
        assert uia.log == [("click", 70, 180)] and rig.input.log == []

    @pytest.mark.parametrize("broken", ["GetChildren", "Name"])
    def test_a_window_that_cannot_be_read_makes_the_tree_partial(
        self, rig: Rig, uia: Any, broken: str
    ):
        class Unreadable(SimpleNamespace):
            def __getattribute__(self, name: str) -> Any:
                if name == broken:
                    raise OSError("The window does not answer")
                return super().__getattribute__(name)

        windows = uia.GetRootControl().GetChildren()
        windows.append(Unreadable(ControlType=50032))
        gone = on_desktop(name="Dialog")
        assert rig.run("VANISH", target=gone, maxWaitTime=50) is False
        windows.pop()
        assert rig.run("VANISH", target=gone, maxWaitTime=50)

    def test_closing_releases_the_elements(self, rig: Rig, uia: Any):
        capture: Any = rig.desktop
        rig.run("FIND", target=on_desktop(name="Shown"))
        assert capture._elements
        rig.executor.close()
        assert not capture._elements

    def test_every_control_type_has_its_own_role(self):
        controls = pytest.importorskip("uiautomation").ControlType
        same = {
            "Text": "static_text", "Image": "img", "ListItem": "listitem",
            "TabItem": "tab", "Tab": "tablist", "DataGrid": "grid",
            "Spinner": "spinbutton", "StatusBar": "status", "RadioButton": "radio",
            "Thumb": "scrollbar", "Header": "rowgroup", "HeaderItem": "columnheader",
            "AppBar": "toolbar",
        }  # fmt: skip
        expected = {
            value: same.get(name[: -len("Control")], name[: -len("Control")].lower())
            for name, value in vars(controls).items()
            if name.endswith("Control") and name != "SemanticZoomControl"
        }
        actual = {k: v.value for k, v in uia_capture.UIA_ROLE_MAP.items()}
        assert actual == expected

    def test_com_is_released_on_the_thread_that_initialised_it(self, rig: Rig, uia: Any):
        rig.run("FIND", target=on_desktop(name="Shown"))
        rig.executor.close()
        assert uia.log == [("uninitialize", True)]


def test_a_shared_connection_is_made_anew_before_every_capture(rig: Rig):
    rig.desktop.is_shared = True
    rig.run("FIND", target=on_desktop(name="OK"))
    rig.run("FIND", target=on_desktop(name="OK"))
    assert len(rig.desktop.connections) == 2


def test_the_keyboard_wrapper_does_not_log_what_it_types(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    typed: list[str] = []
    controller = SimpleNamespace(type_text=lambda text, _i: typed.append(text) or True)
    monkeypatch.setattr(MockModeManager, "_mock_mode", False)
    monkeypatch.setattr(MockModeManager, "_initialized", True)
    monkeypatch.setattr(Keyboard, "_get_controller", lambda: controller)
    caplog.set_level(logging.DEBUG)
    assert Keyboard.type("s3cret")
    assert typed == ["s3cret"] and "s3cret" not in caplog.text


@pytest.mark.parametrize("scope", ["execution", "workflow", "global"])
def test_a_variable_store_does_not_log_values(
    scope: Any, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)
    EnhancedVariableContext(auto_save=False).set("pw", "s3cret", scope)
    assert "'pw'" in caplog.text and "s3cret" not in caplog.text


@pytest.fixture
def runner(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeRunner]:
    """The runner that the rig's executors read the desktop through."""
    runner = FakeRunner(
        {
            "desktop": [Element("button", "OK", 100, 50), Element("edit", "Name", 300, 50)],
            "Notepad": [Element("button", "Close", 700, 50)],
        }
    )
    monkeypatch.setattr(
        initialization,
        "_create_accessibility_capture",
        lambda _config: RustBackendCapture(runner.url),
    )
    yield runner
    rig.executor.close()
    runner.stop()


def test_another_client_of_the_runner_does_not_change_what_is_read(
    rig: Rig, runner: FakeRunner
):
    def another_client() -> None:
        runner.post("/a11y/connect", target="Notepad")
        runner.post("/a11y/capture")

    runner.before["/a11y/capture"] = another_client
    assert rig.run("FIND", target=on_desktop(name="OK"))
    runner.before["/a11y/capture"] = another_client
    assert not rig.run("VANISH", target=on_desktop(name="OK"), maxWaitTime=0)
    assert rig.run("FIND", target=on_desktop(name="OK"))
    runner.before["/a11y/click"] = another_client
    assert rig.run("CLICK", target=LAST)
    assert runner.acted == [("click", "OK")]
    assert rig.input.log == []

    [own] = runner.own
    rig.executor.close()
    assert runner.paths() == ["connect", *["capture"] * 3, "click", "disconnect"]
    assert "connection_id" not in runner.requests[0][1]
    assert {body["connection_id"] for _, body in runner.requests[1:]} == {own}
    assert runner.shared.target == "Notepad"


class TestOwnRunnerConnection:
    def test_after_it_expired_the_mouse_clicks_the_found_point(
        self, rig: Rig, runner: FakeRunner
    ):
        assert rig.run("FIND", target=on_desktop(name="OK"))
        runner.expire()
        assert rig.run("CLICK", target=LAST)
        assert runner.acted == []
        assert rig.input.moves == [(100, 50)]

    def test_after_it_expired_a_capture_connects_anew(self, rig: Rig, runner: FakeRunner):
        assert rig.run("FIND", target=on_desktop(name="OK"))
        runner.expire()
        assert rig.run("CLICK", target=on_desktop(name="OK"))
        assert runner.acted == [("click", "OK")]
        assert len(runner.own) == 1 and runner.shared.target is None

    def test_closing_leaves_that_of_another_executor(self, rig: Rig, runner: FakeRunner):
        assert rig.run("FIND", target=on_desktop(name="OK"))
        first, rig.executor = rig.executor, rig.new_executor()
        assert rig.run("FIND", target=on_desktop(name="OK"))
        assert len(runner.own) == 2
        first.close()
        assert rig.run("CLICK", target=LAST)
        assert runner.acted == [("click", "OK")] and len(runner.own) == 1

    def test_the_limit_is_named_and_nothing_is_read(self, rig: Rig, runner: FakeRunner):
        for _ in range(MAX_OWN_CONNECTIONS):
            runner.post("/a11y/connect", target="Notepad", own_connection=True)
        outcome = rig.outcome("VANISH", target=on_desktop(name="OK"), maxWaitTime=0)
        assert not outcome.success and "a11y_connection_limit" in str(outcome.error)
        assert runner.paths() == ["connect"]

    def test_one_that_cannot_be_used_again_is_released(self, rig: Rig, runner: FakeRunner):
        assert rig.run("FIND", target=on_desktop(name="OK"))
        runner.broken = {"/a11y/capture", "/a11y/connect"}
        for _ in range(2):  # reconnects, then gives the capture up
            assert not rig.run("FIND", target=on_desktop(name="OK"))
        assert runner.own == {}
        runner.broken.clear()
        assert rig.run("FIND", target=on_desktop(name="OK"))

    def test_text_is_typed_by_ref_until_it_expires(self, rig: Rig, runner: FakeRunner):
        assert rig.run("FIND", target=on_desktop(name="Name"))
        session, field = found_element(rig)
        asyncio.run(session.type_text(field, "a"))
        runner.expire()
        with pytest.raises(RuntimeError, match="has ended"):
            asyncio.run(session.type_text(field, "b"))
        assert runner.acted == [("type_text", "Name", "a")]


class TestRunnerReplacedByAnOlderOne:
    @pytest.fixture(autouse=True)
    def replaced(self, rig: Rig, runner: FakeRunner) -> None:
        assert rig.run("FIND", target=on_desktop(name="OK"))
        runner.become_older()
        runner.post("/a11y/connect", target="Notepad")
        runner.post("/a11y/capture")

    def test_a_tree_without_the_id_does_not_show_that_an_element_is_gone(
        self, rig: Rig
    ):
        assert not rig.run("VANISH", target=on_desktop(name="OK"), maxWaitTime=0)
        assert rig.run("CLICK", target=on_desktop(name="OK"))
        assert rig.input.moves == [(100, 50)]

    def test_a_click_that_may_have_been_made_is_not_repeated(self, rig: Rig):
        assert not rig.run("CLICK", target=LAST)
        assert rig.input.log == []


class TestOlderRunner:
    @pytest.fixture(autouse=True)
    def older(self, runner: FakeRunner) -> None:
        runner.gives_own_connections = False

    def test_each_capture_connects_first_and_clicks_use_the_mouse(
        self, rig: Rig, runner: FakeRunner
    ):
        assert rig.run("FIND", target=on_desktop(name="OK"))
        runner.post("/a11y/connect", target="Notepad")
        assert rig.run("CLICK", target=on_desktop(name="OK"))
        rig.executor.close()
        assert runner.paths() == ["connect", "capture"] * 2
        assert rig.input.moves == [(100, 50)]

    def test_nothing_is_typed_by_ref(self, rig: Rig, runner: FakeRunner):
        assert rig.run("FIND", target=on_desktop(name="Name"))
        session, field = found_element(rig)
        with pytest.raises(RuntimeError, match="other clients share"):
            asyncio.run(session.type_text(field, "a"))
        assert runner.paths() == ["connect", "capture"]


def found_element(rig: Rig) -> tuple[Any, Any]:
    """The session, and the element that was found last."""
    element = first_element(rig.executor.context.last_action_result)
    assert element is not None
    return rig.executor.context.accessibility, element
