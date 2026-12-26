"""The keyboard primitives apply their options, and replay keeps hotkeys."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from qontinui.actions import KeyUpOptions, TypeOptionsBuilder
from qontinui.actions.action_options import TypeOptions
from qontinui.actions.pure import ActionResult
from qontinui.extraction.runtime.uitars.explorer import UITARSExplorer
from qontinui.primitives import KeyUp, TypeText


class RecordingPure:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def _record(self, name: str, value: object) -> ActionResult:
        self.calls.append((name, value))
        return ActionResult(success=True, data=value)

    def key_down(self, key: str) -> ActionResult:
        return self._record("down", key)

    def key_up(self, key: str) -> ActionResult:
        return self._record("up", key)

    def key_press(self, key: str) -> ActionResult:
        return self._record("press", key)

    def type_character(self, char: str) -> ActionResult:
        return self._record("type", char)

    def wait(self, duration: float) -> None:
        self._record("wait", duration)


def test_type_text_applies_its_options(monkeypatch):
    pure = RecordingPure()
    options = TypeOptions().typing_delay(0.2).press_enter()
    action = TypeText(options, pure_actions=pure)  # type: ignore[arg-type]
    monkeypatch.setattr(action, "execute", lambda run, target=None: run())

    assert action.execute_text("ab").success
    assert pure.calls == [
        ("type", "a"),
        ("wait", 0.2),
        ("type", "b"),
        ("press", "enter"),
    ]


def test_type_text_honours_the_public_options_delay(monkeypatch):
    pure = RecordingPure()
    options = TypeOptionsBuilder().set_type_delay(0.3).build()
    action = TypeText(options, pure_actions=pure)  # type: ignore[arg-type]
    monkeypatch.setattr(action, "execute", lambda run, target=None: run())

    assert action.execute_text("ab").success
    assert pure.calls == [("type", "a"), ("wait", 0.3), ("type", "b")]


def test_type_text_holds_the_public_options_modifiers(monkeypatch):
    pure = RecordingPure()
    options = TypeOptionsBuilder().set_type_delay(0).set_modifiers("CTRL+SHIFT").build()
    action = TypeText(options, pure_actions=pure)  # type: ignore[arg-type]
    monkeypatch.setattr(action, "execute", lambda run, target=None: run())

    assert action.execute_text("a").success
    assert pure.calls == [
        ("down", "ctrl"),
        ("down", "shift"),
        ("type", "a"),
        ("up", "shift"),
        ("up", "ctrl"),
    ]


def test_key_up_can_leave_modifiers_held(monkeypatch):
    pure = RecordingPure()
    monkeypatch.setattr("qontinui.primitives.keyboard.PureActions", lambda: pure)
    action = KeyUp(KeyUpOptions().release_modifiers(False))
    monkeypatch.setattr(action, "execute", lambda run, target=None: run())

    assert action.execute_key("x").success
    assert pure.calls == [("up", "x")]


@pytest.mark.parametrize(
    "hotkey, keys", [("ctrl+s", ["ctrl", "s"]), ("ctrl++", ["ctrl", "+"])]
)
def test_replaying_a_hotkey_presses_its_keys(monkeypatch, hotkey, keys):
    explorer = UITARSExplorer.__new__(UITARSExplorer)
    sent: dict[str, object] = {}

    async def capture():
        return np.zeros((1, 1, 3), dtype=np.uint8)

    async def execute(action_type, **kwargs):
        sent.update(kwargs)
        return True

    async def no_wait(seconds):
        pass

    monkeypatch.setattr(explorer, "_capture_screenshot_array", capture)
    monkeypatch.setattr(explorer, "_execute_hal_action", execute)
    monkeypatch.setattr(explorer, "_save_temp_screenshot", lambda image: "shot")
    monkeypatch.setattr(asyncio, "sleep", no_wait)

    action = SimpleNamespace(action_type="hotkey", action_value=hotkey, metadata={})
    asyncio.run(explorer.simulate_interaction(action))  # type: ignore[arg-type]

    assert sent["keys"] == keys
