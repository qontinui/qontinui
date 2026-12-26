"""KEY_PRESS, KEY_DOWN and KEY_UP honour their configuration.

Every test drives a recording fake; no real keyboard is used.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from qontinui.action_executors.keyboard import (
    MODIFIER_KEY_NAMES,
    KeyboardActionExecutor,
)
from qontinui.config import Action, get_typed_config
from qontinui.exceptions import ActionExecutionError


class FakeKeyboard:
    """Records operations and which keys are down. Can fail a chosen operation."""

    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.log = log
        self.held: list[str] = []
        self.raise_on: set[tuple[str, str]] = set()
        self.refuse_on: set[tuple[str, str]] = set()

    def _do(self, operation: str, key: str) -> bool:
        self.log.append((operation, key))
        # As the real keyboard may: the key goes down, and then the call raises.
        if operation == "down":
            self.held.append(key)
        if (operation, key) in self.raise_on:
            raise OSError(f"{operation} {key} failed")
        if operation == "up" and key in self.held:
            self.held.remove(key)
        return (operation, key) not in self.refuse_on

    def press(self, key: str) -> bool:
        return self._do("press", key)

    def down(self, key: str) -> bool:
        return self._do("down", key)

    def up(self, key: str) -> bool:
        return self._do("up", key)


class Rig:
    def __init__(self) -> None:
        self.log: list[tuple[str, Any]] = []
        self.events: list[tuple[bool, dict]] = []
        self.keyboard = FakeKeyboard(self.log)
        context: Any = SimpleNamespace(
            page_has_focus=False,
            page_field_missed=False,
            keyboard=self.keyboard,
            time=SimpleNamespace(wait=lambda s: self.log.append(("wait", s))),
            emit_action_event=lambda _type, _id, ok, data: self.events.append(
                (ok, data)
            ),
        )
        self.executor = KeyboardActionExecutor(context)

    def run(self, action_type: str, *, typed: bool = True, **config: Any) -> bool:
        action = Action(id="a1", type=action_type, config=config)
        typed_config = get_typed_config(action) if typed else None
        return asyncio.run(self.executor.execute(action, typed_config))


@pytest.fixture
def rig() -> Rig:
    return Rig()


class TestKeyPress:
    def test_plain_keys_are_tapped_in_order(self, rig: Rig):
        assert rig.run("KEY_PRESS", keys=["a", "B"]) is True
        assert rig.log == [("press", "a"), ("press", "B")]
        assert [ok for ok, _ in rig.events] == [True]

    def test_modifiers_are_held_across_every_key(self, rig: Rig):
        assert rig.run("KEY_PRESS", keys=["a", "c"], modifiers=["ctrl", "shift"])
        assert rig.log == [
            ("down", "ctrl"),
            ("down", "shift"),
            ("press", "a"),
            ("press", "c"),
            ("up", "shift"),
            ("up", "ctrl"),
        ]

    def test_a_letter_with_a_modifier_names_its_key(self, rig: Rig):
        assert rig.run("KEY_PRESS", keys=["S"], modifiers=["CTRL"])
        assert rig.log == [("down", "CTRL"), ("press", "s"), ("up", "CTRL")]

    def test_hold_and_pause_are_milliseconds(self, rig: Rig):
        assert rig.run(
            "KEY_PRESS", keys=["a", "b", "c"], holdDuration=750, pauseBetweenKeys=200
        )
        assert rig.log == [
            ("down", "a"),
            ("wait", 0.75),
            ("up", "a"),
            ("wait", 0.2),
            ("down", "b"),
            ("wait", 0.75),
            ("up", "b"),
            ("wait", 0.2),
            ("down", "c"),
            ("wait", 0.75),
            ("up", "c"),
        ]

    def test_pause_without_hold(self, rig: Rig):
        assert rig.run("KEY_PRESS", keys=["a", "b"], pauseBetweenKeys=50)
        assert rig.log == [("press", "a"), ("wait", 0.05), ("press", "b")]

    @pytest.mark.parametrize("field", ["holdDuration", "pauseBetweenKeys"])
    def test_a_negative_duration_presses_nothing(self, rig: Rig, field: str):
        with pytest.raises(ActionExecutionError, match="must not be negative"):
            rig.run("KEY_PRESS", keys=["a"], modifiers=["ctrl"], **{field: -1})
        assert rig.log == []

    @pytest.mark.parametrize(
        ("failing", "config"),
        [
            (("down", "shift"), {"keys": ["a"]}),
            (("press", "a"), {"keys": ["a"]}),
            (("down", "b"), {"keys": ["a", "b"], "holdDuration": 10}),
        ],
    )
    def test_a_failure_leaves_no_key_down(
        self, rig: Rig, failing: tuple[str, str], config: dict
    ):
        rig.keyboard.raise_on = {failing}
        assert rig.run("KEY_PRESS", modifiers=["ctrl", "shift"], **config) is False
        assert ("down", "ctrl") in rig.log
        assert rig.keyboard.held == []
        [(ok, data)] = rig.events
        assert ok is False
        assert data["error"] == "{} {} failed".format(*failing)

    def test_an_interrupted_hold_releases_everything(self, rig: Rig):
        def interrupt(_seconds: float) -> None:
            raise KeyboardInterrupt

        rig.executor.context.time.wait = interrupt
        with pytest.raises(KeyboardInterrupt):
            rig.run("KEY_PRESS", keys=["a"], modifiers=["ctrl"], holdDuration=10)
        assert rig.keyboard.held == []

    def test_an_interrupted_release_still_releases_the_rest(self, rig: Rig):
        up = rig.keyboard.up

        def interrupted_up(key: str) -> bool:
            if key == "shift":
                raise KeyboardInterrupt
            return up(key)

        rig.keyboard.up = interrupted_up  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt):
            rig.run("KEY_PRESS", keys=["a"], modifiers=["ctrl", "shift"])
        assert rig.keyboard.held == ["shift"]

    def test_a_modifier_that_will_not_release_fails_the_action(self, rig: Rig):
        rig.keyboard.raise_on = {("up", "shift")}
        assert rig.run("KEY_PRESS", keys=["a"], modifiers=["ctrl", "shift"]) is False
        assert ("up", "ctrl") in rig.log

    def test_a_refused_press_is_not_success(self, rig: Rig):
        rig.keyboard.refuse_on = {("press", "a")}
        assert rig.run("KEY_PRESS", keys=["a"]) is False


class TestKeyDown:
    def test_presses_modifiers_then_every_key(self, rig: Rig):
        assert rig.run("KEY_DOWN", keys=["a", "b"], modifiers=["ctrl"])
        assert rig.log == [("down", "ctrl"), ("down", "a"), ("down", "b")]
        assert rig.keyboard.held == ["ctrl", "a", "b"]

    def test_a_failure_releases_what_it_put_down(self, rig: Rig):
        rig.keyboard.raise_on = {("down", "b")}
        assert rig.run("KEY_DOWN", keys=["a", "b"], modifiers=["ctrl"]) is False
        assert rig.log[-3:] == [("up", "b"), ("up", "a"), ("up", "ctrl")]
        assert rig.keyboard.held == []


class TestKeyUp:
    def test_releases_every_key_in_order(self, rig: Rig):
        assert rig.run("KEY_UP", keys=["a", "ctrl", "b"])
        assert rig.log == [("up", "a"), ("up", "ctrl"), ("up", "b")]

    def test_release_modifiers_first(self, rig: Rig):
        assert rig.run(
            "KEY_UP", keys=["a", "CTRL", "b", "shift"], releaseModifiersFirst=True
        )
        assert rig.log == [("up", "CTRL"), ("up", "shift"), ("up", "a"), ("up", "b")]

    def test_a_failure_still_releases_the_rest(self, rig: Rig):
        rig.keyboard.raise_on = {("up", "a")}
        assert rig.run("KEY_UP", keys=["a", "b"]) is False
        assert rig.log == [("up", "a"), ("up", "b")]


@pytest.mark.parametrize("action_type", ["KEY_PRESS", "KEY_DOWN", "KEY_UP"])
class TestNoKeys:
    @pytest.mark.parametrize("typed", [True, False])
    def test_an_empty_list_fails(self, rig: Rig, action_type: str, typed: bool):
        with pytest.raises(ActionExecutionError, match="Missing required"):
            rig.run(action_type, typed=typed, keys=[])
        assert rig.log == []

    def test_no_configuration_at_all_fails(self, rig: Rig, action_type: str):
        with pytest.raises(ActionExecutionError, match="Missing required"):
            rig.run(action_type, typed=False)

    def test_an_empty_name_fails_before_any_key(self, rig: Rig, action_type: str):
        with pytest.raises(ActionExecutionError, match="empty key name"):
            rig.run(action_type, keys=["a", ""])
        assert rig.log == []

    def test_a_single_key_stands_for_keys(self, rig: Rig, action_type: str):
        assert rig.run(action_type, typed=False, key="a") is True
        assert [key for _, key in rig.log] == ["a"]


def test_an_empty_key_press_fails_through_the_delegating_executor():
    from qontinui.action_executors.delegating_executor import DelegatingActionExecutor

    executor = DelegatingActionExecutor(SimpleNamespace(workflows=[]))
    executor.context.keyboard = FakeKeyboard([])
    action = Action(id="a1", type="KEY_PRESS", config={"keys": []})
    assert asyncio.run(executor.execute_action(action)) is False


def test_modifier_names_are_the_hal_keyboards():
    """Exactly the names the HAL keyboard resolves to a modifier key."""
    from pynput.keyboard import Key as PynputKey

    from qontinui.hal.implementations.keyboard_operations import (
        PYAUTOGUI_KEY_ALIASES,
        KeyboardOperations,
    )
    from qontinui.hal.interfaces.keyboard_controller import Key

    modifiers = {
        getattr(PynputKey, f"{name}{side}")
        for name in ("alt", "shift", "ctrl", "cmd")
        for side in ("", "_l", "_r")
    }
    resolve = KeyboardOperations(None)._get_pynput_key  # type: ignore[arg-type]
    names = {key.value for key in Key} | set(PYAUTOGUI_KEY_ALIASES)
    assert MODIFIER_KEY_NAMES == {n for n in names if resolve(n) in modifiers}
