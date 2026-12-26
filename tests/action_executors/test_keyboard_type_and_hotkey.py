"""HOTKEY is executed, and TYPE honours its configuration.

Every test drives recording fakes; no real keyboard or mouse is used.
"""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from qontinui.action_executors.keyboard import KeyboardActionExecutor
from qontinui.action_executors.registry import get_executor_class
from qontinui.config import Action, get_typed_config
from qontinui.exceptions import ActionExecutionError

SELECT_ALL = "cmd" if sys.platform == "darwin" else "ctrl"


class Rig:
    def __init__(self) -> None:
        self.log: list[tuple[Any, ...]] = []
        self.fail: set[tuple[str, str]] = set()
        keyboard = SimpleNamespace(
            press=lambda k: self._do("press", k),
            down=lambda k: self._do("down", k),
            up=lambda k: self._do("up", k),
            type=self._type,
        )
        mouse = SimpleNamespace(click=self._click)
        context: Any = SimpleNamespace(
            keyboard=keyboard,
            mouse=mouse,
            time=SimpleNamespace(wait=lambda s: self.log.append(("wait", s))),
            defaults=None,
            variable_context=None,
            hal_container=None,
            last_action_result=None,
            emit_action_event=lambda *_args: None,
        )
        self.executor = KeyboardActionExecutor(context)

    def _do(self, operation: str, key: str) -> bool:
        self.log.append((operation, key))
        return (operation, key) not in self.fail

    def _type(self, text: str, interval: float = 0.0) -> bool:
        self.log.append(("type", text, interval))
        return ("type", text) not in self.fail

    def _click(self, *location: int) -> bool:
        self.log.append(("click", *location))
        return True

    def run(self, action_type: str, **config: Any) -> bool:
        action = Action(id="a1", type=action_type, config=config)
        return asyncio.run(self.executor.execute(action, get_typed_config(action)))


@pytest.fixture
def rig() -> Rig:
    return Rig()


class TestHotkey:
    def test_is_registered_to_the_keyboard_executor(self):
        assert get_executor_class("HOTKEY") is KeyboardActionExecutor

    def test_holds_all_but_the_last_key_while_pressing_it(self, rig: Rig):
        assert rig.run("HOTKEY", hotkey="CTRL+SHIFT+S") is True
        assert rig.log == [
            ("down", "ctrl"),
            ("down", "shift"),
            ("down", "s"),
            ("wait", 0.05),
            ("up", "s"),
            ("up", "shift"),
            ("up", "ctrl"),
        ]

    def test_hold_duration_is_in_milliseconds(self, rig: Rig):
        rig.run("HOTKEY", hotkey="alt+f4", holdDuration=200)
        assert ("wait", 0.2) in rig.log

    @pytest.mark.parametrize("hotkey", ["ctrl++", "+"])
    def test_a_trailing_plus_is_the_plus_key(self, rig: Rig, hotkey: str):
        assert rig.run("HOTKEY", hotkey=hotkey, holdDuration=0) is True
        assert ("press", "+") in rig.log

    def test_an_unparsed_string_names_one_key(self, rig: Rig):
        rig.run("HOTKEY", hotkey="F5", parseString=False, holdDuration=0)
        assert rig.log == [("press", "f5")]

    @pytest.mark.parametrize("hotkey", ["", "ctrl+", "+c"])
    def test_an_empty_key_name_fails_before_any_press(self, rig: Rig, hotkey: str):
        with pytest.raises(ActionExecutionError):
            rig.run("HOTKEY", hotkey=hotkey)
        assert rig.log == []

    def test_a_failed_press_leaves_no_key_down(self, rig: Rig):
        rig.fail.add(("down", "s"))
        assert rig.run("HOTKEY", hotkey="ctrl+s") is False
        assert rig.log[-2:] == [("up", "s"), ("up", "ctrl")]


class TestType:
    def test_type_delay_is_in_milliseconds(self, rig: Rig):
        assert rig.run("TYPE", text="hi", typeDelay=250) is True
        assert rig.log == [("type", "hi", 0.25)]

    def test_modifiers_are_held_while_typing_and_released_before_enter(self, rig: Rig):
        rig.run("TYPE", text="hi", modifiers=["SHIFT"], pressEnter=True)
        assert rig.log == [
            ("down", "SHIFT"),
            ("type", "hi", 0.0),
            ("up", "SHIFT"),
            ("press", "enter"),
        ]

    def test_modifiers_are_released_when_typing_fails(self, rig: Rig):
        rig.fail.add(("type", "hi"))
        assert rig.run("TYPE", text="hi", modifiers=["shift"]) is False
        assert rig.log[-1] == ("up", "shift")

    def test_clear_before_selects_all_and_deletes(self, rig: Rig):
        rig.run("TYPE", text="hi", clearBefore=True)
        assert rig.log == [
            ("down", SELECT_ALL),
            ("press", "a"),
            ("up", SELECT_ALL),
            ("press", "delete"),
            ("type", "hi", 0.0),
        ]

    def test_click_target_is_clicked_first(self, rig: Rig):
        target = {"type": "coordinates", "coordinates": {"x": 3, "y": 4}}
        rig.run("TYPE", text="hi", clickTarget=target)
        assert rig.log == [("click", 3, 4), ("type", "hi", 0.0)]

    def test_current_position_click_target_clicks_in_place(self, rig: Rig):
        rig.run("TYPE", text="hi", clickTarget={"type": "currentPosition"})
        assert rig.log[0] == ("click",)

    def test_nothing_is_typed_when_the_target_is_not_found(self, rig: Rig):
        assert (
            rig.run("TYPE", text="hi", clickTarget={"type": "lastFindResult"}) is False
        )
        assert rig.log == []

    def test_a_refused_enter_fails_the_action(self, rig: Rig):
        rig.fail.add(("press", "enter"))
        assert rig.run("TYPE", text="hi", pressEnter=True) is False

    def test_a_negative_type_delay_fails_before_typing(self, rig: Rig):
        with pytest.raises(ActionExecutionError):
            rig.run("TYPE", text="hi", typeDelay=-1)
        assert rig.log == []

    def test_clear_before_with_empty_text_empties_the_field(self, rig: Rig):
        assert rig.run("TYPE", text="", clearBefore=True) is True
        assert ("press", "delete") in rig.log

    def test_empty_text_alone_still_fails(self, rig: Rig):
        assert rig.run("TYPE", text="") is False
        assert rig.log == []

    def test_empty_text_is_not_sent_to_the_accessibility_path(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ):
        async def never(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("the accessibility path cannot empty a field")

        monkeypatch.setattr(
            "qontinui.action_executors.accessibility_action.try_accessibility_type",
            never,
        )
        rig.executor.context.hal_container = object()
        rig.executor.context.last_action_result = object()

        assert rig.run("TYPE", text="", clearBefore=True) is True
        assert ("press", "delete") in rig.log


@pytest.mark.parametrize("use_all, typed", [(False, "foo"), (True, "barfoo")])
def test_type_takes_one_or_every_named_state_string(
    rig: Rig, use_all: bool, typed: str
):
    strings = [
        SimpleNamespace(id="a", value="foo"),
        SimpleNamespace(id="b", value="bar"),
        SimpleNamespace(id="c", value="not named"),
    ]
    state = SimpleNamespace(state_strings=strings)
    rig.executor.context.config = SimpleNamespace(state_map={"s": state})

    source = {"stateId": "s", "stringIds": ["b", "a"], "useAll": use_all}

    assert rig.run("TYPE", textSource=source) is True
    assert [entry[1] for entry in rig.log if entry[0] == "type"] == [typed]
