"""Shortcut characters that pynput would send as a Windows Unicode packet."""

from contextlib import contextmanager

import pytest
from pynput.keyboard import Key, KeyCode

from qontinui.actions.action_options import KeyDownOptions
from qontinui.actions.pure import ActionResult
from qontinui.exceptions import InputControlError
from qontinui.hal.implementations import keyboard_operations as module
from qontinui.primitives import KeyDown, TypeText
from qontinui.primitives import keyboard as primitives

#: VkKeyScanW answers on a US layout: (shift state << 8) | virtual key
US_LAYOUT = {"a": 0x41, "=": 0xBB, "+": 0x1BB}


class FakeKeyboard:
    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []
        self.held: set[object] = set()

    @property
    @contextmanager
    def modifiers(self):
        yield {k for k in self.held if k in (Key.ctrl, Key.alt, Key.cmd, Key.shift)}

    def press(self, key: object) -> None:
        self.held.add(key)
        self.events.append(("press", key))

    def type(self, text: str) -> None:
        self.events.append(("type", text))

    def release(self, key: object) -> None:
        self.held.discard(key)
        self.events.append(("release", key))


def rig(monkeypatch, platform="win32", layout=US_LAYOUT):
    monkeypatch.setattr(module.sys, "platform", platform)
    fake = FakeKeyboard()
    operations = module.KeyboardOperations(fake)  # type: ignore[arg-type]
    monkeypatch.setattr(operations, "_scan_char", lambda c: layout.get(c, -1))
    return operations, fake


def test_a_letter_the_layout_cannot_type_goes_as_its_virtual_key(monkeypatch):
    operations, fake = rig(monkeypatch, layout={})
    operations.hotkey("ctrl", "a")
    assert ("press", KeyCode.from_vk(0x41)) in fake.events
    assert fake.held == set()


def test_the_release_matches_the_press_after_the_modifier_is_gone(monkeypatch):
    operations, fake = rig(monkeypatch, layout={})
    operations.key_down("ctrl")
    operations.key_down("a")
    operations.key_up("ctrl")
    operations.key_up("a")
    assert fake.events[-1] == ("release", KeyCode.from_vk(0x41))
    assert fake.held == set()


def test_a_shifted_symbol_without_shift_fails_and_holds_nothing(monkeypatch):
    operations, fake = rig(monkeypatch)
    with pytest.raises(InputControlError, match="add shift"):
        operations.hotkey("ctrl", "+")
    assert fake.held == set()


def test_a_shifted_symbol_with_shift_goes_as_its_virtual_key(monkeypatch):
    operations, fake = rig(monkeypatch)
    operations.hotkey("ctrl", "shift", "+")
    assert ("press", KeyCode.from_vk(0xBB)) in fake.events


@pytest.mark.parametrize(
    "platform,keys",
    [("win32", ("+",)), ("win32", ("ctrl", "a")), ("linux", ("ctrl", "+"))],
)
def test_other_keys_are_sent_as_given(monkeypatch, platform, keys):
    operations, fake = rig(monkeypatch, platform=platform)
    operations.hotkey(*keys)
    assert ("press", keys[-1]) in fake.events


@pytest.fixture(autouse=True)
def no_real_input(monkeypatch):
    """The primitives build the real HAL on construction; CI has no display."""
    monkeypatch.setattr(primitives, "PureActions", lambda: None)


class FailingPure:
    def __init__(self, fail_on: str) -> None:
        self.fail_on = fail_on
        self.held: list[str] = []

    def key_down(self, key: str) -> ActionResult:
        self.held.append(key)
        return ActionResult(success=key != self.fail_on, data=key)

    def key_up(self, key: str) -> ActionResult:
        self.held.remove(key)
        return ActionResult(success=True, data=key)


def test_primitive_key_down_releases_what_it_pressed_when_a_press_fails(monkeypatch):
    config = KeyDownOptions()
    action = KeyDown(config)
    pure = FailingPure(fail_on="x")
    action._pure = pure  # type: ignore[assignment]
    monkeypatch.setattr(action, "execute", lambda run, target=None: run())
    monkeypatch.setattr(config, "_modifiers", [type("M", (), {"value": "ctrl"})()])
    result = action.execute_key("x")
    assert not result.success
    assert pure.held == []


def test_typing_under_ctrl_sends_virtual_keys_or_fails(monkeypatch):
    operations, fake = rig(monkeypatch, layout={})
    operations.key_down("ctrl")
    operations.type_text("a")
    assert ("press", KeyCode.from_vk(0x41)) in fake.events
    with pytest.raises(InputControlError):
        operations.type_text("+")


def test_typing_without_a_modifier_is_left_to_pynput(monkeypatch):
    operations, fake = rig(monkeypatch)
    operations.type_text("a+")
    assert fake.events == [("type", "a+")]


def test_a_non_bmp_character_has_no_virtual_key():
    assert module.KeyboardOperations._scan_char("\U0001f600") == -1


def test_a_release_that_fails_after_the_hold_fails_the_action(monkeypatch):
    class StuckPure(FailingPure):
        def key_up(self, key: str) -> ActionResult:
            return ActionResult(success=False, error="stuck")

        def wait(self, duration: float) -> None:
            pass

    config = KeyDownOptions()
    action = KeyDown(config)
    action._pure = StuckPure(fail_on="")  # type: ignore[assignment]
    monkeypatch.setattr(action, "execute", lambda run, target=None: run())
    monkeypatch.setattr(config, "_hold_duration", 1.0)
    assert not action.execute_key("x").success


def test_type_text_primitive_releases_modifiers_on_interrupt(monkeypatch):
    class InterruptedPure(FailingPure):
        def type_character(self, char: str) -> ActionResult:
            raise KeyboardInterrupt

    pure = InterruptedPure(fail_on="")
    action = TypeText(pure_actions=pure)  # type: ignore[arg-type]
    monkeypatch.setattr(action, "execute", lambda run, target=None: run())
    monkeypatch.setattr(
        action._config, "_modifiers", [type("M", (), {"value": "ctrl"})()], False
    )
    with pytest.raises(KeyboardInterrupt):
        action.execute_text("abc")
    assert pure.held == []


def test_a_refused_text_sends_nothing(monkeypatch):
    operations, fake = rig(monkeypatch)
    operations.key_down("ctrl")
    before = list(fake.events)
    with pytest.raises(InputControlError):
        operations.type_text("a+")
    assert fake.events == before


def test_meta_is_the_command_key(monkeypatch):
    operations, fake = rig(monkeypatch)
    operations.key_down("meta")
    assert fake.events == [("press", Key.cmd)]


def test_an_interrupted_release_after_the_hold_is_retried(monkeypatch):
    class InterruptedOnce(FailingPure):
        interrupted = False

        def key_up(self, key: str) -> ActionResult:
            if not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt
            if key in self.held:
                self.held.remove(key)
            return ActionResult(success=True, data=key)

        def wait(self, duration: float) -> None:
            pass

    config = KeyDownOptions()
    action = KeyDown(config)
    pure = InterruptedOnce(fail_on="")
    action._pure = pure  # type: ignore[assignment]
    monkeypatch.setattr(action, "execute", lambda run, target=None: run())
    monkeypatch.setattr(config, "_hold_duration", 1.0)
    monkeypatch.setattr(config, "_modifiers", [type("M", (), {"value": "ctrl"})()])
    with pytest.raises(KeyboardInterrupt):
        action.execute_key("x")
    assert pure.held == []
