"""The keyboard primitives apply the options they declare."""

from qontinui.actions import KeyUpOptions, TypeOptionsBuilder
from qontinui.actions.action_options import TypeOptions
from qontinui.actions.pure import ActionResult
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


def test_key_up_can_leave_modifiers_held(monkeypatch):
    pure = RecordingPure()
    action = KeyUp(KeyUpOptions().release_modifiers(False))
    action._pure = pure  # type: ignore[assignment]
    monkeypatch.setattr(action, "execute", lambda run, target=None: run())

    assert action.execute_key("x").success
    assert pure.calls == [("up", "x")]
