"""FluentActions does what it was asked to, or says that it did not."""

import pytest

from qontinui.actions import pure
from qontinui.actions.fluent import FluentActions


class Device:
    """Mouse, keyboard and screen of the HAL; `fail` names a method that raises."""

    def __init__(self) -> None:
        self.log: list[tuple[object, ...]] = []
        self.fail = ""

    def __getattr__(self, name: str):
        def act(*args: object, **_kwargs: object) -> str:
            if name == self.fail:
                raise RuntimeError("device broke")
            self.log.append((name, *args))
            return f"{name} result"

        return act


@pytest.fixture
def device(monkeypatch: pytest.MonkeyPatch) -> Device:
    device = Device()
    for getter in (
        "get_mouse_controller",
        "get_keyboard_controller",
        "get_screen_capture",
    ):
        monkeypatch.setattr(pure.HALFactory, getter, lambda: device)
    monkeypatch.setattr(
        pure.time, "sleep", lambda seconds: device.log.append(("sleep", seconds))
    )
    return device


@pytest.mark.parametrize("method", ["click", "double_click", "right_click"])
def test_a_click_without_a_position_raises(device: Device, method: str):
    actions = FluentActions()

    with pytest.raises(ValueError, match="No position to click"):
        getattr(actions, method)()


@pytest.mark.parametrize("place", ["at", "move_to"])
def test_a_click_at_a_position_is_performed(device: Device, place: str):
    actions = FluentActions()
    getattr(actions, place)(0, 0).click().execute()

    assert actions.success
    assert device.log[-1][:3] == ("mouse_click", 0, 0)


def test_a_double_click_clicks_twice(device: Device):
    FluentActions().at(3, 4).double_click().execute()

    assert [entry[0] for entry in device.log] == ["mouse_click", "sleep", "mouse_click"]


def test_pause_waits_that_many_milliseconds(device: Device):
    actions = FluentActions().pause(250)
    actions.execute()

    assert device.log == [("sleep", 0.25)]
    assert actions.success


def test_screenshot_returns_the_picture(device: Device):
    actions = FluentActions().screenshot().screenshot((1, 2, 3, 4))

    whole, part = actions.execute()

    assert device.log == [("capture_screen",), ("capture_region", 1, 2, 3, 4)]
    assert (whole.data, part.data) == ("capture_screen result", "capture_region result")


def test_success_needs_every_action_to_have_run(device: Device):
    actions = FluentActions()
    assert not actions.success  # nothing to do

    actions.key("a").key("b")
    assert not actions.success  # nothing done yet

    actions.execute()
    assert actions.success

    actions.key("c")
    assert not actions.success  # the last one has not run


def test_a_failure_stops_the_chain_and_gives_the_reason(device: Device):
    device.fail = "mouse_click"
    actions = FluentActions().at(1, 2).click().key("a")

    (result,) = actions.execute()

    assert not actions.success
    assert result.error == "device broke"
    assert device.log == []


def _names(device: Device) -> list[object]:
    return [entry[0] for entry in device.log]


def test_a_hotkey_holds_the_keys_together(device: Device):
    actions = FluentActions().hotkey("ctrl", "a")
    actions.execute()

    assert actions.success
    assert device.log == [
        ("key_down", "ctrl"),
        ("key_down", "a"),
        ("key_up", "a"),
        ("key_up", "ctrl"),
    ]


def test_a_hotkey_that_breaks_releases_the_keys_it_pressed(
    device: Device, monkeypatch: pytest.MonkeyPatch
):
    def key_down(key: str) -> None:
        if key == "nosuchkey":
            raise RuntimeError("device broke")
        device.log.append(("key_down", key))

    monkeypatch.setattr(device, "key_down", key_down, raising=False)

    actions = FluentActions().hotkey("ctrl", "nosuchkey")
    (result,) = actions.execute()

    assert not actions.success
    assert result.error == "device broke"
    assert device.log == [("key_down", "ctrl"), ("key_up", "ctrl")]


def test_a_drag_goes_from_the_position_to_the_target(device: Device):
    actions = FluentActions().at(1, 2).drag_to(3, 4, 0.5).click()
    actions.execute()

    assert actions.success
    assert _names(device) == [
        "move_mouse",
        "mouse_down",
        "move_mouse",
        "mouse_up",
        "mouse_click",
    ]
    assert device.log[-1][:3] == ("mouse_click", 3, 4)


def test_a_drag_that_breaks_releases_the_button(device: Device):
    device.fail = "move_mouse"
    actions = FluentActions().drag_to(3, 4)
    (result,) = actions.execute()

    assert not actions.success
    assert result.error == "device broke"
    assert _names(device) == ["mouse_down", "mouse_up"]
