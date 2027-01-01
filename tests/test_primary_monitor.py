"""The monitor that the system calls the main one is the one that is marked and used."""

from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from PIL import Image

from qontinui import linked_regions
from qontinui.coordinates import CoordinateService, ScreenPoint
from qontinui.extraction.runtime.uitars.executor import UITARSExecutor
from qontinui.extraction.runtime.uitars.explorer import UITARSExplorer
from qontinui.extraction.runtime.uitars.models import UITARSAction, UITARSActionType
from qontinui.find.screenshot.pure_actions_provider import PureActionsScreenshotProvider
from qontinui.hal import config as hal_config
from qontinui.hal.config import HALConfig
from qontinui.hal.implementations.mss_capture import MSSScreenCapture
from qontinui.hal.interfaces.mouse_controller import MouseButton
from qontinui.linked_regions import captured_areas
from qontinui.model.element import Region
from qontinui.monitor.monitor_manager import MonitorManager
from qontinui.screen.capture import ScreenCapture
from qontinui.vga.runtime import VgaAction, VgaRuntime
from qontinui.vga.state_machine import BBox, VgaElement, VgaState, VgaStateMachine

# The first monitor listed is the one at the origin, so neither "the first" nor "the
# closest to (0, 0)" finds the second one
BOUNDS = [(0, 0, 50, 30), (0, 0, 20, 30), (20, 10, 30, 20)]
SECOND_MARKED = (False, True)
NONE_MARKED = (False, False)
NO_KEY = (None, None)


class FakeMss:
    """MSS with a given monitor list. It remembers what was grabbed."""

    def __init__(self, marks: tuple[bool | None, ...]) -> None:
        keys = ("left", "top", "width", "height")
        self.monitors: list[dict[str, Any]] = [
            dict(zip(keys, bound, strict=True)) for bound in BOUNDS
        ]
        for monitor, mark in zip(self.monitors[1:], marks, strict=True):
            if mark is not None:
                monitor["is_primary"] = mark
        self.grabbed: list[tuple[int, int, int, int]] = []

    def __enter__(self) -> "FakeMss":
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def close(self) -> None:
        pass

    def grab(self, monitor: dict[str, Any]) -> Any:
        width, height = monitor["width"], monitor["height"]
        self.grabbed.append((monitor["left"], monitor["top"], width, height))
        return _Shot(width, height)


class _Shot:
    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.bgra = bytes(width * height * 4)

    def __array__(self, *args: Any, **kwargs: Any) -> np.ndarray[Any, Any]:
        return np.zeros((self.height, self.width, 4), dtype=np.uint8)


def _use(monkeypatch: pytest.MonkeyPatch, marks: tuple[bool | None, ...]) -> FakeMss:
    """Let everything that lists monitors see these, and no others."""
    fake = FakeMss(marks)
    monkeypatch.setenv("DISPLAY", ":0")  # Without it the manager detects nothing
    monkeypatch.setattr("mss.mss", lambda *args, **kwargs: fake)
    monkeypatch.setattr(
        MSSScreenCapture, "_create_mss_instance", staticmethod(lambda: fake)
    )
    monkeypatch.setattr(CoordinateService, "_instance", None)
    return fake


def test_a_desktop_that_starts_before_every_monitor_gives_the_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On X11 the whole-desktop picture is of the root window, gaps included."""
    fake = _use(monkeypatch, SECOND_MARKED)
    for monitor in fake.monitors[1:]:
        monitor["left"] += 7
        monitor["top"] += 9
    config = HALConfig(enable_multi_monitor=True)
    monkeypatch.setattr(hal_config, "_config", config)
    monkeypatch.setattr(linked_regions, "_is_mock", lambda: False)

    capture = MSSScreenCapture(config)
    capture.capture_screen(None)

    assert fake.grabbed == [BOUNDS[0]]
    assert PureActionsScreenshotProvider(capture).frame_origin() == (0, 0)
    service = CoordinateService.get_instance()
    assert service.match_to_screen(3, 4) == ScreenPoint(3, 4)
    assert captured_areas(None) == [Region(*BOUNDS[0])]


@pytest.mark.parametrize(
    "marks, marked, used",
    [(SECOND_MARKED, 1, 1), (NONE_MARKED, None, 0), (NO_KEY, None, 0)],
    ids=["second-marked", "none-marked", "no-key"],
)
def test_only_the_monitor_the_system_marks_is_marked(
    monkeypatch: pytest.MonkeyPatch,
    marks: tuple[bool | None, ...],
    marked: int | None,
    used: int,
):
    _use(monkeypatch, marks)
    expected = [index == marked for index in range(2)]

    capture = MSSScreenCapture(HALConfig())
    assert [m.is_primary for m in capture.get_monitors()] == expected
    assert capture.get_primary_monitor().index == used

    desktop = CoordinateService.get_instance().get_virtual_desktop()
    assert [m.is_primary for m in desktop.monitors] == expected
    primary = desktop.get_primary_monitor()
    assert primary is not None and primary.index == used

    manager = MonitorManager()
    assert [m.is_primary for m in manager.monitor_cache.values()] == expected
    assert manager.primary_monitor_index == used


def test_the_monitor_the_system_calls_main_is_the_one_marked(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(monkeypatch, SECOND_MARKED)
    monitors = MSSScreenCapture(HALConfig()).get_monitors()
    desktop = CoordinateService.get_instance().get_virtual_desktop()

    assert [m.index for m in monitors if m.is_primary] == [1]
    assert [m.index for m in desktop.monitors if m.is_primary] == [1]


@pytest.mark.parametrize(
    "marks, used",
    [(SECOND_MARKED, 1), (NONE_MARKED, 0)],
    ids=["second-marked", "none-marked"],
)
def test_with_multi_monitor_off_the_picture_and_its_origin_are_of_one_monitor(
    monkeypatch: pytest.MonkeyPatch, marks: tuple[bool | None, ...], used: int
):
    fake = _use(monkeypatch, marks)
    config = HALConfig(enable_multi_monitor=False)
    monkeypatch.setattr(hal_config, "_config", config)
    monkeypatch.setattr(linked_regions, "_is_mock", lambda: False)
    left, top, width, height = bounds = BOUNDS[used + 1]

    capture = MSSScreenCapture(config)
    image = capture.capture_screen(None)

    assert fake.grabbed == [bounds]
    assert image.size == (width, height)
    provider = PureActionsScreenshotProvider(capture)
    assert provider.frame_origin() == (left, top)
    service = CoordinateService.get_instance()
    assert service.match_to_screen(3, 4) == ScreenPoint(left + 3, top + 4)
    assert captured_areas(None) == [Region(*bounds)]


@pytest.mark.parametrize(
    "marks, used",
    [(SECOND_MARKED, 1), (NO_KEY, 0)],
    ids=["second-marked", "no-key"],
)
@pytest.mark.asyncio
async def test_ui_tars_looks_at_the_main_monitor_and_acts_on_it(
    marks: tuple[bool | None, ...], used: int
):
    fake = FakeMss(marks)
    bounds = BOUNDS[used + 1]

    executor = UITARSExecutor(MagicMock(), MagicMock())
    executor._screen_capture = fake
    assert await executor._capture_screenshot() is not None

    explorer = UITARSExplorer(provider=MagicMock())
    explorer._screen_capture = fake
    await explorer._capture_screenshot_array()
    assert fake.grabbed == [bounds, bounds]

    acted = AsyncMock(return_value=True)
    explorer._execute_hal_action = acted  # type: ignore[method-assign]
    drag = UITARSAction(UITARSActionType.DRAG, x=1, y=2, end_x=5, end_y=6)
    assert await explorer._execute_action(drag)
    sent = acted.call_args.kwargs
    left, top = bounds[:2]
    assert (sent["x"], sent["y"]) == (left + 1, top + 2)
    assert (sent["end_x"], sent["end_y"]) == (left + 5, top + 6)

    await explorer._execute_action(UITARSAction(UITARSActionType.TYPE, text="a"))
    assert acted.call_args.kwargs["x"] is None


def test_what_finds_an_image_on_the_captured_monitor_gives_its_place_on_the_screen(
    monkeypatch: pytest.MonkeyPatch,
):
    _use(monkeypatch, SECOND_MARKED)
    screen = ScreenCapture.__new__(ScreenCapture)
    screen.hal_capture = MSSScreenCapture(HALConfig(enable_multi_monitor=False))
    screen.hal_matcher = MagicMock()
    match = SimpleNamespace(x=3, y=4, width=2, height=2)
    screen.hal_matcher.find_pattern.return_value = match
    screen.hal_matcher.find_all_patterns.return_value = [match]
    needle = Image.new("RGB", (2, 2))

    assert screen.find_on_screen(needle) == (23, 14, 2, 2)
    assert screen.find_all_on_screen(needle) == [(23, 14, 2, 2)]


@pytest.mark.parametrize("kind", ["click", "type"])
def test_the_vga_runtime_clicks_on_the_captured_monitor(
    monkeypatch: pytest.MonkeyPatch, kind: Literal["click", "type"]
):
    _use(monkeypatch, SECOND_MARKED)
    capture = MSSScreenCapture(HALConfig(enable_multi_monitor=False))
    client, mouse = MagicMock(), MagicMock()
    client.ground.return_value = SimpleNamespace(x=5, y=6, confidence=1.0)
    element = VgaElement(label="Save", prompt="save", bbox=BBox(x=4, y=5, w=2, h=2))
    state = VgaState(name="window", elements=[element])
    machine = VgaStateMachine(name="app", target_process="app", target_os="linux", states=[state])
    runtime = VgaRuntime(client, mouse, MagicMock(), capture)

    action = VgaAction(kind=kind, element_id=element.id, text="a")
    (event,) = runtime.execute(machine, [action]).events

    mouse.click_at.assert_called_once_with(25, 16, button=MouseButton.LEFT)
    # The box stays in the picture, where it is compared with the stored one
    assert event.bbox_pred == element.bbox
