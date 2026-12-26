"""Measuring the screen for a Region that is built without a size."""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from qontinui.model.element import Region, region_factory


class _Display:
    """Stands in for tkinter, and counts the windows opened."""

    def __init__(self) -> None:
        self.size = (800, 600)
        self.fails = False
        self.windows = 0
        self.closed = 0

    def Tk(self) -> SimpleNamespace:
        self.windows += 1
        time.sleep(0.02)  # Long enough for other threads to arrive
        if self.fails:
            raise RuntimeError("no display")
        return SimpleNamespace(
            withdraw=lambda: None,
            winfo_screenwidth=lambda: self.size[0],
            winfo_screenheight=lambda: self.size[1],
            destroy=self._close,
        )

    def _close(self) -> None:
        self.closed += 1


@pytest.fixture
def display(monkeypatch: pytest.MonkeyPatch) -> _Display:
    display = _Display()
    monkeypatch.setitem(sys.modules, "tkinter", display)  # type: ignore[arg-type]
    monkeypatch.setattr(region_factory, "_measured", None)
    monkeypatch.delenv("SCREEN_WIDTH", raising=False)
    monkeypatch.delenv("SCREEN_HEIGHT", raising=False)
    return display


@pytest.fixture
def clock(display: _Display, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    clock = SimpleNamespace(now=1000.0)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(region_factory, "time", clock)
    return clock


def _size() -> tuple[int, int]:
    region = Region()
    return region.width, region.height


def test_two_regions_open_one_window(display: _Display):
    assert [_size(), _size()] == [(800, 600)] * 2

    assert (display.windows, display.closed) == (1, 1)


def test_screen_is_measured_again_after_a_minute(display: _Display, clock: SimpleNamespace):
    assert _size() == (800, 600)
    display.size = (1024, 768)

    clock.now += 59
    assert _size() == (800, 600)
    clock.now += 1
    assert _size() == (1024, 768)


def test_environment_is_read_on_every_call(display: _Display, monkeypatch: pytest.MonkeyPatch):
    assert _size() == (800, 600)

    monkeypatch.setenv("SCREEN_WIDTH", "640")
    monkeypatch.setenv("SCREEN_HEIGHT", "480")
    assert _size() == (640, 480)
    monkeypatch.delenv("SCREEN_WIDTH")
    assert _size() == (800, 600)

    assert display.windows == 1


def test_fallback_is_not_kept(display: _Display):
    display.fails = True
    assert _size() == (1920, 1080)

    display.fails = False
    assert _size() == (800, 600)


def test_threads_share_one_measurement(display: _Display):
    start = threading.Barrier(8)

    def size(_: int) -> tuple[int, int]:
        start.wait()
        return _size()

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(size, range(8))) == {(800, 600)}

    assert display.windows == 1
