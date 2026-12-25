"""Search regions stored on a StateImage or Pattern are absolute.

A find on a given monitor takes a region relative to it, so building the
options must convert a stored region exactly once.
"""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from qontinui.actions.find import FindAction
from qontinui.actions.find.find_options_builder import (
    CascadeContext,
    build_find_options,
)
from qontinui.config.config_adapter import ConfigAdapter
from qontinui.config.framework_settings import get_settings
from qontinui.config.models.search import SearchOptions
from qontinui.coordinates import CoordinateService
from qontinui.coordinates.types import MonitorInfo
from qontinui.coordinates.virtual_desktop import VirtualDesktopInfo
from qontinui.model.element import Image, Pattern, Region
from qontinui.model.search_regions import SearchRegions
from qontinui.model.state.state_image import StateImage

from .test_search_region_applied_once import FakeScreen, make_find, pattern

__all__ = ["make_find", "pattern"]  # fixtures

PRIMARY = MonitorInfo(0, 0, 0, 1000, 900, True)
LEFT = MonitorInfo(1, -800, 100, 800, 700, False)

ON_LEFT = Region(-300, 500, 200, 200)
ON_LEFT_RELATIVE = Region(500, 400, 200, 200)
ON_PRIMARY = Region(500, 500, 200, 200)


@pytest.fixture(autouse=True)
def two_monitors(monkeypatch):
    desktop = VirtualDesktopInfo(-800, 0, 1800, 900, (PRIMARY, LEFT))
    service = SimpleNamespace(get_virtual_desktop=lambda: desktop)
    monkeypatch.setattr(CoordinateService, "get_instance", lambda: service)


def _state_image(*regions):
    image = StateImage(image=Image(name="icon"))
    return image.set_search_regions(SearchRegions(list(regions)))


def _region(monitor_index, **sources):
    ctx = CascadeContext(monitor_index=monitor_index, **sources)
    return build_find_options(ctx).search_region


def _stored_everywhere(region):
    pixels = np.zeros((4, 4, 3), np.uint8)
    stored = Pattern("icon", "icon", pixels, np.ones((4, 4), np.uint8))
    return [
        {"state_image": _state_image(region)},
        {"state_image": StateImage(image=Image(name="i")).set_search_region(region)},
        {"pattern": stored.with_search_region(region)},
    ]


@pytest.mark.parametrize("source", range(3))
def test_stored_region_becomes_relative_to_the_monitor(source):
    stored = _stored_everywhere(ON_LEFT)[source]

    assert _region(1, **stored) == ON_LEFT_RELATIVE


@pytest.mark.parametrize("source", range(3))
def test_stored_region_stays_absolute_without_a_monitor(source):
    assert _region(None, **_stored_everywhere(ON_LEFT)[source]) == ON_LEFT


def test_the_region_on_the_searched_monitor_is_picked():
    assert _region(1, state_image=_state_image(ON_PRIMARY, ON_LEFT)) == ON_LEFT_RELATIVE


def test_a_region_off_the_monitor_does_not_become_a_full_screen_search():
    region = _region(1, state_image=_state_image(ON_PRIMARY))

    assert region == Region(1300, 400, 200, 200)
    assert region.x >= LEFT.width


def test_unknown_monitor_is_an_error():
    with pytest.raises(ValueError, match="monitor index: 7"):
        _region(7, state_image=_state_image(ON_LEFT))


def test_a_region_given_with_the_search_is_already_relative():
    given = {"x": 500, "y": 400, "width": 200, "height": 200}
    options = SearchOptions(searchRegions=[given])

    region = _region(1, search_options=options, state_image=_state_image(ON_LEFT))

    assert region.model_dump() == given


def test_adapter_regions_for_a_monitor_cover_exactly_that_monitor(monkeypatch):
    monitors = {0: PRIMARY, 1: LEFT}
    manager = SimpleNamespace(get_monitor_info=monitors.get)
    monkeypatch.setattr(
        "qontinui.monitor.monitor_manager.MonitorManager", lambda: manager
    )
    regions = ConfigAdapter()._create_search_regions_for_monitors([0, 1])

    region = _region(1, state_image=_state_image(*regions.regions))

    assert region == Region(0, 0, LEFT.width, LEFT.height)


def test_a_find_on_the_monitor_searches_the_stored_region(make_find, pattern):
    monitors = [(m.x, m.y, m.width, m.height) for m in (PRIMARY, LEFT)]
    find = make_find(FakeScreen([(-250, 550)], monitors))
    options = build_find_options(
        CascadeContext(state_image=_state_image(ON_LEFT), monitor_index=1)
    )

    result = find._execute_single(pattern, options)

    assert [(m.region.x, m.region.y) for m in result.matches.to_list()] == [(550, 450)]


def test_a_mock_find_needs_no_monitor(monkeypatch, pattern):
    def no_display():
        raise RuntimeError("no display")

    monkeypatch.setattr(CoordinateService, "get_instance", no_display)
    monkeypatch.setattr(get_settings().core, "mock", True)
    ctx = CascadeContext(state_image=_state_image(ON_LEFT), monitor_index=7)

    result = asyncio.run(FindAction().find(pattern, build_find_options(ctx)))

    assert result.found
