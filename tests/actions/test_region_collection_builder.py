"""Regions of an object collection are searched where they were given."""

from types import SimpleNamespace

import pytest

from qontinui.actions.object_collection import ObjectCollectionBuilder
from qontinui.coordinates import CoordinateService
from qontinui.coordinates.virtual_desktop import VirtualDesktopInfo
from qontinui.find.match import Match
from qontinui.model.element import Location, Region
from qontinui.model.match import Match as ModelMatch
from qontinui.model.state import StateRegion
from qontinui.monitor import monitor_manager

ORIGINS = [(-1920, 700), (0, 0)]


@pytest.fixture(autouse=True)
def monitors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two monitors, of which the first one does not begin at (0, 0)."""

    def to_global(x: int, y: int, monitor: int) -> tuple[int, int]:
        left, top = ORIGINS[monitor]
        return left + x, top + y

    manager = SimpleNamespace(to_global_coordinates=to_global)
    monkeypatch.setattr(monitor_manager, "MonitorManager", lambda: manager)

    size = {"width": 1920, "height": 1080}
    first, second = ({"left": left, "top": top, **size} for left, top in ORIGINS)
    desktop = {"left": -1920, "top": 0, "width": 3840, "height": 1780}
    service = CoordinateService.__new__(CoordinateService)
    service._virtual_desktop = VirtualDesktopInfo.from_mss_monitors([desktop, first, second])
    monkeypatch.setattr(CoordinateService, "_instance", service)


def searched(builder: ObjectCollectionBuilder) -> list[tuple[int, int, int, int]]:
    regions = [r.get_search_region() for r in builder.build().state_regions]
    return [(r.x, r.y, r.width, r.height) for r in regions]


def test_a_plain_region_is_absolute():
    region = Region(10, 20, 30, 40)
    assert searched(ObjectCollectionBuilder().with_regions(region)) == [(10, 20, 30, 40)]


@pytest.mark.parametrize("monitor", [0, 1])
def test_a_state_region_stays_on_its_monitor(monitor: int):
    region = StateRegion(Region(10, 20, 30, 40), monitors=[monitor])
    left, top = ORIGINS[monitor]
    assert searched(ObjectCollectionBuilder().with_regions(region)) == [
        (left + 10, top + 20, 30, 40)
    ]


def test_the_grid_of_a_plain_region_is_absolute():
    builder = ObjectCollectionBuilder().with_grid_subregions(1, 2, Region(10, 20, 30, 40))
    assert searched(builder) == [(10, 20, 15, 40), (25, 20, 15, 40)]


@pytest.mark.parametrize("monitor", [0, 1])
def test_the_grid_of_a_state_region_stays_on_its_monitor(monitor: int):
    region = StateRegion(Region(10, 20, 30, 40), monitors=[monitor])
    left, top = ORIGINS[monitor]

    builder = ObjectCollectionBuilder().with_grid_subregions(1, 2, region)

    assert searched(builder) == [
        (left + 10, top + 20, 15, 40),
        (left + 25, top + 20, 15, 40),
    ]
    assert [r.monitors for r in builder.build().state_regions] == [[monitor]] * 2


@pytest.mark.parametrize("wrapped", [False, True])
def test_the_region_of_a_match_is_relative_to_the_virtual_desktop(wrapped: bool):
    """The first monitor begins 700 below the desktop, so it is not its origin."""
    found = ModelMatch.from_region(Region(10, 20, 30, 40))
    match = Match(found) if wrapped else found

    builder = ObjectCollectionBuilder().with_match_objects_as_regions(match)

    assert searched(builder) == [(-1910, 20, 30, 40)]
    [region] = builder.build().state_regions
    center = region.get_center()
    aim = Match(found).screen_point()
    assert (center.x, center.y) == (aim.x, aim.y)


def test_the_region_of_a_match_in_screen_coordinates_stays_there():
    found = ModelMatch.from_region(Region(10, 20, 30, 40))
    match = Match(found, in_screen_coordinates=True)
    builder = ObjectCollectionBuilder().with_match_objects_as_regions(match)
    assert searched(builder) == [(10, 20, 30, 40)]


def test_a_match_without_a_region_is_refused():
    match = ModelMatch(target=Location(5, 6), name="spot")
    with pytest.raises(ValueError, match="has no region to act on"):
        ObjectCollectionBuilder().with_match_objects_as_regions(match)
