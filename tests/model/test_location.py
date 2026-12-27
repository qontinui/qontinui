"""A Location is any point of the virtual desktop, also left of or above the primary."""

import pytest

from qontinui.model.element import Location, Region
from qontinui.model.element.position import Position
from qontinui.model.state.state_region import StateRegion

REGION = Region(-1900, -500, 100, 50)


def _point(location: Location) -> tuple[int, int]:
    return location.x, location.y


def test_a_region_keeps_its_negative_corners_and_centre():
    assert _point(REGION.get_center()) == (-1850, -475)
    assert _point(REGION.top_left) == (-1900, -500)
    assert _point(REGION.bottom_right) == (-1800, -450)
    assert _point(StateRegion(region=REGION).get_center()) == (-1850, -475)


@pytest.mark.parametrize(
    "location, final",
    [
        (Location(x=-10, y=5), (-30, 45)),
        (Location(x=-10, y=5, region=REGION, fixed=True), (-30, 45)),
        (Location(region=REGION, position=Position(0.5, 0.5)), (-1870, -435)),
        (Location(x=-10, y=5, region=REGION, position=Position(0.5, 0.5), fixed=True), (-30, 45)),
    ],
    ids=["absolute", "fixed-in-a-region", "relative", "fixed-with-a-position"],
)
def test_offset_moves_the_resolved_point(location: Location, final: tuple[int, int]):
    moved = location.offset(-20, 40)
    assert _point(moved) == (location.x - 20, location.y + 40)
    assert _point(moved.get_final_location()) == final
