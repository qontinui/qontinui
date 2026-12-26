"""A match points at its place in the region, not at (0, 0), where the mouse would go."""

from qontinui.model.element import Location, Region
from qontinui.model.element.position import Position
from qontinui.model.match import Match, MatchBuilder

REGION = Region(100, 200, 40, 20)


def _point(match):
    return match.target.x, match.target.y


def test_from_region_targets_the_centre():
    match = Match.from_region(REGION)
    assert _point(match) == (120, 210)
    assert match.get_region() == REGION


def test_set_region_moves_the_target():
    match = Match()
    match.set_region(REGION)
    assert _point(match) == (120, 210)

    match.set_region(Region(0, 0, 10, 10))
    assert _point(match) == (5, 5)


def test_set_region_keeps_a_fixed_target():
    match = Match(target=Location(x=7, y=8, fixed=True))
    match.set_region(REGION)
    assert _point(match) == (7, 8)


def test_builder_targets_the_centre_by_default():
    assert _point(MatchBuilder().set_region(REGION).build()) == (120, 210)


def test_builder_applies_position_and_offset_once():
    match = (
        MatchBuilder()
        .set_region(REGION)
        .set_position(Position(1.0, 0.0))
        .set_offset((-3, 4))
        .build()
    )
    assert _point(match) == (137, 204)
    final = match.target.get_final_location()
    assert (final.x, final.y) == (137, 204)
