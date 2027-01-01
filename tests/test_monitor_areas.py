"""The largest rectangles that lie wholly on some monitors."""

import random
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from qontinui import linked_regions
from qontinui.coordinates import CoordinateService, VirtualDesktopInfo
from qontinui.find.search_frame import crop_to_search_regions
from qontinui.linked_regions import captured_areas, cut_to_monitors
from qontinui.model.element import Region
from qontinui.monitor_areas import joined_areas, shared_area

FIRST = Region(0, 0, 100, 80)


@pytest.mark.parametrize(
    "monitors, areas",
    [
        ([], []),
        ([FIRST], [FIRST]),
        ([FIRST, Region(100, 0, 50, 80)], [Region(0, 0, 150, 80)]),
        ([FIRST, Region(110, 0, 50, 80)], [FIRST, Region(110, 0, 50, 80)]),
        ([FIRST, Region(100, 80, 50, 80)], [FIRST, Region(100, 80, 50, 80)]),
        ([FIRST, FIRST], [FIRST]),
        ([Region(10, 10, 50, 50), FIRST], [FIRST]),
        (
            [Region(200, 0, 100, 80), FIRST, Region(100, 0, 100, 80)],
            [Region(0, 0, 300, 80)],
        ),
        # The second one is lower: the rows that both have go across the edge
        (
            [FIRST, Region(-60, 20, 60, 80)],
            [FIRST, Region(-60, 20, 60, 80), Region(-60, 20, 160, 60)],
        ),
        (
            [Region(-60, 20, 60, 80), FIRST],
            [Region(-60, 20, 60, 80), FIRST, Region(-60, 20, 160, 60)],
        ),
    ],
    ids=[
        "none",
        "one",
        "side-by-side",
        "gap",
        "corner",
        "mirrored",
        "inside",
        "three-in-a-row",
        "lower",
        "lower-listed-first",
    ],
)
def test_the_areas_of_a_layout(monitors: list[Region], areas: list[Region]):
    assert joined_areas(monitors) == areas


def _pixels(region: Region) -> set[tuple[int, int]]:
    return {
        (x, y)
        for x in range(region.x, region.x + region.width)
        for y in range(region.y, region.y + region.height)
    }


def test_a_rectangle_is_in_an_area_exactly_if_it_is_on_the_monitors():
    rng = random.Random(1)
    size = 8
    rectangles = [
        _pixels(Region(x, y, width, height))
        for x in range(size)
        for y in range(size)
        for width in range(1, size + 1 - x)
        for height in range(1, size + 1 - y)
    ]
    for _ in range(100):
        monitors = [
            Region(
                rng.randrange(5), rng.randrange(5), rng.randint(1, 3), rng.randint(1, 3)
            )
            for _ in range(rng.randint(1, 4))
        ]
        on_monitors = set().union(*map(_pixels, monitors))
        areas = [_pixels(area) for area in joined_areas(monitors)]
        for rectangle in rectangles:
            in_an_area = any(rectangle <= area for area in areas)
            assert in_an_area == (rectangle <= on_monitors), monitors


def test_regions_that_only_touch_share_nothing():
    assert shared_area(FIRST, Region(100, 0, 50, 80)) is None
    assert shared_area(FIRST, Region(200, 0, 50, 80)) is None
    assert shared_area(FIRST, Region(90, 70, 50, 80)) == Region(90, 70, 10, 10)


def _show_monitors(
    monkeypatch: pytest.MonkeyPatch, bounds: list[tuple[int, int, int, int]]
) -> SimpleNamespace:
    """Set up a desktop, whose own bounds are the first. Returns the configuration."""
    keys = ("left", "top", "width", "height")
    service = CoordinateService.__new__(CoordinateService)
    service._virtual_desktop = VirtualDesktopInfo.from_mss_monitors(
        [dict(zip(keys, bound, strict=True)) for bound in bounds]
    )
    monkeypatch.setattr(CoordinateService, "_instance", service)
    config = SimpleNamespace(enable_multi_monitor=True)
    monkeypatch.setattr(linked_regions, "get_config", lambda: config)
    monkeypatch.setattr(linked_regions, "_is_mock", lambda: False)
    return config


@pytest.mark.parametrize("named", [(), (0, 1, 2)])
@pytest.mark.parametrize(
    "region, part",
    [
        # Across the edge between the first two, on rows that both have
        (Region(-50, 200, 150, 50), Region(-50, 200, 150, 50)),
        # The same, but it begins above the second one
        (Region(-50, 50, 150, 100), Region(0, 50, 100, 100)),
        (Region(-90, 50, 100, 100), Region(-90, 100, 100, 50)),
        # From one monitor over the gap to another
        (Region(900, 200, 300, 50), Region(900, 200, 100, 50)),
        (Region(950, 200, 300, 50), Region(1100, 200, 150, 50)),
        # In the gap, and above the second one
        (Region(1020, 200, 50, 50), None),
        (Region(-700, 10, 50, 50), None),
    ],
)
def test_a_region_gives_one_part_on_the_monitors(
    monkeypatch: pytest.MonkeyPatch,
    region: Region,
    part: Region | None,
    named: tuple[int, ...],
):
    bounds = [(-800, 0, 2700, 900), (0, 0, 1000, 900), (-800, 100, 800, 700)]
    _show_monitors(monkeypatch, [*bounds, (1100, 0, 800, 900)])

    parts, causes = cut_to_monitors([region], None, named)

    assert parts == ([part] if part else [])
    assert len(causes) == (0 if part else 1)


def test_the_areas_of_a_capture(monkeypatch: pytest.MonkeyPatch):
    bounds = [(-800, 0, 2600, 900), (0, 0, 1000, 900), (-800, 100, 800, 700)]
    bounds.append((1000, 0, 800, 900))
    config = _show_monitors(monkeypatch, bounds)

    desktop, primary, _, right = (Region(*bound) for bound in bounds)
    assert captured_areas(None) == [desktop]
    assert captured_areas(None, (0, 2)) == [Region(0, 0, 1800, 900)]
    # No effect on a capture of one monitor
    assert captured_areas(2, (0,)) == [right]
    with pytest.raises(ValueError, match="Monitor 5 does not exist"):
        captured_areas(None, (0, 5))

    config.enable_multi_monitor = False
    # Only the first is captured, and the third touches it
    assert captured_areas(None, (0, 2)) == [primary]
    with pytest.raises(ValueError, match="does not show monitors 2"):
        captured_areas(None, (2,))

    monkeypatch.setattr(linked_regions, "_is_mock", lambda: True)
    assert captured_areas(None, (0, 2)) is None


def test_a_region_is_searched_once_where_areas_overlap():
    monitors = [Region(0, 0, 100, 100), Region(100, 20, 100, 100)]
    provider: Any = SimpleNamespace(
        frame_origin=lambda monitor: (0, 0), monitor_area=monitors.__getitem__
    )
    frame = np.zeros((120, 200, 3), dtype=np.uint8)

    def searched(*regions: Region) -> list[Region | None]:
        crops = crop_to_search_regions(
            frame,
            list(regions),
            provider,
            None,
            regions_are_absolute=True,
            only_monitors=(0, 1),
        )
        return [area for _, area in crops]

    assert len(searched()) == 3  # Each monitor, and the rows that both show
    # In those rows, so all three areas hold it
    assert searched(Region(90, 40, 20, 20)) == [Region(90, 40, 20, 20)]
