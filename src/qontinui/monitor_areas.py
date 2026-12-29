"""The areas that several monitors make up together.

A screen capture of all monitors also shows those that must not be searched, and
the gaps between them. What is searched are rectangles, so the monitors to search
are turned into the largest rectangles that show nothing else.
"""

from __future__ import annotations

from collections.abc import Sequence

from .model.element import Region


def joined_areas(monitors: Sequence[Region]) -> list[Region]:
    """Every largest rectangle that lies wholly on the monitors.

    A rectangle on the monitors, such as a match across the edge where two of them
    touch, lies in at least one of these. They can overlap each other, so searching
    them all covers more pixels than the monitors have. Monitors that do not touch,
    or only at a corner, each keep their own area, and one that lies inside another
    adds none.

    Args:
        monitors: The rectangles of the monitors, all in the same coordinates

    Returns:
        The areas, those that hold an earlier monitor first
    """
    xs = sorted({x for m in monitors for x in (m.x, m.x + m.width)})
    ys = sorted({y for m in monitors for y in (m.y, m.y + m.height)})
    areas: list[Region] = []
    for i, left in enumerate(xs):
        for j, right in enumerate(xs[i + 1 :], start=i + 1):
            columns = xs[i:j]
            top: int | None = None
            for y in ys:
                # Nothing is below the last edge, so an open area always ends
                if all(_is_on(x, y, monitors) for x in columns):
                    top = y if top is None else top
                elif top is not None:
                    areas.append(Region(left, top, right - left, y - top))
                    top = None

    def first_monitor_inside(area: Region) -> int:
        inside = (i for i, m in enumerate(monitors) if is_inside(m, area))
        return next(inside, len(monitors))

    return sorted(outermost(areas), key=first_monitor_inside)


def _is_on(x: int, y: int, monitors: Sequence[Region]) -> bool:
    return any(m.x <= x < m.x + m.width and m.y <= y < m.y + m.height for m in monitors)


def outermost(regions: Sequence[Region]) -> list[Region]:
    """The regions that do not lie inside another one, each of them once."""
    kept: list[Region] = []
    for region in regions:
        if not any(is_inside(region, other) for other in kept):
            kept = [other for other in kept if not is_inside(other, region)]
            kept.append(region)
    return kept


def shared_area(first: Region, second: Region) -> Region | None:
    """The part that two regions share, None if they only touch or are apart."""
    shared = first.intersection(second)
    return shared if shared and shared.width > 0 and shared.height > 0 else None


def is_inside(inner: Region, outer: Region) -> bool:
    """Whether a region lies completely inside another one."""
    return (
        inner.x >= outer.x
        and inner.y >= outer.y
        and inner.x + inner.width <= outer.x + outer.width
        and inner.y + inner.height <= outer.y + outer.height
    )
