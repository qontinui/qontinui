"""PixelLocation from a mask."""

import numpy as np
import pytest

from qontinui.semantic.core.pixel_location import PixelLocation


def test_from_mask_takes_the_set_pixels_with_the_offset():
    mask = np.zeros((4, 6), dtype=bool)
    mask[1, 2] = mask[3, 5] = True

    location = PixelLocation.from_mask(mask, offset_x=10, offset_y=20)

    assert {(p.x, p.y) for p in location.pixels} == {(12, 21), (15, 23)}
    assert all(type(p.x) is int and type(p.y) is int for p in location.pixels)


def test_from_mask_of_an_empty_mask_has_no_pixels():
    assert PixelLocation.from_mask(np.zeros((4, 6), dtype=bool)).pixels == set()


def test_from_mask_refuses_a_mask_that_is_not_flat():
    with pytest.raises(ValueError):
        PixelLocation.from_mask(np.ones((1, 4, 6), dtype=bool))


def test_from_mask_does_not_visit_every_pixel():
    class Unvisited(np.ndarray):
        def __iter__(self):
            raise AssertionError("the mask was read pixel by pixel")

    mask = np.eye(3, dtype=bool).view(Unvisited)

    assert len(PixelLocation.from_mask(mask).pixels) == 3
