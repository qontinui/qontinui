"""A match without an image of its own shows its part of the scene."""

import numpy as np
import pytest

from qontinui.model.element import Pattern, Region, Scene
from qontinui.model.match.match import MatchBuilder

SCREEN = np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8)


def _match(region, scene=None):
    scene = scene or Scene(Pattern.from_image(SCREEN, name="screen"))
    return MatchBuilder().set_region(region).set_scene(scene).build()


@pytest.mark.parametrize(
    "region, shown",
    [
        (Region(10, 20, 30, 15), SCREEN[20:35, 10:40]),
        (Region(70, 50, 30, 30), SCREEN[50:60, 70:80]),
    ],
    ids=["inside", "over_the_edge"],
)
def test_the_image_is_cut_from_the_scene(region, shown):
    image = _match(region).image
    assert image is not None
    np.testing.assert_array_equal(image.get_mat_bgr(), shown)


def test_a_match_off_the_scene_has_no_image():
    assert _match(Region(200, 200, 10, 10)).image is None


def test_a_scene_without_an_image_gives_none():
    empty = Scene(Pattern.from_image(SCREEN))
    empty.pattern.pixel_data = None
    assert _match(Region(0, 0, 10, 10), empty).image is None
