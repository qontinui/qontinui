"""A mock match lies in the region that was searched."""

import pytest

from qontinui.actions.find.find_options import FindOptions
from qontinui.actions.find.mock_find_implementation import MockFindImplementation
from qontinui.model.element import Region


@pytest.mark.parametrize("size", [(20, 10), (60, 400), (400, 40), (800, 600)], ids=str)
def test_a_mock_match_lies_in_the_search_region(size: tuple[int, int]):
    region = Region(100, 200, *size)
    options = FindOptions(search_regions=[region])
    for _ in range(100):
        for match in MockFindImplementation()._generate_mock_matches(options):
            found = match.region
            assert found.width > 0 and found.height > 0
            assert region.x <= found.x and region.y <= found.y
            assert found.x + found.width <= region.x + region.width
            assert found.y + found.height <= region.y + region.height
