"""A match of a state's object converts to a StateImage that names the state."""

from qontinui.model.element import Location, Region
from qontinui.model.match import Match
from qontinui.model.match.match_serializer import MatchSerializer
from qontinui.model.state.state_object_metadata import StateObjectMetadata


def test_a_match_with_an_owner_state_converts_to_a_state_image():
    match = Match(target=Location(region=Region(1, 2, 3, 4)), score=0.9)
    data = StateObjectMetadata()
    data.owner_state_name = "Home"
    data.state_object_name = "logo"
    match.metadata.state_object_data = data

    state_image = MatchSerializer.to_state_image(match)

    assert state_image.name == "logo"
    assert state_image.get_pattern().owner_state_name == "Home"
