"""Building a State from an annotated class gives its images their owner."""

import numpy as np

from qontinui.annotations.annotated_state_builder import AnnotatedStateBuilder
from qontinui.annotations.state_component_extractor import StateComponentExtractor
from qontinui.model.element import Image
from qontinui.model.state.state_image import StateImage


def test_a_state_with_images_is_built_and_owns_them():
    image = StateImage(
        image=Image.from_numpy(np.zeros((4, 4, 3), dtype=np.uint8), name="logo")
    )

    class Home:
        def __init__(self) -> None:
            self.logo = image

    builder = AnnotatedStateBuilder(StateComponentExtractor())

    state = builder.build_state(Home(), {"name": "Home"})

    assert state.state_images == [image]
    assert image.owner_state_name == "Home"
