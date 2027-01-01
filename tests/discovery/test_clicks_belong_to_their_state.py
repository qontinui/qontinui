"""A click is an identifying place only of the state that was shown at the time."""

import numpy as np

from qontinui.discovery.state_analysis.image_extractor import (
    ImageExtractionConfig,
    StateImageExtractor,
)
from qontinui.discovery.state_analysis.models import DetectedState, Frame, InputEvent

PIXELS = np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8)


def _state(name, *frame_indices):
    return DetectedState(
        id=name,
        name=name,
        description="",
        state_images=[],
        start_frame_index=frame_indices[0],
        end_frame_index=frame_indices[-1],
        frame_indices=list(frame_indices),
    )


def test_a_click_belongs_to_the_state_of_the_last_frame_before_it():
    frames = [Frame(PIXELS, timestamp=1.0 + i, frame_index=i) for i in range(4)]
    clicks = [(0.5, 40), (1.0, 60), (2.9, 80), (3.0, 100), (9.0, 120)]
    events = [InputEvent(time, "click", x, 100) for time, x in clicks]
    extractor = StateImageExtractor(ImageExtractionConfig())

    names = {
        state.name: [
            image.name
            for image in extractor.extract_from_state(state, frames, events)
            if "_click_" in image.name
        ]
        for state in (_state("menu", 0, 1), _state("game", 2, 3))
    }

    assert names == {
        "menu": ["menu_click_60_100", "menu_click_80_100"],
        "game": ["game_click_100_100", "game_click_120_100"],
    }
