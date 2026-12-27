"""A discovered transition holds what was observed, and no number that was not measured."""

import numpy as np

from qontinui.discovery.state_analysis.metadata_generator import MetadataGenerator
from qontinui.discovery.state_analysis.models import DetectedState, Frame, InputEvent
from qontinui.discovery.state_analysis.transition_analyzer import TransitionAnalyzer


def _state(name: str, frames: list[int]) -> DetectedState:
    return DetectedState(
        id=name,
        name=name,
        description="",
        state_images=[],
        start_frame_index=frames[0],
        end_frame_index=frames[-1],
        frame_indices=frames,
    )


STATES = [_state("menu", [0, 1]), _state("settings", [2, 3])]


def _transitions():
    frames = [
        Frame(image=np.zeros((2, 2, 3), np.uint8), timestamp=i * 0.5, frame_index=i)
        for i in range(4)
    ]
    click = InputEvent(timestamp=0.8, event_type="mouse_click", x=5, y=6, button="left")
    return TransitionAnalyzer().analyze_transitions(STATES, [click], frames)


def test_the_observed_change_is_reported():
    [transition] = _transitions()

    assert transition.source_states == ["menu"]
    assert transition.target_states == ["settings"]
    assert transition.action_location == (5, 6)
    assert transition.timestamp == 1.0


def test_nothing_unmeasured_is_reported():
    [transition] = _transitions()

    assert set(transition.metadata) == {"auto_generated", "verified"}
    assert not {"duration_ms", "recognition_confidence"} & set(transition.to_dict())


def test_the_analysis_scores_have_no_transition_confidence():
    scores = MetadataGenerator().calculate_confidence_scores(STATES, _transitions())

    assert scores["transition_coverage"] == 1.0
    assert "avg_transition_confidence" not in scores
