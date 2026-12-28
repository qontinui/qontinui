"""The analysis pipeline reports only the phases that it runs."""

import numpy as np
import pytest

from qontinui.discovery.state_analysis import (
    AnalysisPipeline,
    PipelineCaptureSession,
    PipelineConfig,
)
from qontinui.discovery.state_analysis.models import DetectedState, Frame


def _session() -> PipelineCaptureSession:
    frames = []
    for index in range(12):
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        left = 10 if index < 6 else 90
        image[30:80, left : left + 40] = 255
        frames.append(Frame(image=image, timestamp=index * 0.5, frame_index=index, file_path=None))
    return PipelineCaptureSession(
        session_id="session", video_path="", events_path="", frames=frames
    )


def test_the_log_lists_the_phases_that_ran() -> None:
    result = AnalysisPipeline().analyze_session(_session())

    assert [step.name for step in result.processing_log.steps] == [
        "session_validation",
        "state_detection",
        "image_extraction",
        "transition_analysis",
    ]


def test_the_configuration_offers_no_element_detection() -> None:
    settings = PipelineConfig().to_dict()

    assert not {
        "detect_buttons",
        "detect_text_fields",
        "element_confidence_threshold",
    } & set(settings)


def test_element_detection_is_not_a_phase() -> None:
    session = _session()
    state = DetectedState(
        id="s",
        name="s",
        description="",
        state_images=[],
        start_frame_index=0,
        end_frame_index=5,
    )

    with pytest.raises(ValueError, match="Unknown phase: element_detection"):
        AnalysisPipeline().run_phase("element_detection", session, states=[state])
