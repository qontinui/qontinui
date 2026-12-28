"""The detectors that look for stable regions (MSER), on a screenshot with one dark oval."""

from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pytest

from qontinui.discovery.element_detection.analysis_base import AnalysisInput
from qontinui.discovery.element_detection.button_ensemble_detector import ButtonEnsembleDetector
from qontinui.discovery.element_detection.button_fusion_detector import ButtonFusionDetector
from qontinui.discovery.element_detection.typography_detector import TypographyDetector
from qontinui.discovery.experimental import HybridDetector, MSERDetector
from qontinui.discovery.region_analysis.base import RegionAnalysisInput
from qontinui.discovery.region_analysis.mser_text_detector import MSERTextDetector

# The oval reaches from (60, 40) to (120, 60)
CENTER, HALF_SIZE = (90, 50), (30, 10)


@pytest.fixture
def screenshot() -> np.ndarray:
    image = np.full((120, 240, 3), 255, np.uint8)
    cv2.ellipse(image, CENTER, HALF_SIZE, 0, 0, 360, (0, 0, 0), -1)
    return image


def _png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()


def _is_around_the_oval(box: Any, padding: int = 0) -> bool:
    edges = (box.x, box.y, box.x + box.width, box.y + box.height)
    wanted = (60 - padding, 40 - padding, 121 + padding, 61 + padding)
    return all(abs(edge - want) <= 3 for edge, want in zip(edges, wanted, strict=True))


@pytest.mark.parametrize(
    "detector, search, padding",
    [
        (ButtonEnsembleDetector(), "_detect_text_link_buttons", 6),
        (ButtonFusionDetector(), "_detect_text_regions", 8),
        (TypographyDetector(), "_detect_text_regions", 0),
    ],
    ids=lambda value: type(value).__name__ if hasattr(value, "analyze") else None,
)
async def test_the_button_detectors_find_a_stable_region(
    screenshot: np.ndarray, detector: Any, search: str, padding: int
):
    found = getattr(detector, search)(screenshot, detector.get_default_parameters())
    assert any(
        _is_around_the_oval(item[0] if isinstance(item, tuple) else item, padding)
        for item in found
    )
    given = AnalysisInput(uuid4(), [{}], [_png(screenshot)])
    assert (await detector.analyze(given)).metadata["num_screenshots"] == 1


async def test_the_text_detector_finds_a_stable_region(screenshot: np.ndarray):
    given = RegionAnalysisInput(uuid4(), [{}], [_png(screenshot)])
    result = await MSERTextDetector().analyze(given)
    assert any(_is_around_the_oval(region.bounding_box) for region in result.regions)


@pytest.mark.parametrize("detector", [MSERDetector(), HybridDetector()], ids=lambda d: d.name)
def test_the_experimental_detectors_find_a_stable_region(
    screenshot: np.ndarray, tmp_path: Path, detector: Any
):
    file = tmp_path / "screenshot.png"
    file.write_bytes(_png(screenshot))
    [box] = detector.detect(str(file))
    edges = (box.x1, box.y1, box.x2, box.y2)
    assert all(abs(a - b) <= 3 for a, b in zip(edges, (60, 40, 121, 61), strict=True))
