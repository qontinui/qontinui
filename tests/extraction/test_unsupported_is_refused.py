"""What an extractor cannot do, it refuses."""

import json
import re

import cv2
import numpy as np
import pytest

from qontinui.extraction.abstract_extractor import ExtractionContext
from qontinui.extraction.extractor_config import ExtractorConfig, VisionConfig
from qontinui.extraction.native import AccessibilityExtractor
from qontinui.extraction.runtime.tauri import generate_mock_script
from qontinui.extraction.vision.vision_extractor import VisionExtractor


@pytest.fixture
def screen(tmp_path):
    path = tmp_path / "screen.png"
    cv2.imwrite(str(path), np.zeros((40, 60, 3), np.uint8))
    return ExtractionContext(screenshot_path=path)


@pytest.mark.parametrize("option", ["use_ml_detection", "use_segmentation"])
async def test_ml_detection_asked_for_is_refused(screen, option, monkeypatch):
    monkeypatch.setattr(
        VisionExtractor, "_load_screenshot", lambda *_: pytest.fail("work started")
    )
    config = ExtractorConfig(vision=VisionConfig(use_ocr=False, **{option: True}))

    with pytest.raises(NotImplementedError, match=option):
        await VisionExtractor().extract_elements(screen, config)

    result = await VisionExtractor().extract(screen, config)
    assert [option in error for error in result.errors] == [True]


async def test_the_methods_that_exist_are_not_refused(screen):
    config = ExtractorConfig(vision=VisionConfig(use_ocr=False))

    result = await VisionExtractor().extract(screen, config)

    assert result.errors == []
    assert [state.name for state in result.states] == ["Page"]


async def test_a_native_application_is_refused_and_not_reported_missing():
    context = ExtractionContext(app_name="Notepad", platform="win32")

    assert not AccessibilityExtractor.supports_target(context)
    with pytest.raises(NotImplementedError, match="hal.implementations.accessibility"):
        await AccessibilityExtractor().extract(context, ExtractorConfig())


def test_a_python_function_is_refused_as_a_tauri_mock():
    with pytest.raises(TypeError, match="get_user"):
        generate_mock_script({"get_user": lambda args: {"name": "John"}})


def test_a_value_is_injected_as_a_tauri_mock():
    script = generate_mock_script({"get_user": {"name": "John"}})

    value = re.search(r"__TAURI_MOCKS__\['get_user'\] = (.*);", script)
    assert value and json.loads(value[1]) == {"name": "John"}
