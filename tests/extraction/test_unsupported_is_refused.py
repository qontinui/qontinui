"""What an extractor cannot do, it refuses."""

import json
import subprocess

import cv2
import numpy as np
import pytest

from qontinui.extraction.abstract_extractor import ExtractionContext
from qontinui.extraction.extractor_config import ExtractorConfig, VisionConfig
from qontinui.extraction.native import AccessibilityExtractor
from qontinui.extraction.runtime.tauri import TauriExtractor, generate_mock_script
from qontinui.extraction.runtime.types import ExtractionTarget, RuntimeType
from qontinui.extraction.vision.sam3.sam3_segmenter import SAM3Segmenter
from qontinui.extraction.vision.vision_extractor import VisionExtractor


@pytest.fixture
def screen(tmp_path):
    path = tmp_path / "screen.png"
    cv2.imwrite(str(path), np.zeros((40, 60, 3), np.uint8))
    return ExtractionContext(screenshot_path=path)


async def _assert_refused(screen, option):
    config = ExtractorConfig(vision=VisionConfig(use_ocr=False, **{option: True}))

    with pytest.raises(NotImplementedError, match=option):
        await VisionExtractor().extract_elements(screen, config)
    with pytest.raises(NotImplementedError, match=option):
        await VisionExtractor().extract_states(screen, config, elements=[])

    result = await VisionExtractor().extract(screen, config)
    assert [option in error for error in result.errors] == [True]


@pytest.fixture
def no_work(monkeypatch):
    monkeypatch.setattr(
        VisionExtractor, "_load_screenshot", lambda *_: pytest.fail("work started")
    )


async def test_ml_detection_asked_for_is_refused(screen, no_work):
    await _assert_refused(screen, "use_ml_detection")


async def test_segmentation_asked_for_is_refused(screen, no_work):
    await _assert_refused(screen, "use_segmentation")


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


async def test_the_refused_mock_is_named_before_the_server_starts(monkeypatch):
    monkeypatch.setattr(
        TauriExtractor, "_start_dev_server", lambda *_: pytest.fail("server started")
    )
    target = ExtractionTarget(
        runtime_type=RuntimeType.TAURI,
        app_dev_command="npm run dev",
        tauri_mocks={"get_user": lambda args: {"name": "John"}},
    )

    with pytest.raises(TypeError, match="get_user"):
        await TauriExtractor().connect(target)


@pytest.mark.parametrize("value", [{"name": "John"}, False, 0, "", None])
def test_the_app_receives_the_mocked_value(value):
    script = f"""
        console.log = () => {{}};
        globalThis.window = globalThis;
        {generate_mock_script({"write_file": value})}
        window.__TAURI__.invoke("write_file").then(
            (answer) => process.stdout.write(JSON.stringify(answer)));
    """

    answer = subprocess.run(
        ["node", "-"], input=script, capture_output=True, text=True, check=True
    )

    assert json.loads(answer.stdout) == value


def test_a_section_that_is_not_read_is_refused():
    with pytest.raises(ValueError, match="vision"):
        ExtractorConfig.from_dict({"vision": {"use_ml_detection": True}})

    given = ExtractorConfig(extraction_name="mine").to_dict()
    assert ExtractorConfig.from_dict(given).to_dict() == given


def test_segmentation_without_a_model_is_not_an_empty_result(monkeypatch):
    monkeypatch.setattr(SAM3Segmenter, "_try_load_sam", lambda self: None)

    with pytest.raises(RuntimeError, match="no SAM model"):
        SAM3Segmenter().segment(np.zeros((4, 4, 3), np.uint8), "screen")
