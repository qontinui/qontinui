"""What an extractor cannot do, it refuses."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from qontinui.extraction.abstract_extractor import ExtractionContext
from qontinui.extraction.extractor_config import (
    DOMConfig,
    ElementFilter,
    ExtractionBackend,
    ExtractorConfig,
    HybridConfig,
    HybridStrategy,
    SizeThreshold,
    VisionConfig,
)
from qontinui.extraction.models.base import RuntimeExtractionResult
from qontinui.extraction.native import AccessibilityExtractor
from qontinui.extraction.orchestrator import ExtractionOrchestrator
from qontinui.extraction.runtime.injection import get_tauri_mock_script
from qontinui.extraction.runtime.tauri import TauriExtractor, generate_mock_script
from qontinui.extraction.runtime.types import (
    BoundingBox,
    ExtractedState,
    ExtractionTarget,
    RuntimeType,
    StateType,
)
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


@pytest.mark.parametrize("mock", [lambda args: {"name": "John"}, Path("user")])
def test_what_json_cannot_hold_is_refused_as_a_tauri_mock(mock):
    with pytest.raises(TypeError, match="get_user"):
        generate_mock_script({"get_user": mock})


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


def _standalone(mocks):
    return f"window.__TAURI_MOCKS__ = {json.dumps(mocks)};{get_tauri_mock_script()}"


@pytest.mark.parametrize("create", [generate_mock_script, _standalone])
@pytest.mark.parametrize("value", [{"name": "John"}, False, 0, "", None])
def test_the_app_receives_the_mocked_value(create, value):
    script = f"""
        console.log = () => {{}};
        globalThis.window = globalThis;
        {create({"write_file": value})}
        window.__TAURI__.invoke("write_file").then(
            (answer) => process.stdout.write(JSON.stringify(answer)));
    """

    answer = subprocess.run(
        ["node", "-"], input=script, capture_output=True, text=True, check=True
    )

    assert json.loads(answer.stdout) == value


def test_every_setting_is_saved_and_read_again(tmp_path):
    path = tmp_path / "config.yaml"
    config = ExtractorConfig(
        backend=ExtractionBackend.HYBRID,
        fallback_backends=[ExtractionBackend.DOM],
        element_filter=ElementFilter.BY_SIZE,
        size_threshold=SizeThreshold(min_width=99),
        state_detection_method="clustering",
        vision=VisionConfig(use_segmentation=True, use_ocr=False),
        dom=DOMConfig(viewport=(800, 600)),
        hybrid=HybridConfig(
            strategy=HybridStrategy.VALIDATION, backend_order=[ExtractionBackend.VISION]
        ),
        output_dir=tmp_path,
    )

    config.to_yaml(path)

    assert ExtractorConfig.from_yaml(path) == config


@pytest.mark.parametrize(
    "data",
    [
        {"extraction_nmae": "mine"},
        {"size_threshold": {"min_widht": 99}},
        {"vision": {"detection_model": "yolo"}},
        {"custom_filter": "big"},
    ],
)
def test_a_setting_that_does_not_exist_is_refused(data):
    with pytest.raises(ValueError, match="has no setting"):
        ExtractorConfig.from_dict(data)


@pytest.mark.parametrize("text", ["", "vision:\n"])
def test_an_empty_section_is_refused(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)

    with pytest.raises(ValueError, match="needs its settings"):
        ExtractorConfig.from_yaml(path)


def test_a_filter_function_is_refused_and_the_old_file_stays(tmp_path):
    path = tmp_path / "config.yaml"
    config = ExtractorConfig(metadata={"source": Path("a")})
    config.to_yaml(path)

    with pytest.raises(ValueError, match="custom_filter"):
        ExtractorConfig(custom_filter=bool).to_yaml(path)

    assert ExtractorConfig.from_yaml(path).metadata == {"source": "a"}


async def test_the_mocks_are_there_before_the_application_loads(monkeypatch):
    calls = []

    class Page:
        async def add_init_script(self, script):
            calls.append("mocks" if "__TAURI__" in script else script)

        async def goto(self, url, **_):
            calls.append("page loads")

        async def close(self):
            pass

    async def done(*_, **__):
        pass

    async def page():
        return Page()

    async def context(**_):
        return SimpleNamespace(new_page=page, close=done)

    async def launch(**_):
        return SimpleNamespace(new_context=context, close=done)

    async def start(self):
        self.playwright = SimpleNamespace(
            chromium=SimpleNamespace(launch=launch), stop=done
        )

    monkeypatch.setattr(TauriExtractor, "_start_playwright", start)
    monkeypatch.setattr(TauriExtractor, "_wait_for_server", done)
    monkeypatch.setattr(TauriExtractor, "wait_for_stability", done)
    extractor = TauriExtractor()

    await extractor.connect(
        ExtractionTarget(runtime_type=RuntimeType.TAURI, url="http://localhost:1")
    )
    await extractor.disconnect()

    assert calls == ["mocks", "page loads"]


@pytest.mark.parametrize("config", ['{"package": null}', "[1]", "{"])
async def test_a_tauri_configuration_of_another_shape_is_left_out(tmp_path, config):
    path = tmp_path / "tauri.conf.json"
    path.write_text(config)
    extractor = TauriExtractor()

    await extractor._load_tauri_config(str(path))

    assert extractor.tauri_config == {}


def test_a_state_without_a_place_has_no_box():
    def box(size):
        state = ExtractedState(
            "s", "S", BoundingBox(0, 0, size, size), StateType.PAGE, [], "shot"
        )
        runtime = RuntimeExtractionResult(elements=[], states=[state])
        [found] = ExtractionOrchestrator()._states_from_runtime(runtime)
        return found.metadata.get("bbox")

    assert box(0) is None
    assert box(5) == {"x": 0, "y": 0, "width": 5, "height": 5}


def test_segmentation_without_a_model_is_not_an_empty_result(monkeypatch):
    monkeypatch.setattr(SAM3Segmenter, "_try_load_sam", lambda self: None)

    with pytest.raises(RuntimeError, match="no SAM model"):
        SAM3Segmenter().segment(np.zeros((4, 4, 3), np.uint8), "screen")
