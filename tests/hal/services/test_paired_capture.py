"""A paired capture carries on without OCR, and says that the text is unknown."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from qontinui.exceptions import OCRError
from qontinui.hal.services import PairedCaptureService


@pytest.fixture
def ocr():
    engine = MagicMock()
    engine.get_text_regions.return_value = []
    return engine


@pytest.fixture
def service(ocr):
    screen = MagicMock()
    screen.capture_screen.return_value = Image.new("RGB", (64, 48))
    return PairedCaptureService(
        SimpleNamespace(
            screen_capture=screen, accessibility_capture=None, ocr_engine=ocr
        )
    )


async def test_a_failed_read_is_kept_apart_from_a_screen_without_text(service, ocr):
    blank = await service.capture()
    ocr.get_text_regions.side_effect = OCRError("model is broken")
    failed = await service.capture()

    assert "ocr_error" not in blank.metadata
    assert blank.content_hash
    assert failed.screenshot.size == (64, 48)
    assert "model is broken" in failed.metadata["ocr_error"]
    assert failed.content_hash == ""


async def test_two_failed_reads_are_not_the_same_content(service, ocr):
    ocr.get_text_regions.side_effect = OCRError("model is broken")
    hashes = [(await service.capture()).content_hash for _ in range(2)]

    assert hashes == ["", ""]


async def test_a_failed_screenshot_is_not_read(service, ocr, tmp_path):
    service._screen.capture_screen.side_effect = RuntimeError("no display")
    result = await service.capture(save_screenshot=True, screenshot_dir=tmp_path)

    assert result.metadata["screenshot_error"] == "no display"
    assert "no display" in result.metadata["ocr_error"]
    assert result.content_hash == ""
    assert result.screenshot_path is None
    ocr.get_text_regions.assert_not_called()


async def test_accessibility_text_does_not_hide_a_failed_screenshot(service):
    service._screen.capture_screen.side_effect = RuntimeError("no display")
    service._try_accessibility = AsyncMock(return_value=("Save", 9, {"title": "App"}))
    result = await service.capture()

    assert result.metadata["screenshot_error"] == "no display"
    assert "ocr_error" not in result.metadata
    assert result.text_content == "Save"
    assert result.content_hash


async def test_without_an_ocr_engine_the_text_is_unknown(service):
    service._ocr = None
    result = await service.capture()

    assert "No OCR engine" in result.metadata["ocr_error"]
    assert result.content_hash == ""
    assert "screenshot_error" not in result.metadata
