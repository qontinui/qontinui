"""A paired capture carries on without OCR, and says that the text is unknown."""

from types import SimpleNamespace
from unittest.mock import MagicMock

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


async def test_a_failed_read_is_not_unchanged_content(service, ocr):
    blank = await service.capture()
    assert await service.capture_with_dedup(blank.content_hash) is None

    ocr.get_text_regions.side_effect = OCRError("model is broken")
    failed = await service.capture_with_dedup(blank.content_hash)

    assert failed is not None
    assert await service.capture_with_dedup(failed.content_hash) is not None
