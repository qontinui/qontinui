"""A backend that does not exist is refused with the ones that do."""

import asyncio

import aiohttp
import pytest

from qontinui.capture.unified_capture_service import (
    CaptureConfig,
    CaptureProvider,
    UnifiedCaptureService,
)
from qontinui.hal import initialization
from qontinui.hal.config import HALConfig
from qontinui.hal.container import HALContainer
from qontinui.hal.factory import HALFactory
from qontinui.hal.initialization import HALInitializationError, initialize_hal

CAPTURE = (
    "capture_backend",
    HALFactory.get_screen_capture,
    initialization._create_screen_capture,
    "supported: mss)",
)
MATCHER = (
    "matcher_backend",
    HALFactory.get_pattern_matcher,
    initialization._create_pattern_matcher,
    "supported: opencv, native)",
)
OCR = (
    "ocr_backend",
    HALFactory.get_ocr_engine,
    initialization._create_ocr_engine,
    "supported: easyocr)",
)


@pytest.fixture(autouse=True)
def no_cached_instances(monkeypatch):
    monkeypatch.setattr(HALFactory, "_instances", {})


@pytest.mark.parametrize(
    ("kind", "backend"),
    [
        (CAPTURE, "pillow"),
        (CAPTURE, "native"),
        (MATCHER, "tensorflow"),
        (OCR, "tesseract"),
        (OCR, "cloud"),
        (OCR, "none"),
    ],
)
def test_missing_backend_error_lists_the_supported_ones(kind, backend):
    setting, from_factory, create, supported = kind
    config = HALConfig(**{setting: backend})

    for choose in (from_factory, create, lambda c: c.validate()):
        with pytest.raises(ValueError) as error:
            choose(config)
        assert backend in str(error.value)
        assert supported in str(error.value)
    with pytest.raises(HALInitializationError, match="supported: "):
        initialize_hal(config)


def test_every_accessibility_backend_that_can_be_created_is_valid():
    assert HALConfig(accessibility_backend="rust").validate()


@pytest.mark.parametrize("platform", ["windows", "macos"])
def test_container_is_created_where_there_are_no_platform_functions(
    monkeypatch, platform
):
    for part in ("keyboard_controller", "mouse_controller", "screen_capture"):
        monkeypatch.setattr(initialization, f"_create_{part}", lambda config: object())
    monkeypatch.setattr(initialization, "_create_ocr_engine", lambda config: object())
    config = HALConfig(platform_override=platform, accessibility_backend="none")

    assert HALContainer.create_from_config(config).platform_specific is None
    with pytest.raises(ValueError, match=rf"{platform} \(supported: linux\)"):
        HALFactory.get_platform_specific(config)


@pytest.mark.parametrize("provider", ["PILLOW", "NATIVE"])
def test_missing_capture_provider_error_lists_the_supported_ones(provider):
    config = CaptureConfig(provider=provider, fallback_enabled=False)
    with pytest.raises(NotImplementedError, match="supported: AUTO, MSS, OPENCV"):
        UnifiedCaptureService(config)


def test_every_listed_capture_provider_is_created(monkeypatch):
    monkeypatch.setattr(HALFactory, "get_screen_capture", lambda config: config)
    for provider in {p.value for p in CaptureProvider} - {"AUTO", "CUSTOM"}:
        config = CaptureConfig(provider=provider, fallback_enabled=False)
        assert UnifiedCaptureService(config)._provider.validate()
    assert CaptureConfig().fallback_providers == ["MSS"]


@pytest.mark.parametrize("in_a_loop", [False, True])
def test_auto_looks_for_the_runner_at_its_ipv4_address(monkeypatch, in_a_loop):
    asked = []

    def get(_session, url, **_options):
        asked.append(url)
        raise aiohttp.ClientError("no runner")

    monkeypatch.setattr(aiohttp.ClientSession, "get", get)

    async def create_in_a_loop():
        initialization._create_accessibility_capture(config)

    config = HALConfig(accessibility_backend="auto")
    if in_a_loop:
        asyncio.run(create_in_a_loop())
    else:
        initialization._create_accessibility_capture(config)
    assert asked == ["http://127.0.0.1:9876/health"]
