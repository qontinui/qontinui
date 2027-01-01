"""The patterns of a hybrid extraction are files with the pixels of the element."""

import asyncio
import hashlib
from unittest.mock import AsyncMock

import pytest

from qontinui.extraction.hybrid.base import HybridExtractionConfig, State, StateType
from qontinui.extraction.hybrid.nextjs import NextJSExtractor
from qontinui.extraction.hybrid.tauri_typescript import TauriTypeScriptExtractor


@pytest.mark.parametrize("extractor_class", [NextJSExtractor, TauriTypeScriptExtractor])
def test_each_pattern_has_its_pixel_file(extractor_class, tmp_path, monkeypatch):
    shots = [b"normal pixels", b"hover pixels", b"focus pixels"]
    element = AsyncMock()
    element.bounding_box.return_value = {"x": 1, "y": 2, "width": 30, "height": 20}
    element.screenshot.side_effect = shots
    extractor = extractor_class()
    extractor.page = AsyncMock()
    extractor.page.query_selector.return_value = element
    extractor.page.evaluate.return_value = {"tagName": "button", "text": "Save"}
    for name, result in {
        "_run_static_analysis": {},
        "_start_dev_server": None,
        "_connect_playwright": None,
        "_capture_current_state": State("s", "main", StateType.PAGE),
        "_find_interactive_selectors": [{"selector": "button"}],
        "_find_modal_triggers": [],
        "_extract_transitions": [],
        "_cleanup": None,
    }.items():
        monkeypatch.setattr(extractor, name, AsyncMock(return_value=result))
    monkeypatch.setattr(
        extractor, "_enrich_state_image_with_static", lambda image, _data: image
    )

    result = asyncio.run(
        extractor.extract(
            HybridExtractionConfig(project_path=tmp_path, output_dir=tmp_path / "out")
        )
    )

    assert result.errors == []
    [image] = result.state_images
    assert [p.name for p in image.patterns] == ["normal", "hover", "focus"]
    assert [p.pixel_data_path.read_bytes() for p in image.patterns] == shots
    assert [p.pixel_hash for p in image.patterns] == [
        hashlib.md5(shot, usedforsecurity=False).hexdigest() for shot in shots
    ]
