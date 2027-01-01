"""The OmniParser image refuses a caption model that transformers cannot load."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SERVER = Path(__file__).resolve().parents[1] / "docker" / "omniparser" / "server.py"


def test_a_microsoft_florence_setting_stops_startup_with_its_replacement(monkeypatch):
    # The image's own packages, which the library's environment need not have
    stubs = {
        name: MagicMock()
        for name in (
            "easyocr",
            "fastapi",
            "fastapi.responses",
            "torch",
            "transformers",
            "ultralytics",
        )
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setenv("OMNIPARSER_CAPTION_MODEL", "microsoft/Florence-2-large-ft")
    spec = importlib.util.spec_from_file_location("omniparser_server", SERVER)
    assert spec is not None and spec.loader is not None
    server = importlib.util.module_from_spec(spec)
    # fastapi is a stub, so keep the startup function that its decorator would replace
    stubs["fastapi"].FastAPI.return_value.on_event.return_value = lambda function: function
    spec.loader.exec_module(server)

    with pytest.raises(ValueError, match="'florence-community/Florence-2-large-ft'"):
        server.load_models()

    stubs["ultralytics"].YOLO.assert_not_called()
