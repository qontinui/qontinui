"""A quantized load that cannot import says why before it falls back to float16."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from qontinui.extraction.runtime.uitars import provider
from qontinui.extraction.runtime.uitars.config import UITARSSettings


@pytest.mark.parametrize("quantization", ["int4", "int8"])
def test_the_warning_reports_the_import_error(monkeypatch, quantization):
    models = MagicMock()
    models.from_pretrained.side_effect = [ImportError("sentinel"), MagicMock()]
    transformers = SimpleNamespace(
        AutoModelForImageTextToText=models,
        AutoProcessor=MagicMock(),
        BitsAndBytesConfig=MagicMock(),
    )
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    warning = MagicMock()
    monkeypatch.setattr(provider.logger, "warning", warning)
    local = provider.LocalTransformersProvider(
        UITARSSettings(device="cpu", quantization=quantization)
    )

    local.initialize()

    warning.assert_called_once()
    assert "sentinel" in warning.call_args.args[0]
    assert models.from_pretrained.call_count == 2
    assert "quantization_config" not in models.from_pretrained.call_args.kwargs
    assert local.is_available()
