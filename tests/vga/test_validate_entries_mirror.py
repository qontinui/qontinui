"""The llama-swap A/B (docker/llama-swap/validation/validate_entries.py) reads a grounding reply
exactly as VgaClient._parse_response does, so its ground_click_vga verdicts judge what the
consumer (and find/backends/grounding_vlm_backend.py, which wraps it) receives."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from qontinui.vga.client import VgaClient, VgaClientError

ROOT = Path(__file__).resolve().parents[2]

CORPUS = [
    # Recorded 2026-12-15 on notepad_file_menu.png (qontinui-grounding-v1 and -v5).
    "<point>778 968</point>",
    "<point>778 976) </point>",
    "<point>7695 133760)",
    "<point>0.4174 0.0584</point>",
    "<point>0.7680 0.7741</point>",
    "<point>0.7680 0.9796</point>",
    "<point>0.3984 0.0648</point>",
    # Edges of the consumer's reading.
    "<POINT>500 500</POINT>",
    "<point> 1 0.5 </point>",
    "<point>1.0 0.2</point>",
    "<point>-5 7</point>",
    "<point>0.7.6 3</point>",
    "<none/>",
    "<NONE>",
    "<none/> <point>500 500</point>",
    "no tag at all",
    "",
]


def _load_validate_entries():
    path = ROOT / "docker" / "llama-swap" / "validation" / "validate_entries.py"
    spec = importlib.util.spec_from_file_location("validate_entries_vga_mirror", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


VALIDATE = _load_validate_entries()


def _consumer(raw: str) -> tuple[float, float] | str | None:
    """The consumer's 0-1000 point, "none" for its explicit none, None when it reads nothing."""
    try:
        result = VgaClient._parse_response(raw, 2560, 1440)
    except (VgaClientError, ValueError):
        return None
    if result.confidence == 0.0:
        return "none"
    return result.norm_x, result.norm_y


@pytest.mark.parametrize("raw", CORPUS)
def test_point_mirrors_parse_response(raw: str) -> None:
    consumer = _consumer(raw)
    if consumer == "none":
        assert VALIDATE._is_none(raw)
        assert VALIDATE._point(raw) is None
    else:
        assert VALIDATE._point(raw) == consumer
