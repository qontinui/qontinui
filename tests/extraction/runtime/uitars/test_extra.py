"""The ``uitars`` extra installs what local UI-TARS inference needs."""

from __future__ import annotations

import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[4] / "pyproject.toml"


def test_the_uitars_extra_has_accelerate():
    """The local provider loads with ``device_map``, which transformers refuses without it."""
    extras = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["poetry"]["extras"]
    assert "accelerate" in extras["uitars"]
