"""Importing qontinui keeps transformers from running unpinned code from the Hub."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_PRINT_FLAG = "import os, qontinui; print('flag=' + os.environ['USE_HUB_KERNELS'])"
_PRINT_ENABLED = (
    "import qontinui; from transformers.integrations import hub_kernels; "
    "print('enabled=' + str(hub_kernels._kernels_enabled()))"
)


def _run(code: str, flag: str | None) -> str:
    env = {k: v for k, v in os.environ.items() if k != "USE_HUB_KERNELS"}
    env["PYNPUT_BACKEND"] = "dummy"
    if flag is not None:
        env["USE_HUB_KERNELS"] = flag
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


def test_import_switches_hub_kernels_off() -> None:
    assert "flag=0" in _run(_PRINT_FLAG, None)


def test_a_flag_that_the_user_set_is_kept() -> None:
    assert "flag=1" in _run(_PRINT_FLAG, "1")


def test_transformers_reads_the_flag() -> None:
    """The name of the variable is still the one that transformers looks at."""
    pytest.importorskip("transformers")
    assert "enabled=False" in _run(_PRINT_ENABLED, None)
    assert "enabled=True" in _run(_PRINT_ENABLED, "1")


def test_the_omniparser_image_switches_hub_kernels_off() -> None:
    """Its server does not import qontinui, so the image sets the flag itself."""
    dockerfile = (
        Path(__file__).resolve().parents[1] / "docker" / "omniparser" / "Dockerfile"
    )
    assert (
        "ENV USE_HUB_KERNELS=0" in dockerfile.read_text(encoding="utf-8").splitlines()
    )
