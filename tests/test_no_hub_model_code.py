"""No model loader asks to run Python fetched from the Hugging Face Hub.

``trust_remote_code=True`` runs whatever code the model's repo holds when it loads.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [*(ROOT / "src").rglob("*.py"), ROOT / "docker" / "omniparser" / "server.py"]


def _trusting_calls(source: str) -> list[int]:
    return [
        node.value.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.keyword)
        and node.arg == "trust_remote_code"
        and isinstance(node.value, ast.Constant)
        and node.value.value is True
    ]


def test_no_loader_trusts_hub_code():
    assert len(FILES) > 100
    found = [
        f"{path.relative_to(ROOT)}:{line}"
        for path in FILES
        for line in _trusting_calls(path.read_text(encoding="utf-8"))
    ]
    assert found == []


def test_the_check_sees_a_trusting_call():
    assert _trusting_calls("load('m', trust_remote_code=True)") == [1]
