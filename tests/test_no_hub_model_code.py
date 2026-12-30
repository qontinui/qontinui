"""No model loader runs unpinned Python fetched from a model hub.

``trust_remote_code=True`` runs whatever code the model's repo holds when it loads.
"""

from __future__ import annotations

import ast
import re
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


def _hub_loads(tree: ast.Module) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("hub.load")
    ]


def test_every_torch_hub_load_names_a_commit():
    """``torch.hub.load`` runs the repo's ``hubconf.py``, so the repo must be pinned."""
    found = []
    for path in FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        constants = {
            target.id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for call in _hub_loads(tree):
            repo = call.args[0]
            value = constants.get(repo.id) if isinstance(repo, ast.Name) else None
            keywords = {k.arg: ast.unparse(k.value) for k in call.keywords}
            found.append((path.name, value, keywords.get("skip_validation")))
    assert found, "the check no longer sees DINOv2Embedder's load"
    for name, value, skip_validation in found:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+:[0-9a-f]{40}", str(value)), (name, value)
        # Without it torch refuses a commit that is no longer a branch or tag head.
        assert skip_validation == "True", name
