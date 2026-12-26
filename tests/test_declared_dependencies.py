"""What qontinui cannot run without is declared, not left to another package."""

import ast
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

ROOT = Path(__file__).parents[1]
OWN = {"qontinui", "qontinui_web"}
# vga/shadow_log.py checks for it first and says that it does not store its samples
CHECKED_FIRST = {"psycopg"}


def _required_imports(tree: ast.AST) -> set[str]:
    """Top-level packages imported outside any try, function-level ones too."""
    found: set[str] = set()
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Try):
            continue
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
        found |= _required_imports(node)
    return found


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def test_every_required_import_is_declared():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = {_normal(name) for name in project["tool"]["poetry"]["dependencies"]}
    distributions = packages_distributions()

    undeclared: dict[str, str] = {}
    for file in sorted((ROOT / "src").rglob("*.py")):
        if "tests" in file.parts[len(ROOT.parts) :]:
            continue
        for package in _required_imports(ast.parse(file.read_text(encoding="utf-8"))):
            if package in sys.stdlib_module_names | OWN | CHECKED_FIRST:
                continue
            owners = {_normal(name) for name in distributions.get(package, [package])}
            if not owners & declared:
                undeclared.setdefault(package, str(file.relative_to(ROOT)))

    assert undeclared == {}
