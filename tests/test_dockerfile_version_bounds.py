"""No docker/ Dockerfile writes a version bound the shell reads as a redirection.

In ``RUN pip install einops>=0.8`` the shell reads ``>=0.8`` as "send stdout to
a file named ``=0.8``": pip gets the bare name, the lower bound never applies and
the build still succeeds. Quote the specifier: ``"einops>=0.8"``.

Only ``>`` is checked. An unquoted ``<4`` reads from a file named ``4``, which
normally does not exist, so that build fails where it can be seen.

Not read: a command nested in a quoted string (``sh -c "..."``, ``"$(...)"``)
or behind ``ONBUILD``. A shell comment at the end of a ``RUN`` line is lexed as
code.
"""

from __future__ import annotations

import importlib.util
import shlex
from itertools import pairwise
from pathlib import Path

import pytest

DOCKER_DIR = Path(__file__).resolve().parents[1] / "docker"


def _load_parser():
    # docker/imagegen is its own project, so its tests are not importable here.
    path = DOCKER_DIR / "imagegen" / "tests" / "dockerfile_parse.py"
    spec = importlib.util.spec_from_file_location("dockerfile_parse", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


instructions = _load_parser().instructions


def _bounds_read_as_redirections(dockerfile: str) -> list[str]:
    """The filename each unquoted ``>=X`` or ``>X`` in a RUN instruction writes."""
    found: list[str] = []
    for instruction in instructions(dockerfile):
        keyword, _, command = instruction.partition(" ")
        if keyword.upper() != "RUN":
            continue
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        lexer.commenters = ""
        tokens = list(lexer)
        found.extend(
            target
            for operator, target in pairwise(tokens)
            if operator in (">", ">>") and target[:1] in "=0123456789"
        )
    return found


@pytest.mark.parametrize(
    "dockerfile,expected",
    [
        ("RUN pip install einops>=0.8", ["=0.8"]),
        ("RUN pip install einops>0.8", ["0.8"]),
        ("RUN pip install uvicorn[standard]>=0.32", ["=0.32"]),
        (
            "RUN pip install \\\n    timm>=1.0 \\\n    pillow>=11",
            ["=1.0", "=11"],
        ),
        ("RUN pip install \"einops>=0.8\" 'timm>=1.0'", []),
        ('RUN pip install "transformers>=4.46,<4.50"', []),
        ('RUN python -c "assert 2 >= 1"', []),
        ("RUN echo ok > /tmp/out 2>&1", []),
        ("# RUN pip install einops>=0.8", []),
    ],
)
def test_detection(dockerfile: str, expected: list[str]) -> None:
    assert _bounds_read_as_redirections(dockerfile) == expected


def test_no_docker_run_line_redirects_a_version_bound() -> None:
    # Matched on the exact name: a case-insensitive glob for ``Dockerfile*``
    # would also pick up dockerfile_parse.py and its bytecode.
    dockerfiles = sorted(
        p
        for p in DOCKER_DIR.rglob("*")
        if p.is_file() and (p.name == "Dockerfile" or p.name.endswith(".Dockerfile"))
    )
    assert DOCKER_DIR / "omniparser" / "Dockerfile" in dockerfiles
    offenders = [
        f"{path.relative_to(DOCKER_DIR)}: >{target}"
        for path in dockerfiles
        for target in _bounds_read_as_redirections(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"unquoted version bounds (quote the specifier): {offenders}"
