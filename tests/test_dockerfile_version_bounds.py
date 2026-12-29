"""No docker/ Dockerfile writes a version bound the shell reads as a redirection.

In ``RUN pip install einops>=0.8`` the shell reads ``>=0.8`` as "send stdout to
a file named ``=0.8``": pip gets the bare name, the lower bound never applies and
the build still succeeds. Quote the specifier: ``"einops>=0.8"``.

Only ``>`` is checked. An unquoted ``<4`` reads from a file named ``4``, which
normally does not exist, so that build fails where it can be seen.
"""

from __future__ import annotations

import importlib.util
import json
import re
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


# A quoted string or an escaped character (kept), or a comment (dropped).
_SHELL_COMMENT = re.compile(r"""('[^']*'|"(?:\\.|[^"\\])*"|\\.)|(?<![^\s;&|()])#.*""")


def _substitutions(text: str) -> list[str]:
    """The command inside each ``$(...)`` of ``text``; ``$((...))`` is arithmetic."""
    commands = []
    for opening in re.finditer(r"\$\((?!\()", text):
        depth = 1
        for index in range(opening.end(), len(text)):
            depth += {"(": 1, ")": -1}.get(text[index], 0)
            if not depth:
                commands.append(text[opening.end() : index])
                break
    return commands


# A ``[[ ]]`` or ``(( ))`` comparison, where ``>`` redirects nothing. One that
# holds a substitution with its own ``<`` or ``>`` is left to the lexer.
_COMPARISON = re.compile(
    r"""(?<![^\s;&|])(?:\[\[(?=\s)(?:\$\([^()<>]*\)|(?!\$\(|\]\])[^\n])*\]\]"""
    r"""|\(\((?:\$\([^()<>]*\)|(?!\$\(|\)\))[^\n])*\)\))"""
)


def _drop_comparison(match: re.Match[str]) -> str:
    """``((`` may also open two subshells. A command has words side by side, which
    arithmetic does not, and is left to the lexer."""
    text = match.group()
    # A substitution is one operand, unless it opens the span and may name a command.
    words = re.sub(r"(?<!\(\()\$\([^()<>]*\)", "0", text)
    command = text.startswith("((") and re.search(r"""[A-Za-z_]\w*\s+[\w"'./]""", words)
    return text if command else "true"


def _keep(match: re.Match[str]) -> str:
    """Drop a comment. A quoted or escaped ``<`` or ``>`` alone is a plain word."""
    text = match.group(1) or ""
    return "word" if re.fullmatch(r"""\\[<>]|(["'])[<>]+\1""", text) else text


# A cluster of shell flags that includes ``c``; not ``-rcfile`` or ``-march``.
_DASH_C = re.compile(r"-[aefhiluvxE]*c[aefhiluvxEc]*")


def _shell_scripts(tokens: list[str]) -> list[str]:
    """The strings a shell's ``-c`` runs, whatever options precede it."""
    scripts = []
    in_shell = False
    for index, token in enumerate(tokens):
        if token.rsplit("/", 1)[-1] in ("sh", "bash", "ash", "dash"):
            in_shell = True
        elif set(token) <= set("();<>|&"):
            in_shell = False
        elif in_shell and _DASH_C.fullmatch(token):
            rest = tokens[index + 1 :]
            scripts.extend(rest[1:2] if rest[:1] == ["--"] else rest[:1])
            in_shell = False
    return scripts


def _redirections(command: str) -> list[str]:
    """The ``=X`` or ``X`` filenames that unquoted ``>`` writes in a shell command,
    including one passed to ``sh -c`` or substituted with ``"$(...)"``."""
    command = _COMPARISON.sub(_drop_comparison, _SHELL_COMMENT.sub(_keep, command))
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError:
        # Quoting that shlex cannot follow: report every bound-like ``>``, so
        # that nothing passes unread.
        return re.findall(r">(=[^\s;&|\"']*|\d[\w.]*)", command)
    found = [
        target
        for operator, target in pairwise(tokens)
        if operator in (">", ">>") and target[:1] in "=0123456789"
    ]
    nested = _shell_scripts(tokens)
    for token in tokens:
        nested.extend(_substitutions(token))
    for script in nested:
        found.extend(_redirections(script))
    return found


def _exec_form_scripts(command: str) -> list[str] | None:
    """For an exec-form ``RUN ["sh", "-c", ...]``, the strings a shell runs; no
    shell reads the other elements. ``None`` for a shell-form command."""
    start = re.match(r"(?:--\S+\s+)*(?=\[)", command)
    if not start:
        return None
    try:
        argv = json.loads(command[start.end() :])
    except ValueError:
        return None  # ``[ -f x ] && ...`` is shell form
    if not all(isinstance(word, str) for word in argv):
        return None
    return _shell_scripts(argv)


def _bounds_read_as_redirections(dockerfile: str) -> list[str]:
    """The filename each unquoted ``>=X`` or ``>X`` in a RUN instruction writes."""
    found: list[str] = []
    for instruction in instructions(dockerfile):
        keyword, _, command = instruction.partition(" ")
        if keyword.upper() == "ONBUILD":
            keyword, _, command = command.strip().partition(" ")
        if keyword.upper() != "RUN":
            continue
        command = command.strip()
        scripts = _exec_form_scripts(command)
        for script in [command] if scripts is None else scripts:
            found.extend(_redirections(script))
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
        ("RUN pip install x # don't, needs >=3", []),
        ("RUN pip install x#egg>=3", ["=3"]),
        ('RUN echo "# no" && pip install x>=1', ["=1"]),
        ("ONBUILD RUN pip install x>=1", ["=1"]),
        ('RUN /bin/sh -c "pip install x>=1"', ["=1"]),
        ('RUN echo "$(pip install x>=1)"', ["=1"]),
        ('RUN echo "$(nproc) jobs (it\'s)"', []),
        ('RUN echo "$((2>1))"', []),
        ('RUN bash -ec "pip install x>=1"', ["=1"]),
        ('RUN bash -euo pipefail -c "pip install x>=1"', ["=1"]),
        ('RUN sh build.sh && python -c "assert 2 >= 1"', []),
        ('RUN bash -Eeuc "pip install x>=1"', ["=1"]),
        ('RUN sh -ce "pip install x>=1"', ["=1"]),
        ('RUN sh -c -- "pip install x>=1"', ["=1"]),
        ('RUN /bin/ash -c "pip install x>=1"', ["=1"]),
        ('RUN ["dash", "-c", "pip install x>=1"]', ["=1"]),
        ('RUN bash -rcfile f -c "pip install x>=1"', ["=1"]),
        ('RUN [ a ">" 1 ]', []),
        ("RUN expr 2 \\> 1", []),
        ("RUN [[ 2 > 1 ]] && pip install x>=1", ["=1"]),
        ("RUN (( $(nproc) > 1 )) && make", []),
        ("RUN echo '$(it\"s)'", []),
        ("RUN echo \"$(echo ')')\"", []),
        ("RUN echo $'it\\'s' && pip install x>=1", ["=1"]),
        ('RUN python3 -c "print(1<<20)" && pip install x>=1', ["=1"]),
        ('RUN cat <<<"hi" && pip install x>=1', ["=1"]),
        ("RUN ((cd /a && pip install x>=1) && (echo ok))", ["=1"]),
        ("RUN ((pip install x>=1))", ["=1"]),
        ('RUN bash -c "(( a > 1 && b > 0 ))"', []),
        ('RUN bash -c "for ((i=3; i>0; i--)); do :; done"', []),
        ('RUN bash -c "(( $(getconf _NPROCESSORS_ONLN) > 1 ))"', []),
        ("RUN (($(which pip) x>=1))", ["=1"]),
        ("RUN echo $'it\\'s' && pip install x>=${V}", ["=${V}"]),
        ('RUN sh build.sh -march ">=1"', []),
        ('RUN ["sh", "-c", "pip install x>=1"]', ["=1"]),
        ('RUN ["/bin/bash", "-euo", "pipefail", "-c", "pip install x>=1"]', ["=1"]),
        ('RUN --network=none ["sh", "-c", "pip install x>=1"]', ["=1"]),
        ('RUN ["pip", "install", "x>=1"]', []),
        ('RUN ["echo", ">", "1"]', []),
        ("RUN [ -f x ] && pip install x>=1", ["=1"]),
    ],
)
def test_detection(dockerfile: str, expected: list[str]) -> None:
    assert _bounds_read_as_redirections(dockerfile) == expected


@pytest.mark.parametrize("delimiter", ["EOF", "1", '"123"', "'END-1'", "\\EOF"])
def test_a_heredoc_is_refused(delimiter: str) -> None:
    end = delimiter.strip("\"'\\")
    with pytest.raises(AssertionError, match="heredoc"):
        instructions(f"RUN <<{delimiter}\npip install x>=1\n{end}\n")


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
