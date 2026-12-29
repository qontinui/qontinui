"""The one Dockerfile parser the image tests share.

test_facade_config.py and test_llama_swap_image.py both read docker/llama-swap/Dockerfile; they
used to carry a parser each, which joined continuations differently. A requirements lock keeps
its own line joiner (test_llama_swap_image._lock_lines): it is not a Dockerfile.
"""

from __future__ import annotations

import re


def _has_heredoc(dockerfile: str) -> bool:
    """Whether a ``<<WORD`` has a later line that is exactly ``WORD``. A shift
    (``1<<20``) and a here-string (``<<<"x"``) have no such line."""
    opening = r"(?<!<)<<-?[ \t]*[\"'\\]?([^\s\"'\\<>;&|()]+)"
    return any(
        match[1]
        in (line.strip() for line in dockerfile[match.end() :].splitlines()[1:])
        for match in re.finditer(opening, dockerfile)
    )


def instructions(dockerfile: str) -> list[str]:
    """The Dockerfile's instructions, one per entry, joined as Docker's parser
    joins continuations (default ``\\`` escape, no heredocs; an escape directive
    or a heredoc is refused rather than misread).

    Comment lines and blank lines are dropped first (Docker skips both inside a
    continuation, and a trailing backslash on a comment continues nothing), then
    each backslash continuation, trailing spaces or tabs allowed, is joined to
    the next line with nothing between them.
    """
    assert not re.search(
        r"(?im)^\s*#\s*escape\s*=", dockerfile
    ), "an escape directive is not modelled"
    assert not _has_heredoc(dockerfile), "a heredoc is not modelled"
    kept = "\n".join(
        line
        for line in dockerfile.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    joined = re.sub(r"\\[ \t]*\n", "", kept)
    return [line.strip() for line in joined.splitlines()]
