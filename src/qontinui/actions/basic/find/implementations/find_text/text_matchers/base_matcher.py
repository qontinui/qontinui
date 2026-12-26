"""Base text matcher interface.

Abstract base class for text matching strategies.
"""

import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class TextOccurrence:
    """Where a text was found in a recognised line, and how well it matches."""

    start: int
    """Index of the first character in the recognised line."""

    end: int
    """Index after the last character in the recognised line."""

    score: float
    """Similarity (0.0-1.0), where 1.0 is a perfect match."""


def normalized_pieces(text: str) -> list[tuple[str, int, int]]:
    """Normalise a text to NFKC, piece by piece.

    The normalised text can be longer or shorter than the original: a ligature
    becomes two characters, a letter and its accent become one.

    Args:
        text: Text to normalise

    Returns:
        The smallest pieces that normalise independently of each other: the
        normalised piece, and its start and end in the original text
    """
    pieces: list[tuple[str, int, int]] = []
    for i, char in enumerate(text):
        normalized = unicodedata.normalize("NFKC", char)
        if pieces:
            previous, start, _ = pieces[-1]
            joined = unicodedata.normalize("NFKC", text[start : i + 1])
            is_mark = unicodedata.combining(normalized[0]) != 0
            if is_mark or joined != previous + normalized:
                pieces[-1] = (joined, start, i + 1)
                continue
        pieces.append((normalized, i, i + 1))
    return pieces


class BaseMatcher(ABC):
    """Abstract base class for text matchers.

    Implements the Strategy pattern for different text matching algorithms.
    Matchers compare changed texts (normalised, without case or whitespace) but
    report positions in the recognised line, which is what is on the screen.
    """

    def __init__(
        self,
        case_sensitive: bool = False,
        ignore_whitespace: bool = False,
        normalize_unicode: bool = True,
    ) -> None:
        """Initialize text matcher.

        Args:
            case_sensitive: Whether matching should be case-sensitive
            ignore_whitespace: Whether to ignore whitespace in matching
            normalize_unicode: Whether to compare the NFKC forms of the texts
        """
        self.case_sensitive = case_sensitive
        self.ignore_whitespace = ignore_whitespace
        self.normalize_unicode = normalize_unicode

    def find(self, search_text: str, found_text: str) -> list[TextOccurrence]:
        """Find every occurrence of a text in a recognised line.

        Args:
            search_text: Text to search for
            found_text: Line found by OCR

        Returns:
            Occurrences from left to right, each at least one character long

        Raises:
            ValueError: If the text cannot be searched for
        """
        search = self.prepare(search_text)
        changed = self._change(found_text)
        found = "".join(char for char, _, _ in changed)
        occurrences = (
            TextOccurrence(changed[start][1], changed[end - 1][2], score)
            for start, end, score in self._search(search, found)
            if end > start
        )
        # A letter that occurs twice in one ligature is in one place
        return list(dict.fromkeys(occurrences))

    def match(self, search_text: str, found_text: str) -> float:
        """Get the best similarity score of a text in a recognised line.

        Args:
            search_text: Text to search for
            found_text: Line found by OCR

        Returns:
            Similarity score (0.0-1.0), 0.0 if the text does not occur
        """
        return max((o.score for o in self.find(search_text, found_text)), default=0.0)

    def prepare(self, search_text: str) -> str:
        """Change the text to search for as the recognised lines are changed.

        Args:
            search_text: Text to search for

        Returns:
            Text to compare with

        Raises:
            ValueError: If nothing is left to search for
        """
        search = "".join(char for char, _, _ in self._change(search_text))
        if not search:
            raise ValueError(f"The text to search for is empty: {search_text!r}")
        return search

    @abstractmethod
    def _search(self, search: str, found: str) -> Iterable[tuple[int, int, float]]:
        """Find the prepared text in a changed line.

        Returns:
            Start, end and score of every occurrence
        """

    def _change(self, text: str) -> list[tuple[str, int, int]]:
        """Change a text as configured, keeping where each character came from.

        Returns:
            Each character of the changed text, with the start and end of what
            it came from in the original text
        """
        if self.normalize_unicode:
            pieces = normalized_pieces(text)
        else:
            pieces = [(char, i, i + 1) for i, char in enumerate(text)]
        return [
            (char, start, end)
            for piece, start, end in pieces
            for char in (piece if self.case_sensitive else piece.casefold())
            if not (self.ignore_whitespace and char.isspace())
        ]
