"""Fuzzy text matching implementation."""

from collections.abc import Iterable
from difflib import SequenceMatcher

from .base_matcher import BaseMatcher


def _edit_distance(a: str, b: str) -> int:
    """Count the insertions, deletions and replacements that turn a into b."""
    distances = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        diagonal, distances[0] = distances[0], i
        for j, char_b in enumerate(b, 1):
            replaced = diagonal + (char_a != char_b)
            diagonal = distances[j]
            distances[j] = min(replaced, distances[j] + 1, distances[j - 1] + 1)
    return distances[-1]


class FuzzyMatcher(BaseMatcher):
    """Fuzzy/approximate text matching.

    Compares the search text with the whole line, so a match covers the line.
    Handles OCR errors and slight variations in text.
    """

    def __init__(
        self,
        case_sensitive: bool = False,
        ignore_whitespace: bool = False,
        normalize_unicode: bool = True,
        threshold: float = 0.8,
        max_edit_distance: int | None = None,
    ) -> None:
        """Initialize fuzzy matcher.

        Args:
            case_sensitive: Whether matching should be case-sensitive
            ignore_whitespace: Whether to ignore whitespace in matching
            normalize_unicode: Whether to compare the NFKC forms of the texts
            threshold: Minimum similarity (0.0-1.0) of a match
            max_edit_distance: Most characters that may differ (None = no limit)
        """
        super().__init__(case_sensitive, ignore_whitespace, normalize_unicode)
        self.threshold = threshold
        self.max_edit_distance = max_edit_distance

    def _search(self, search: str, found: str) -> Iterable[tuple[int, int, float]]:
        # autojunk ignores frequent characters in long texts
        similarity = SequenceMatcher(None, search, found, autojunk=False).ratio()
        if similarity < self.threshold:
            return
        limit = self.max_edit_distance
        if limit is None or _edit_distance(search, found) <= limit:
            yield 0, len(found), similarity
