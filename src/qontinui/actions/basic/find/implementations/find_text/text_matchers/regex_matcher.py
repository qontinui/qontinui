"""Regular expression text matching implementation."""

import re
from collections.abc import Iterable

from .base_matcher import BaseMatcher, normalized_pieces


def _normalize_pattern(pattern: str) -> str:
    """Normalise a pattern to NFKC without changing what is an operator.

    A full-width plus sign, for example, stands for itself, but its normalised
    form is an operator, so it is escaped.
    """
    result = ""
    backslash = ""  # not yet known whether it escapes a changed character
    for piece, start, end in normalized_pieces(pattern):
        original = pattern[start:end]
        if piece != original:
            result += re.escape(piece)
            backslash = ""
        elif original == "\\" and not backslash:
            backslash = original
        else:
            result += backslash + original
            backslash = ""
    return result + backslash


class RegexMatcher(BaseMatcher):
    """Regular expression matching.

    Matches text using Python regular expressions. Every match of the pattern
    in a line counts, except one of no characters.
    """

    def __init__(
        self, case_sensitive: bool = False, normalize_unicode: bool = True
    ) -> None:
        """Initialize regex matcher.

        There is no ignore_whitespace: removing whitespace from the line would
        change what the pattern means.

        Args:
            case_sensitive: Whether matching should be case-sensitive
            normalize_unicode: Whether to compare the NFKC forms of the texts
        """
        # The case is left to the pattern's flags: folding would turn \S into \s
        super().__init__(case_sensitive=True, normalize_unicode=normalize_unicode)
        self._flags = re.NOFLAG if case_sensitive else re.IGNORECASE

    def prepare(self, search_text: str) -> str:
        """Check a pattern and normalise it.

        Args:
            search_text: Regular expression

        Returns:
            Regular expression to search with

        Raises:
            ValueError: If the pattern is empty or invalid, or matches the empty
                text, which is everywhere
        """
        pattern = search_text
        if self.normalize_unicode:
            pattern = _normalize_pattern(pattern)
        try:
            matches_nothing = re.fullmatch(pattern, "", self._flags)
        except re.error as e:
            raise ValueError(f"Invalid regular expression {search_text!r}: {e}") from e
        if matches_nothing:
            raise ValueError(
                f"The regular expression {search_text!r} matches the empty text"
            )
        return pattern

    def _search(self, search: str, found: str) -> Iterable[tuple[int, int, float]]:
        for match in re.finditer(search, found, self._flags):
            yield match.start(), match.end(), 1.0
