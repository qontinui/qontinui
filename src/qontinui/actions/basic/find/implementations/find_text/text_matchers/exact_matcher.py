"""Matchers that look for the text as it is written."""

from collections.abc import Iterable

from .base_matcher import BaseMatcher


class ExactMatcher(BaseMatcher):
    """Matches a line that is the search text."""

    def _search(self, search: str, found: str) -> Iterable[tuple[int, int, float]]:
        if found == search:
            yield 0, len(found), 1.0


class ContainsMatcher(BaseMatcher):
    """Matches every place where the search text occurs in a line."""

    def _search(self, search: str, found: str) -> Iterable[tuple[int, int, float]]:
        start = found.find(search)
        while start >= 0:
            end = start + len(search)
            yield start, end, 1.0
            start = found.find(search, end)


class StartsWithMatcher(BaseMatcher):
    """Matches the search text at the start of a line."""

    def _search(self, search: str, found: str) -> Iterable[tuple[int, int, float]]:
        if found.startswith(search):
            yield 0, len(search), 1.0


class EndsWithMatcher(BaseMatcher):
    """Matches the search text at the end of a line."""

    def _search(self, search: str, found: str) -> Iterable[tuple[int, int, float]]:
        if found.endswith(search):
            yield len(found) - len(search), len(found), 1.0
