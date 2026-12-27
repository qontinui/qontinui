"""Copies what a workflow's own code gets, so that it cannot change the original."""

import logging
from copy import deepcopy
from typing import Any

logger = logging.getLogger(__name__)


class _Attempt(dict[int, Any]):
    """A memo of its own that also finds what was copied before.

    It is a real dict, since classes written in C accept no other memo.
    """

    def __init__(self, before: dict[int, Any]) -> None:
        super().__init__()
        self._before = before

    def __missing__(self, key: int) -> Any:
        return self._before[key]

    def __contains__(self, key: object) -> bool:
        return super().__contains__(key) or key in self._before

    def get(self, key: int, default: Any = None) -> Any:
        return self[key] if key in self else default


class PrivateCopier:
    """Copies values that may refer to each other, and keeps those references.

    A value that cannot be copied, such as an open file or a lock, is shared: a change
    that code makes inside it stays, also if the code fails.
    """

    def __init__(self) -> None:
        self._memo: dict[int, Any] = {}
        self._originals: list[Any] = []
        """Kept, since another value could otherwise get the ID of one in the memo."""

        self._shared: set[type] = set()

    def copy[T](self, value: T) -> T:
        """The copy of a value, the same one whenever it is asked for."""
        if id(value) in self._memo:
            return self._memo[id(value)]  # type: ignore[no-any-return]
        # What a failed attempt leaves is incomplete, so it does not go to the memo
        attempt = _Attempt(self._memo)
        try:
            copied: T = deepcopy(value, attempt)
        except Exception as e:
            around: T = self._copy_around(value, e)
            return around
        # Deepcopy keeps what it copied under the ID of the memo, which ends here
        if id(attempt) in attempt:
            self._originals.append(attempt.pop(id(attempt)))
        self._memo.update(attempt)
        return copied

    def _copy_around(self, value: Any, cause: Exception) -> Any:
        """Copy the containers in a value, down to what cannot be copied."""
        self._originals.append(value)
        copied: Any
        if type(value) is dict:
            copied = self._memo[id(value)] = {}
            copied.update((self.copy(k), self.copy(v)) for k, v in value.items())
        elif type(value) is list:
            copied = self._memo[id(value)] = []
            copied.extend(self.copy(item) for item in value)
        elif type(value) in (tuple, set):
            copied = self._memo[id(value)] = type(value)(self.copy(i) for i in value)
        else:
            copied = self._memo[id(value)] = value
            if type(value) not in self._shared:
                self._shared.add(type(value))
                logger.warning(
                    f"Code shares every {type(value).__name__}, which cannot be "
                    f"copied: {cause}"
                )
        return copied
