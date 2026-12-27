"""Copies what a workflow's own code gets, so that it cannot change the original."""

import logging
from copy import deepcopy
from typing import Any

logger = logging.getLogger(__name__)


class PrivateCopier:
    """Copies values that may refer to each other, and keeps those references.

    A value that cannot be copied, such as an open file or a lock, is shared: a change
    that code makes inside it stays, also if the code fails.
    """

    def __init__(self) -> None:
        self._memo: dict[int, Any] = {}
        self._originals: list[Any] = []
        """Kept, since another value could otherwise get the ID of one in the memo."""

    def copy[T](self, value: T) -> T:
        """The copy of a value, the same one whenever it is asked for."""
        if id(value) in self._memo:
            return self._memo[id(value)]  # type: ignore[no-any-return]
        known = set(self._memo)
        try:
            return deepcopy(value, self._memo)
        except Exception as e:
            # What the failed attempt left there is incomplete
            for key in self._memo.keys() - known:
                del self._memo[key]
            around: T = self._copy_around(value, e)
            return around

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
            logger.warning(
                f"Code shares a {type(value).__name__}, which cannot be copied: {cause}"
            )
            copied = self._memo[id(value)] = value
        return copied
