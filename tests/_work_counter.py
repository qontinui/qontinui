"""Counts work, for tests that must not depend on how loaded the machine is."""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class Calls:
    """How many functions were called, those written in C included."""

    number = 0


@contextmanager
def count_calls() -> Iterator[Calls]:
    """Count the calls of the body of the with statement, and of threads it starts.

    A loop in Python over every pixel or every element makes some for each of them.
    """
    calls = Calls()

    def count(_frame: Any, event: str, _arg: Any) -> None:
        if event in ("call", "c_call"):
            calls.number += 1

    before = sys.getprofile()
    before_in_threads = threading.getprofile()
    threading.setprofile(count)
    sys.setprofile(count)
    try:
        yield calls
    finally:
        sys.setprofile(before)
        threading.setprofile(before_in_threads)  # type: ignore[arg-type]


class CountingLock:
    """A reentrant lock that counts how often it was taken."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.taken = 0

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        got = self._lock.acquire(blocking, timeout)
        self.taken += got  # Its owner only, so no other thread is counting
        return got

    def release(self) -> None:
        self._lock.release()
