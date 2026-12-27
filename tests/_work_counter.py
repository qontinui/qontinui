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

    Only calls: a loop that makes none for each element, such as one that compares them
    with == or is, does not show. count_lines() sees such a loop, and an element whose
    __eq__ is written in Python makes every comparison a call.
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


class Lines:
    """How many lines of Python were run, once for every pass of a loop."""

    number = 0


@contextmanager
def count_lines() -> Iterator[Lines]:
    """Count the lines that the functions called in the with statement run.

    A loop inside a function written in C, such as list.index, does not show.
    """
    lines = Lines()

    def trace(_frame: Any, event: str, _arg: Any) -> Any:
        if event == "line":
            lines.number += 1
        return trace

    before = sys.gettrace()
    sys.settrace(trace)
    try:
        yield lines
    finally:
        sys.settrace(before)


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
