"""Code that is out of time stops, and other code sees the caller's context."""

import threading
import time
from contextvars import ContextVar

import pytest

from qontinui.action_executors.time_limit import run_with_time_limit

language: ContextVar[str] = ContextVar("language", default="none")


def test_code_that_is_out_of_time_does_not_go_on():
    ended = threading.Event()

    def count() -> None:
        try:
            while True:
                time.sleep(0.001)
        finally:
            ended.set()

    with pytest.raises(TimeoutError, match="Counting exceeded 0.1s timeout"):
        run_with_time_limit(count, 0.1, "Counting")

    assert ended.wait(10)


def test_code_sees_the_context_variables_of_its_caller():
    token = language.set("en")
    try:
        assert run_with_time_limit(language.get, 10, "Reading") == "en"
    finally:
        language.reset(token)


def test_what_ends_a_process_is_an_ordinary_error():
    def leave() -> None:
        raise SystemExit(3)

    with pytest.raises(RuntimeError, match="SystemExit: 3"):
        run_with_time_limit(leave, 10, "Leaving")
