"""Ends code of a workflow's author that runs for too long, on any thread."""

import contextvars
import ctypes
import threading
from collections.abc import Callable


class _OutOfTime(BaseException):
    """Raised inside the code. Not an Exception, so that it cannot catch this."""


def run_with_time_limit[T](function: Callable[[], T], seconds: float, what: str) -> T:
    """Call a function on a thread of its own, and give up on it after some time.

    A function that is out of time is stopped before its next Python instruction. One
    that waits outside Python, as time.sleep() does, is left behind until it returns.

    Args:
        function: What to call
        seconds: How long it may take
        what: What the error says took too long

    Returns:
        What the function returned. An Exception that it raised is raised here.

    Raises:
        TimeoutError: If the function took too long
        RuntimeError: If it raised something else, such as SystemExit, which would
            end this process or thread too
    """
    returned: list[T] = []
    raised: list[BaseException] = []

    def call() -> None:
        try:
            returned.append(function())
        except BaseException as e:
            raised.append(e)

    context = contextvars.copy_context()
    thread = threading.Thread(
        target=context.run, args=(call,), name="time-limited", daemon=True
    )
    thread.start()
    try:
        thread.join(seconds)
    finally:
        if thread.is_alive() and thread.ident is not None:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(thread.ident), ctypes.py_object(_OutOfTime)
            )
    if raised and not isinstance(raised[0], _OutOfTime):
        error = raised[0]
        if isinstance(error, Exception):
            raise error
        raise RuntimeError(f"{type(error).__name__}: {error}") from error
    if not returned:
        raise TimeoutError(f"{what} exceeded {seconds}s timeout")
    return returned[0]
