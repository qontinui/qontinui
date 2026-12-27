"""Runs the async action pipeline from synchronous code."""

import asyncio
import concurrent.futures
import contextvars
from collections.abc import Coroutine
from typing import Any


def run_coroutine_sync[T](coro: Coroutine[Any, Any, T]) -> T:
    """Drive a coroutine to completion and return its result.

    asyncio.run() refuses to nest, so when a loop already runs on this thread
    the coroutine gets a loop of its own on a worker thread, with a copy of the
    caller's context variables.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(contextvars.copy_context().run, asyncio.run, coro).result()
