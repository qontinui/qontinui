"""Runs the async action pipeline from synchronous code."""

import asyncio
import concurrent.futures
import contextvars
import inspect
from collections.abc import Awaitable, Coroutine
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


def resolve_awaitable(value: Any) -> Any:
    """Run an awaitable and return its result; return any other value unchanged.

    A caller of a user's function gets the outcome of an ``async def`` function in
    place of its coroutine, which is always truthy and has not run yet.
    """
    if not inspect.isawaitable(value):
        return value

    async def wait(awaitable: Awaitable[Any]) -> Any:
        return await awaitable

    return run_coroutine_sync(wait(value))
