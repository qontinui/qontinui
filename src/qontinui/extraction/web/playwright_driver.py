"""A Playwright driver that does not outlive a cancelled caller."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from playwright.async_api import Playwright

from ...util.cancellation import finish_even_if_cancelled

if TYPE_CHECKING:
    from playwright.async_api._context_manager import PlaywrightContextManager


@asynccontextmanager
async def running_driver(
    manager: "PlaywrightContextManager",
) -> AsyncIterator[Playwright]:
    """Start the driver of `async_playwright()` and stop it at the end of the block.

    `async with async_playwright()` leaves the driver process running when the
    cancellation comes while it starts. Stopping the driver also ends the
    browsers it launched. A second cancellation does end the start or the stop, so
    that one that hangs can still be given up, and then the driver stays.
    """
    started: list[Playwright] = []

    async def start() -> None:
        started.append(await manager.start())

    try:
        await finish_even_if_cancelled(start())
        yield started[0]
    finally:
        if started:
            await finish_even_if_cancelled(started[0].stop())
