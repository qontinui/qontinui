"""Steps that a cancellation must not leave half done."""

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

logger = logging.getLogger(__name__)


async def finish_even_if_cancelled(coroutine: Coroutine[Any, Any, None]) -> None:
    """Run a coroutine to its end, then pass on a cancellation that came meanwhile.

    For opening and closing what runs outside this process: cut short, it stays
    running with nothing left to close it. A second cancellation does end the
    coroutine, so that one that hangs can still be given up.
    """
    task = asyncio.ensure_future(coroutine)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        try:
            await task
        except Exception:
            # Raised, it would replace the cancellation
            logger.warning("A step failed after its caller was cancelled", exc_info=True)
        raise
