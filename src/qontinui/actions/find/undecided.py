"""A look that found nothing and could not search everywhere has not decided whether
the image is on screen. These are for the finds whose result has no room to say so."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Iterable

from ...linked_regions import UnplacedRegionError
from ...vision_exceptions import VisualSearchError

POLL_SECONDS = 0.5


def undecided_search(
    name: str, causes: Iterable[str], *, region_left_out: bool
) -> VisualSearchError:
    """The error for an image that was not found by a search that could not run.

    Args:
        name: Name of the image
        causes: Why it could not be told whether the image is on screen
        region_left_out: Whether a search region had no place

    Returns:
        An UnplacedRegionError if a region was left out, since looking again can help
    """
    error = UnplacedRegionError if region_left_out else VisualSearchError
    return error(f"Could not search for '{name}': {'; '.join(causes)}")


async def look_until[T](look: Callable[[], Awaitable[T]], timeout: float) -> T:
    """Look at the screen until there is a result. Looks at least once.

    Args:
        look: Gives the result, a false value if there is none yet
        timeout: Seconds to go on for. A look that has started is finished

    Returns:
        What the last look gave

    Raises:
        VisualSearchError: If the last look could not tell
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            result = await look()
        except VisualSearchError:
            if time.monotonic() >= deadline:
                raise
        else:
            if result or time.monotonic() >= deadline:
                return result
        await asyncio.sleep(max(0.0, min(POLL_SECONDS, deadline - time.monotonic())))
