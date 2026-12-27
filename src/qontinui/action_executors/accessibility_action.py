"""Act on the accessibility element a result's first match names.

The session clicks the element where it is now. A capture that can tell that the
element is covered fails instead.
When nothing could be sent, the caller clicks the point where it was found.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from ..hal.services.accessibility_session import ElementRef

if TYPE_CHECKING:
    from ..actions.action_result import ActionResult

logger = logging.getLogger(__name__)


def first_element(result: ActionResult | None) -> ElementRef | None:
    """Get the accessibility element behind a result's first match, if any."""
    if result is None or not result.matches:
        return None
    metadata = getattr(result.matches[0].match_object, "metadata", None)
    backend_metadata = getattr(metadata, "backend_metadata", None)
    if not isinstance(backend_metadata, dict) or "snapshot" not in backend_metadata:
        return None
    return ElementRef(
        backend_metadata["ref"],
        backend_metadata["snapshot"],
        backend_metadata["identity"],
        backend_metadata["role"],
        backend_metadata["name"],
        backend_metadata.get("target"),
        backend_metadata.get("is_only_match", False),
    )


async def click_element(context: Any, result: ActionResult) -> bool | None:
    """Click the element behind a result's first match.

    Args:
        context: Execution context
        result: Result whose first match is an accessibility element

    Returns:
        Whether the click succeeded, or None when nothing was sent and the point
        where the element was found is to be clicked instead

    Raises:
        RuntimeError: If nothing was sent and the element has no such point
    """
    element = first_element(result)
    if element is None or context.accessibility is None:
        return None
    outcome = await context.accessibility.click(element)
    if outcome is None:
        if not result.has_screen_position:
            raise RuntimeError(
                f"Element {element.ref} of the browser page can no longer be "
                "clicked; find it again"
            )
        logger.info(f"Element {element.ref} can no longer be clicked directly")
        return None
    if not outcome.success:
        logger.error(f"Accessibility click failed: {outcome.message}")
        return False
    await asyncio.sleep(outcome.wait_after_s)
    return True
