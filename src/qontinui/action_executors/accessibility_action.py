"""Turn accessibility elements into results, read them back and click them.

The session clicks the element where it is now. A capture that can tell that the
element is covered fails instead.
When nothing could be sent, the caller clicks the point where it was found.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from ..actions.action_result import ActionResult, ActionResultBuilder
from ..find.match import Match as FindMatch
from ..hal.services.accessibility_session import ElementRef
from ..model.element import Location, Region
from ..model.match import Match as ModelMatch
from ..model.match import MatchMetadata

if TYPE_CHECKING:
    from ..config import AccessibilityTarget

logger = logging.getLogger(__name__)


async def locate_elements(
    context: Any, target: AccessibilityTarget, vanishing: bool
) -> ActionResult | None:
    """Find the elements that a target names, one match per element.

    Args:
        context: Execution context
        target: Target with the ref, role or name to look for
        vanishing: The caller waits for the element to disappear

    Returns:
        ActionResult whose matches carry the element they stand for, which
        first_element() reads back, or None
    """
    found = await context.accessibility.find(target, vanishing=vanishing)
    if not found.elements:
        return None
    builder = ActionResultBuilder().with_success(True)
    if found.in_page:
        builder.without_screen_position()
    else:
        builder.with_screen_coordinates()
    for item in found.elements:
        bounds = item.bounds
        region = Region(bounds.x, bounds.y, bounds.width, bounds.height)
        match = ModelMatch(
            score=1.0,
            target=Location(
                x=bounds.x + bounds.width // 2,
                y=bounds.y + bounds.height // 2,
                region=region,
            ),
            metadata=MatchMetadata(
                backend_metadata={
                    "ref": item.element.ref,
                    "role": item.element.role,
                    "snapshot": item.element.snapshot,
                    "identity": item.element.identity,
                    "name": item.element.name,
                    "target": item.element.target,
                    "is_only_match": item.element.is_only_match,
                }
            ),
        )
        builder.add_match(
            FindMatch(match_object=match, in_screen_coordinates=not found.in_page)
        )
    return builder.build()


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
