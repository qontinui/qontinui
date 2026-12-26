"""Find StateImages by any of their images."""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import replace

from ...model.state.state_image import StateImage
from .find_action import FindAction
from .find_options import FindOptions
from .find_result import FindResult
from .matches import Matches

logger = logging.getLogger(__name__)


async def find_state_images(
    find_action: FindAction, state_images: Sequence[StateImage], options: FindOptions
) -> list[FindResult]:
    """Look for each StateImage by all of its images.

    Each StateImage is a find of its own, so its results and its errors are its
    own, and patterns of two StateImages may share a name.

    Args:
        find_action: Performs the finds
        state_images: What to look for
        options: Find configuration for every image

    Returns:
        One result per StateImage, in order. Where several of its images match
        the same place the best match is kept. If nothing was found and an image
        could not be searched, debug_data["error"] says why, and the reason is
        logged. limit_reached is set if the search for any image stopped at its
        limit.
    """
    return list(
        await asyncio.gather(
            *(_find_state_image(find_action, image, options) for image in state_images)
        )
    )


async def _find_state_image(
    find_action: FindAction, state_image: StateImage, options: FindOptions
) -> FindResult:
    patterns, errors = state_image.build_patterns()
    options = replace(options, any_match=True)
    results = await find_action.find(patterns, options) if patterns else []
    if len(results) == 1 and not errors:
        return results[0]

    matches = Matches(
        [match for result in results for match in result.matches]
    ).remove_overlapping()
    if not options.find_all:
        matches = Matches(matches.to_list()[:1])
    errors += [
        r.debug_data["error"]
        for r in results
        if r.debug_data and r.debug_data.get("error")
    ]
    if errors and not matches:
        logger.error(
            f"Could not search for '{state_image.get_name()}': {'; '.join(errors)}"
        )
    return FindResult(
        matches=matches,
        found=bool(matches),
        pattern_name=state_image.get_name(),
        duration_ms=max((result.duration_ms for result in results), default=0.0),
        debug_data={"error": "; ".join(errors)} if errors and not matches else None,
        limit_reached=any(result.limit_reached for result in results),
    )
