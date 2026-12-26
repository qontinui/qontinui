"""Find StateImages by any of their images."""

import asyncio
from collections.abc import Sequence

from ...model.state.state_image import StateImage
from .find_action import FindAction
from .find_options import FindOptions
from .find_result import FindResult
from .matches import Matches


async def find_state_images(
    find_action: FindAction, state_images: Sequence[StateImage], options: FindOptions
) -> list[FindResult]:
    """Look for each StateImage by all of its images.

    Each StateImage is a find of its own. One find over the images of several
    keys its results by pattern name and suppresses overlapping matches, so of
    two similar StateImages one would read as absent.

    Args:
        find_action: Performs the finds
        state_images: What to look for
        options: Find configuration for every image

    Returns:
        One result per StateImage, in order. Where several of its images match
        the same place the best match is kept. If nothing was found and one of
        the searches failed, debug_data["error"] says why.
    """
    return list(
        await asyncio.gather(
            *(_find_state_image(find_action, image, options) for image in state_images)
        )
    )


async def _find_state_image(
    find_action: FindAction, state_image: StateImage, options: FindOptions
) -> FindResult:
    results = await find_action.find(state_image.get_patterns(), options)
    if len(results) == 1:
        return results[0]

    matches = Matches(
        [match for result in results for match in result.matches]
    ).remove_overlapping()
    if not options.find_all:
        matches = Matches(matches.to_list()[:1])
    errors = [r.debug_data.get("error") for r in results if r.debug_data]
    error = next(filter(None, errors), None)
    return FindResult(
        matches=matches,
        found=bool(matches),
        pattern_name=state_image.get_name(),
        duration_ms=max(result.duration_ms for result in results),
        debug_data={"error": error} if error and not matches else None,
    )
