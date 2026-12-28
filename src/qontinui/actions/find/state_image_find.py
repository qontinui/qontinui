"""Find StateImages by any of their images."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from ...model.element import Pattern
from ...model.state.state_image import StateImage
from .find_action import FindAction
from .find_options import FindOptions
from .find_options_builder import CascadeContext, cascade_search_regions
from .find_result import FindResult
from .matches import Matches

if TYPE_CHECKING:
    from ...navigation_visibility import ImageSearcher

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
        options: Find configuration for every image. Without search regions, each
            image is searched in its own, else in those of its StateImage. A region
            that is linked to a StateImage of the loaded configuration is where that
            one is found

    Returns:
        One result per StateImage, in order. Where several of its images match
        the same place the best match is kept. If nothing was found and an image
        could not be searched, debug_data["error"] says why, and the reason is
        logged. limit_reached is set if the search for any image stopped at its
        limit.
    """
    from ...navigation_visibility import ImageSearcher

    searcher = ImageSearcher(
        monitor_index=options.monitor_index,
        picture=options.image,
        find_action=find_action,
    )
    return list(
        await asyncio.gather(
            *(
                _find_state_image(find_action, image, options, searcher)
                for image in state_images
            )
        )
    )


async def _find_state_image(
    find_action: FindAction,
    state_image: StateImage,
    options: FindOptions,
    searcher: ImageSearcher,
) -> FindResult:
    patterns, errors = state_image.build_patterns()
    if not options.search_regions:
        patterns = [
            pattern
            for pattern in patterns
            if await _place_links(pattern, options, searcher, errors)
        ]
    options = replace(options, any_match=True)
    results: list[FindResult] = []
    duration_ms = 0.0
    for group, group_options in _by_search_regions(patterns, state_image, options):
        found = await find_action.find(group, group_options)
        results += found
        duration_ms += max((result.duration_ms for result in found), default=0.0)
        if not options.find_all and any(result.found for result in found):
            break
    if len(patterns) == 1 and len(results) == 1 and not errors:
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
        duration_ms=duration_ms,
        debug_data={"error": "; ".join(errors)} if errors and not matches else None,
        limit_reached=any(result.limit_reached for result in results),
    )


async def _place_links(
    pattern: Pattern, options: FindOptions, searcher: ImageSearcher, errors: list[str]
) -> bool:
    """Give the pattern's linked search regions their place, and say whether there
    is anywhere to search for it. The reasons for missing regions go to errors."""
    if not pattern.search_regions.unplaced_links:
        return True
    placed = await searcher.place(
        pattern.search_regions, pattern, options.monitor_index
    )
    errors += placed.causes
    pattern.search_regions = placed.regions
    return not placed.regions.is_empty()


def _by_search_regions(
    patterns: list[Pattern], state_image: StateImage, options: FindOptions
) -> list[tuple[list[Pattern], FindOptions]]:
    """Group the patterns that are searched in the same regions, in order."""
    if options.search_regions:
        return [(patterns, options)] if patterns else []

    groups: list[tuple[list[Pattern], FindOptions]] = []
    for pattern in patterns:
        regions = cascade_search_regions(
            CascadeContext(pattern=pattern, state_image=state_image)
        )
        own_options = regions.apply_to(options)
        for group, group_options in groups:
            if (
                group_options.search_regions == own_options.search_regions
                and group_options.search_regions_monitor == regions.monitor_index
            ):
                group.append(pattern)
                break
        else:
            groups.append(([pattern], own_options))
    return groups
