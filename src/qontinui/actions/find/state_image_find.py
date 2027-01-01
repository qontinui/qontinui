"""Find StateImages by any of their images."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from ...configured_search import monitor_to_search
from ...model.element import Pattern
from ...model.state.state_image import StateImage
from .find_action import FindAction
from .find_options import FindOptions
from .find_options_builder import CascadeContext, CascadedRegions
from .find_result import FindResult
from .matches import Matches
from .where_to_search import group_by_place, where_to_search

if TYPE_CHECKING:
    from ...model.search_regions import SearchRegions
    from ...navigation_visibility import ImageSearcher

logger = logging.getLogger(__name__)


async def find_state_images(
    find_action: FindAction,
    state_images: Sequence[StateImage],
    options: FindOptions,
    *,
    instead: SearchRegions | None = None,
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
            one is found. On a capture of all monitors, an image is searched on
            the monitors of its StateImage only, else on those registered with the
            image. They replace only_monitors, which applies to an image on every
            monitor, or without monitors. The search for an image fails, with
            debug_data["error"], if one of its monitors does not exist or none of
            them is captured. On a capture of one monitor (monitor_index) or in an
            image, none of these has an effect: all of it is searched
        instead: Regions to search instead of those of every image, which can be linked
            to StateImages. The regions of the options have precedence

    Returns:
        One result per StateImage, in order. Without find_all it holds the best
        match of those of its images that share the first search regions with a
        match; the monitors that each is on make no difference. Where several of
        its images match the same place the best match is kept. If nothing was
        found and an image could not be searched, debug_data["error"] says why, and
        the reason is logged. limit_reached is set if the search for any image
        stopped at its limit.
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
                _find_state_image(find_action, image, options, searcher, instead)
                for image in state_images
            )
        )
    )


async def _find_state_image(
    find_action: FindAction,
    state_image: StateImage,
    options: FindOptions,
    searcher: ImageSearcher,
    instead: SearchRegions | None,
) -> FindResult:
    patterns, errors = state_image.build_patterns()
    options = replace(options, any_match=True)
    whole_desktop = options.monitor_index is None and options.image is None
    # Each pattern with the monitors to search, and the regions on them
    places: list[tuple[tuple[Pattern, tuple[int, ...]], CascadedRegions | None]] = []
    for pattern, image_id in patterns:
        only: tuple[int, ...] = ()
        if whole_desktop:
            # Only the limit: the caller chose the capture, and with it the
            # coordinates of the matches
            searched = monitor_to_search(state_image.monitors, image_id, default=None)
            only = searched.only
            if not only and searched.capture is not None:
                only = (searched.capture,)
            only = tuple(sorted(only or options.only_monitors))
        regions = None
        if not options.search_regions:
            where = await where_to_search(
                CascadeContext(
                    pattern=pattern,
                    state_image=state_image,
                    monitor_index=options.monitor_index,
                    only_monitors=only,
                ),
                searcher,
                instead=instead,
            )
            errors += where.causes
            if where.regions is None:
                continue
            regions = where.regions
        places.append(((pattern, only), regions))
    results: list[FindResult] = []
    duration_ms = 0.0
    for limited, regions in group_by_place(places):
        group_options = options if regions is None else regions.apply_to(options)
        # One find, so that the best match is the best on any of the monitors
        found = await find_action.find(
            [pattern for pattern, _ in limited],
            replace(
                group_options,
                only_monitors_by_pattern=tuple(only for _, only in limited),
            ),
        )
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
