"""The visual search for which states are on screen.

Shared by navigation (``navigation_api``) and the FIND_STATE action. A search
that could not look is not an empty screen: a state that was not found while one
of its searches failed is undecided, and the search raises instead of
reporting it absent.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from qontinui import registry
from qontinui.actions.find import FindAction
from qontinui.actions.find.find_options_builder import (
    CascadeContext,
    build_find_options,
)
from qontinui.exceptions import QontinuiException
from qontinui.model.element import Image, Pattern

if TYPE_CHECKING:
    from qontinui.config.models.search import SearchOptions
    from qontinui.json_executor.config_parser import StateImage as ConfigStateImage
    from qontinui.model.state.state_image import StateImage

logger = logging.getLogger(__name__)

SEARCH_TIMEOUT_SECONDS = 30.0
MAX_CONCURRENT_SEARCHES = 15


class VisualSearchError(QontinuiException):
    """The screen could not be searched, so which states it shows is unknown."""


@dataclass(frozen=True)
class ImageSearch:
    """One StateImage to look for, on behalf of the state that owns it."""

    label: str
    patterns: Callable[[], list[Pattern]]
    """Builds the patterns to look for; any one of them being found is enough."""

    state_image: StateImage | None = None


@dataclass(frozen=True)
class Visibility[StateKey: Hashable]:
    """What the screen showed. A state with nothing to look for is in neither set."""

    found: set[StateKey]
    not_found: set[StateKey]
    patterns_searched: int


def config_image_patterns(state_image: ConfigStateImage) -> list[Pattern]:
    """Build every registered pattern of a config-model StateImage.

    The images are those the config lists for the StateImage plus those
    registered for its ID; an image registered under that ID itself is the
    fallback. Images that are not registered are not searched.
    """
    state_image_id = state_image.id or state_image.name
    image_ids = dict.fromkeys(
        [p.image_id for p in state_image.patterns if p.image_id]
        + (registry.get_state_image_pattern_ids(state_image_id) or [])
    )
    registered: list[tuple[str, Image]] = []
    for image_id in image_ids or [state_image_id]:
        image = registry.get_image(image_id)
        if image is not None:
            registered.append((image_id, image))
    if not registered:
        image = registry.get_image(state_image_id)
        if image is not None:
            registered.append((state_image_id, image))

    patterns = []
    for image_id, image in registered:
        metadata = registry.get_image_metadata(image_id) or {}
        name = metadata.get("name") or image_id
        file_path = metadata.get("file_path")
        if file_path:
            patterns.append(Pattern.from_file(img_path=file_path, name=name))
        else:
            patterns.append(Pattern.from_image(image, name=name))
    return patterns


async def find_visible_states[StateKey: Hashable](
    searches: Mapping[StateKey, Sequence[ImageSearch]],
    *,
    monitor_index: int | None = None,
    search_options: SearchOptions | None = None,
) -> Visibility[StateKey]:
    """Search the screen for each state's images.

    Args:
        searches: For each state, the StateImages that identify it
        monitor_index: Monitor to capture, or None for the default
        search_options: Options from an action's config, if any

    Returns:
        The states found and not found. A state is found if any pattern of any
        of its StateImages is.

    Raises:
        VisualSearchError: A state was not found and one of its searches or
            pattern builds failed, so whether it is visible is unknown.
    """
    try:
        from qontinui.config.settings import QontinuiSettings

        project_config = QontinuiSettings()
    except Exception:
        project_config = None
        logger.debug("Could not load project config, using defaults")

    find_action = FindAction()
    limit = asyncio.Semaphore(MAX_CONCURRENT_SEARCHES)
    found: set[StateKey] = set()
    searched: set[StateKey] = set()
    errors: dict[StateKey, list[str]] = {}
    patterns_searched = 0

    def failed(key: StateKey, label: str, cause: str) -> None:
        errors.setdefault(key, []).append(f"{label}: {cause}")

    async def look(key: StateKey, search: ImageSearch, pattern: Pattern) -> None:
        nonlocal patterns_searched
        async with limit:
            if key in found:
                return
            patterns_searched += 1
            try:
                options = build_find_options(
                    CascadeContext(
                        search_options=search_options,
                        pattern=pattern,
                        state_image=search.state_image,
                        project_config=project_config,
                        monitor_index=monitor_index,
                    )
                )
                result = await asyncio.wait_for(
                    find_action.find(pattern, options), SEARCH_TIMEOUT_SECONDS
                )
            except Exception as e:
                failed(key, search.label, f"{type(e).__name__}: {e}")
                return
        if result.found:
            logger.info(f"Found '{search.label}' on screen")
            found.add(key)
        elif result.debug_data and result.debug_data.get("error"):
            failed(key, search.label, str(result.debug_data["error"]))

    looks = []
    for key, state_searches in searches.items():
        for search in state_searches:
            try:
                patterns = search.patterns()
            except Exception as e:
                failed(
                    key,
                    search.label,
                    f"could not build a pattern: {type(e).__name__}: {e}",
                )
                continue
            for pattern in patterns:
                searched.add(key)
                looks.append(look(key, search, pattern))
    await asyncio.gather(*looks)

    undecided = [cause for key in errors if key not in found for cause in errors[key]]
    if undecided:
        raise VisualSearchError(
            f"Could not tell what is on screen: {'; '.join(undecided)}"
        )
    return Visibility(
        found=found,
        not_found=searched - found,
        patterns_searched=patterns_searched,
    )
