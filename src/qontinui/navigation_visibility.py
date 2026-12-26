"""The visual search for which states are on screen.

Shared by navigation (``navigation_api``) and the FIND_STATE action. A search
that could not look is not an empty screen: a state that was not found while one
of its searches failed is undecided, and the search raises instead of
reporting it absent.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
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


class PositionUnknownError(VisualSearchError):
    """No state is known to be active, so there is nowhere to navigate from."""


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
    undecided: dict[StateKey, list[str]]
    """States not found while something went wrong, and what did. Whether they
    are on screen is unknown."""

    patterns_searched: int

    def require_decided(self, keys: Iterable[StateKey]) -> None:
        """Refuse to go on if it is unknown whether any of these is on screen.

        Raises:
            VisualSearchError: With the causes
        """
        causes = [c for key in keys for c in self.undecided.get(key, [])]
        if causes:
            raise VisualSearchError(
                f"Could not tell what is on screen: {'; '.join(causes)}"
            )


def unregistered_image_search(label: str) -> ImageSearch:
    """A search that cannot look, for an image that was never registered."""

    def patterns() -> list[Pattern]:
        raise LookupError("image is not registered")

    return ImageSearch(label=label, patterns=patterns)


def config_image_searches(
    label: str,
    state_image: ConfigStateImage,
    owner_state_name: str | None = None,
) -> list[ImageSearch]:
    """What to search for on behalf of a config-model StateImage.

    The patterns carry owner_state_name, the name of the state that lists the
    StateImage.
    """
    registered, missing = registry.resolve_state_image(
        state_image.id or state_image.name or None,
        [p.image_id for p in state_image.patterns],
    )
    searches = [unregistered_image_search(f"{label} '{i}'") for i in missing]
    if registered:
        patterns = partial(
            _build_patterns,
            registered,
            registry.resolve_pattern_similarities(
                state_image.id or state_image.name or None,
                registered,
                [(p.image_id, p.similarity) for p in state_image.patterns],
            ),
            state_image.threshold,
            owner_state_name,
        )
        searches.append(ImageSearch(label=label, patterns=patterns))
    return searches


def _build_patterns(
    registered: list[tuple[str, Image]],
    similarities: list[float | None],
    threshold: float,
    owner_state_name: str | None,
) -> list[Pattern]:
    patterns = []
    for (image_id, image), similarity in zip(registered, similarities, strict=True):
        metadata = registry.get_image_metadata(image_id) or {}
        name = metadata.get("name") or image_id
        file_path = metadata.get("file_path")
        if file_path:
            pattern = Pattern.from_file(img_path=file_path, name=name)
        else:
            pattern = Pattern.from_image(image, name=name)
        pattern.owner_state_name = owner_state_name
        patterns.append(
            pattern.with_similarity(threshold if similarity is None else similarity)
        )
    return patterns


async def find_visible_states[StateKey: Hashable](
    searches: Mapping[StateKey, Sequence[ImageSearch]],
    *,
    monitor_index: int | None = None,
    search_options: SearchOptions | None = None,
) -> Visibility[StateKey]:
    """Search the screen for each state's images.

    Each pattern is a find of its own, on its own capture. One find over the
    whole list cannot attribute matches: its batch matcher keys results by
    pattern name, suppresses overlapping matches across templates (of two states
    with a similar image, one would read as absent) and ignores the monitor.

    Args:
        searches: For each state, the StateImages that identify it
        monitor_index: Monitor to capture, or None for the default
        search_options: Options from an action's config, if any

    Returns:
        The states found, not found and undecided. A state is found if any
        pattern of any of its StateImages is; it is undecided if it was not
        found and one of its searches or pattern builds failed.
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

    undecided = {key: causes for key, causes in errors.items() if key not in found}
    return Visibility(
        found=found,
        not_found=searched - found - undecided.keys(),
        undecided=undecided,
        patterns_searched=patterns_searched,
    )
