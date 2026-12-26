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
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

from qontinui import registry
from qontinui.actions.find import FindAction
from qontinui.actions.find.find_options_builder import (
    CascadeContext,
    build_find_options,
)
from qontinui.configured_search import (
    configured_search_regions,
    monitor_to_search,
    state_image_monitors,
)
from qontinui.exceptions import VisualSearchError
from qontinui.model.element import Image, Pattern
from qontinui.model.search_regions import SearchRegions

if TYPE_CHECKING:
    from qontinui.config.models.search import SearchOptions
    from qontinui.json_executor.config_parser import RecognitionSettings
    from qontinui.json_executor.config_parser import StateImage as ConfigStateImage
    from qontinui.model.state.state_image import StateImage

logger = logging.getLogger(__name__)

SEARCH_TIMEOUT_SECONDS = 30.0
MAX_CONCURRENT_SEARCHES = 15


class PositionUnknownError(VisualSearchError):
    """No state is known to be active, so there is nowhere to navigate from."""


@dataclass(frozen=True)
class ImageSearch:
    """One StateImage to look for, on behalf of the state that owns it."""

    label: str
    patterns: Callable[[], list[Pattern]]
    """Builds the patterns to look for; any one of them being found is enough."""

    state_image: StateImage | None = None

    monitors: list[int] = field(default_factory=list)
    """Monitors configured for the StateImage, if any."""

    image_id: str | None = None
    """Registry ID of the image, whose monitors count if the StateImage has none."""


@dataclass(frozen=True)
class Visibility[StateKey: Hashable]:
    """What the screen showed. A state with nothing to look for is in neither set."""

    found_by: dict[StateKey, str]
    """The states found, each with the label of the search that found it."""

    not_found: set[StateKey]
    undecided: dict[StateKey, list[str]]
    """States not found while something went wrong, and what did. Whether they
    are on screen is unknown."""

    patterns_searched: int

    @property
    def found(self) -> set[StateKey]:
        return set(self.found_by)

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
    monitors = state_image_monitors(
        state_image.id or state_image.name or None, state_image.monitors
    )
    searches = [unregistered_image_search(f"{label} '{i}'") for i in missing]
    owners = registry.resolve_configured_patterns(
        state_image.id or state_image.name or None,
        [image_id for image_id, _ in registered],
        [(p.image_id, p) for p in state_image.patterns],
    )
    # One search per image, so that an unusable one does not hide the others
    for (image_id, image), owner in zip(registered, owners, strict=True):
        similarity = registry.limit_similarity(
            image_id, owner.similarity if owner is not None else None
        )
        if similarity is None and state_image.threshold is not None:
            similarity = max(0.0, min(1.0, state_image.threshold))
        patterns = partial(
            _build_patterns,
            image_id,
            image,
            similarity,
            configured_search_regions(state_image, owner),
            owner_state_name,
        )
        searches.append(
            ImageSearch(
                label=f"{label} ({image_id})",
                patterns=patterns,
                monitors=monitors,
                image_id=image_id,
            )
        )
    return searches


def _build_patterns(
    image_id: str,
    image: Image,
    similarity: float | None,
    search_regions: SearchRegions,
    owner_state_name: str | None,
) -> list[Pattern]:
    metadata = registry.get_image_metadata(image_id) or {}
    name = metadata.get("name") or image_id
    file_path = metadata.get("file_path")
    if file_path:
        pattern = Pattern.from_file(img_path=file_path, name=name)
    else:
        pattern = Pattern.from_image(image, name=name)
    pattern.owner_state_name = owner_state_name
    if similarity is not None:
        pattern = pattern.with_similarity(similarity)
    pattern.search_regions = SearchRegions(search_regions)
    return [pattern]


async def find_visible_states[StateKey: Hashable](
    searches: Mapping[StateKey, Sequence[ImageSearch]],
    *,
    monitor_index: int | None = None,
    search_options: SearchOptions | None = None,
    recognition: RecognitionSettings | None = None,
) -> Visibility[StateKey]:
    """Search the screen for each state's images.

    Each pattern is a find of its own, on its own capture: it has options and a
    time limit of its own, and is skipped once its state was found.

    Args:
        searches: For each state, the StateImages that identify it
        monitor_index: Monitor to capture for an image that is not configured to
            be on one, or None for all monitors
        search_options: Options from an action's config, if any
        recognition: Recognition settings of the configuration being run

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
    found_by: dict[StateKey, str] = {}
    searched: set[StateKey] = set()
    errors: dict[StateKey, list[str]] = {}
    patterns_searched = 0

    def failed(key: StateKey, label: str, cause: str) -> None:
        errors.setdefault(key, []).append(f"{label}: {cause}")

    async def look(key: StateKey, search: ImageSearch, pattern: Pattern) -> None:
        nonlocal patterns_searched
        async with limit:
            if key in found_by:
                return
            patterns_searched += 1
            try:
                options = build_find_options(
                    CascadeContext(
                        search_options=search_options,
                        pattern=pattern,
                        state_image=search.state_image,
                        recognition=recognition,
                        project_config=project_config,
                        monitor_index=monitor_to_search(
                            search.monitors, search.image_id, default=monitor_index
                        ),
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
            found_by.setdefault(key, search.label)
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

    undecided = {key: causes for key, causes in errors.items() if key not in found_by}
    return Visibility(
        found_by=found_by,
        not_found=searched - found_by.keys() - undecided.keys(),
        undecided=undecided,
        patterns_searched=patterns_searched,
    )
