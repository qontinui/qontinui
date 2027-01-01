"""The visual search for which states are on screen.

Shared by navigation (``navigation_api``) and the FIND_STATE action. Action targets
and the finds of the library use its ImageSearcher to place search regions, and action
targets also to build the options of a find. A search
that could not look is not an empty screen: a state that was not found while one
of its searches failed is undecided, and the search raises instead of
reporting it absent.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import zip_longest
from typing import TYPE_CHECKING, Any

from qontinui import registry
from qontinui.actions.find import FindAction, FindOptions, FindResult
from qontinui.actions.find.find_options_builder import (
    CascadeContext,
    build_find_options,
)
from qontinui.configured_search import (
    ImageSettings,
    SearchedMonitors,
    image_settings,
    monitor_to_search,
)
from qontinui.exceptions import VisualSearchError
from qontinui.find.search_frame import to_bgr
from qontinui.linked_regions import (
    LinkedImages,
    LinkedImageUnknownError,
    PlacedRegions,
    UnplacedRegion,
    captured_areas,
    on_screen,
)
from qontinui.model.element import Image, Pattern, Region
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

    state_image_id: str | None = None
    """Configured ID of the StateImage, if it has one."""

    links: Sequence[str] = ()
    """IDs of the StateImages that the search regions of the image are linked to."""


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
    key = state_image.id or state_image.name or None
    registered, missing = registry.resolve_state_image(
        key, [p.image_id for p in state_image.patterns]
    )
    searches = [unregistered_image_search(f"{label} '{i}'") for i in missing]
    settings = image_settings(
        key, state_image, [image_id for image_id, _ in registered]
    )
    # One search per image, so that an unusable one does not hide the others
    for (image_id, image), configured in zip(registered, settings, strict=True):
        regions = configured.search_regions
        searches.append(
            ImageSearch(
                label=f"{label} ({image_id})",
                patterns=partial(
                    _build_patterns, image, configured, regions, owner_state_name
                ),
                monitors=configured.monitors,
                image_id=image_id,
                state_image_id=state_image.id or None,
                links=regions.linked_images,
            )
        )
    return searches


def runtime_image_searches(label: str, state_image: StateImage) -> list[ImageSearch]:
    """What to search for on behalf of a StateImage that was loaded: one search per
    image, so that an unusable one does not hide the others."""
    from qontinui.model.state.state_image import image_name

    return [
        ImageSearch(
            label=f"{label} ({image_name(image)})",
            patterns=partial(_patterns_of, state_image, image),
            state_image=state_image,
            monitors=state_image.monitors,
            image_id=image_id,
            state_image_id=state_image.config_id,
            links=state_image.regions_of(image).unplaced_links,
        )
        for image, image_id in zip_longest(
            state_image.variations, state_image.image_ids
        )
    ]


def _patterns_of(state_image: StateImage, image: Image | Pattern) -> list[Pattern]:
    return [state_image.to_pattern(image)]


def loaded_image_searches(state_image_id: str) -> list[ImageSearch] | None:
    """What to search for on behalf of a StateImage of the loaded configuration, or
    None if it has none with this ID."""
    state_image = registry.get_state_image(state_image_id)
    if state_image is None:
        return None
    return runtime_image_searches(f"image '{state_image.name}'", state_image)


def _build_patterns(
    image: Image,
    configured: ImageSettings,
    search_regions: SearchRegions,
    owner_state_name: str | None,
) -> list[Pattern]:
    metadata = registry.get_image_metadata(configured.image_id) or {}
    name = metadata.get("name") or configured.image_id
    file_path = metadata.get("file_path")
    if file_path:
        pattern = Pattern.from_file(img_path=file_path, name=name)
    else:
        pattern = Pattern.from_image(image, name=name)
    pattern.owner_state_name = owner_state_name
    if (similarity := configured.similarity) is not None:
        pattern = pattern.with_similarity(similarity)
    pattern.search_regions = SearchRegions(search_regions)
    return [pattern]


class ImageSearcher:
    """Searches for images during one look at the screen, or in one picture.

    Search regions that are linked to a StateImage are placed first, for which that
    StateImage is searched for once, by its own configuration.
    """

    def __init__(
        self,
        searches_of: Callable[[str], list[ImageSearch] | None] = loaded_image_searches,
        *,
        monitor_index: int | None = None,
        recognition: RecognitionSettings | None = None,
        limit: asyncio.Semaphore | None = None,
        picture: Any | None = None,
        find_action: FindAction | None = None,
        linked_images: LinkedImages | None = None,
    ) -> None:
        """Initialize the searcher.

        Args:
            searches_of: Gives what to search for on behalf of a linked StateImage,
                or None if there is no StateImage with the ID
            monitor_index: Monitor to capture for an image that is not configured to
                be on one, or None for all monitors
            recognition: Recognition settings of the configuration being run
            limit: Limits how many searches run at the same time
            picture: Image, PIL image or BGR array to search instead of the screen
            find_action: Performs the finds
            linked_images: Finds linked StateImages, instead of by searches_of
        """
        try:
            from qontinui.config.settings import QontinuiSettings

            self._project_config: QontinuiSettings | None = QontinuiSettings()
        except Exception:
            self._project_config = None
            logger.debug("Could not load project config, using defaults")
        self._searches_of = searches_of
        self._monitor_index = monitor_index
        self._recognition = recognition
        self._limit: AbstractAsyncContextManager[Any] = limit or nullcontext()
        self._picture = picture
        self._find_action = find_action or FindAction()
        self._linked_searches: dict[str, list[ImageSearch] | None] = {}
        self._linked_images = linked_images or LinkedImages(
            self._links_of, self._find_linked
        )

    async def place(
        self,
        search_regions: SearchRegions,
        pattern: Pattern,
        monitor_index: int | None = None,
        only_monitors: tuple[int, ...] = (),
    ) -> PlacedRegions:
        """Find the images that search regions are linked to.

        Args:
            search_regions: Regions, some of them linked to an image
            pattern: What will be searched for in them
            monitor_index: Monitor that will be captured, None for all of them
            only_monitors: Monitors that will be searched on a capture of all of
                them, empty for every one

        Returns:
            The regions without links, and why others are missing
        """

        def areas() -> list[Region] | None:
            if self._picture is None:
                return captured_areas(monitor_index, only_monitors)
            height, width = to_bgr(self._picture).shape[:2]
            return [Region(0, 0, width, height)]

        return await self._linked_images.place(
            search_regions, pattern, areas, in_picture=self._picture is not None
        )

    async def look(
        self,
        search: ImageSearch,
        pattern: Pattern,
        *,
        search_options: SearchOptions | None = None,
        is_wanted: Callable[[], bool] = lambda: True,
    ) -> tuple[FindResult | None, list[UnplacedRegion]]:
        """Search for one pattern in its regions.

        Args:
            search: The search the pattern belongs to
            pattern: Pattern to look for
            search_options: Options from an action's config, whose regions win
            is_wanted: Tells whether the result still matters

        Returns:
            The result, None if it was not searched for, and the regions that were
            left out
        """
        unplaced: list[UnplacedRegion] = []
        if is_wanted():
            # Not while holding a slot, which the search for a linked image needs
            placed = await self.place_regions(
                search, pattern, search_options=search_options
            )
            unplaced = placed.unplaced
            if placed.leave_nothing_to_search:
                return None, unplaced
            pattern.search_regions = placed.regions
        async with self._limit:
            if not is_wanted():
                return None, unplaced
            options = self.options_for(search, pattern, search_options=search_options)
            result = await asyncio.wait_for(
                self._find_action.find(pattern, options), SEARCH_TIMEOUT_SECONDS
            )
        return result, unplaced

    async def place_regions(
        self,
        search: ImageSearch,
        pattern: Pattern,
        *,
        search_options: SearchOptions | None = None,
        are_defined: bool = False,
    ) -> PlacedRegions:
        """Get the regions to search for a pattern, with a place for each.

        Args:
            search: The search the pattern belongs to
            pattern: Pattern to look for
            search_options: Options from an action's config, whose regions win, so
                that those of the pattern need no place
            are_defined: The regions stand for the pattern (useDefinedRegion), which
                is not searched for in them. So they need no room for it

        Returns:
            The regions, and why others are missing. They are as configured, links
            too, if those of the action win
        """
        regions = pattern.search_regions
        if search_options is not None and search_options.search_regions:
            return PlacedRegions(regions)
        if are_defined:
            return await self._linked_images.place(
                regions, pattern, lambda: None, in_picture=self._picture is not None
            )
        if not regions.unplaced_links:
            return PlacedRegions(regions)
        searched = self.monitors_of(search)
        return await self.place(regions, pattern, searched.capture, searched.only)

    def options_for(
        self,
        search: ImageSearch,
        pattern: Pattern,
        *,
        search_options: SearchOptions | None = None,
        find_all: bool | None = None,
    ) -> FindOptions:
        """Build the options of a find for a pattern whose regions have a place.

        Args:
            search: The search the pattern belongs to
            pattern: Pattern to look for
            search_options: Options from an action's config, which win over what is
                configured for the image
            find_all: Whether to find every match. None leaves it to the options
        """
        searched = self.monitors_of(search)
        options = build_find_options(
            CascadeContext(
                search_options=search_options,
                pattern=pattern,
                state_image=search.state_image,
                recognition=self._recognition,
                project_config=self._project_config,
                monitor_index=searched.capture,
                only_monitors=searched.only,
            ),
            explicit_find_all=find_all,
        )
        if self._picture is not None:
            # A picture shows no monitors: the crop applies no limit to it
            options = replace(options, image=self._picture, monitor_index=None)
        return options

    def monitors_of(self, search: ImageSearch) -> SearchedMonitors:
        """Get the monitors that a search looks at."""
        return monitor_to_search(
            search.monitors, search.image_id, default=self._monitor_index
        )

    def _searches_for(self, state_image_id: str) -> list[ImageSearch] | None:
        if state_image_id not in self._linked_searches:
            self._linked_searches[state_image_id] = self._searches_of(state_image_id)
        return self._linked_searches[state_image_id]

    def _links_of(self, state_image_id: str) -> list[str] | None:
        searches = self._searches_for(state_image_id)
        if searches is None:
            return None
        return [image_id for search in searches for image_id in search.links]

    async def _find_linked(self, state_image_id: str) -> Region | None:
        """Find the best match of the first image of a StateImage that is found."""
        causes: list[str] = []
        absent: set[str] = set()
        only_absent = True
        for search in self._searches_for(state_image_id) or []:
            try:
                patterns = search.patterns()
            except Exception as e:
                causes.append(f"{search.label}: {_could_not_build(e)}")
                only_absent = False
                continue
            for pattern in patterns:
                try:
                    result, unplaced = await self.look(search, pattern)
                except Exception as e:
                    causes.append(f"{search.label}: {type(e).__name__}: {e}")
                    only_absent = False
                    continue
                if result is not None and result.best_match is not None:
                    return self._place_of(search, result)
                if error := result and (result.debug_data or {}).get("error"):
                    causes.append(f"{search.label}: {error}")
                    only_absent = False
                for region in unplaced:
                    causes.append(f"{search.label}: {region.cause}")
                    absent |= region.absent
                    only_absent = only_absent and bool(region.absent)
        if causes:
            raise LinkedImageUnknownError(
                f"could not tell whether the image is on screen: {'; '.join(causes)}",
                absent if only_absent else (),
            )
        return None

    def _place_of(self, search: ImageSearch, result: FindResult) -> Region:
        assert result.best_match is not None
        region = result.best_match.get_region()
        if region is None:
            raise LinkedImageUnknownError("found no region")
        if self._picture is not None:
            return region
        return on_screen(region, self.monitors_of(search).capture)


def _could_not_build(error: Exception) -> str:
    return f"could not build a pattern: {type(error).__name__}: {error}"


async def find_visible_states[StateKey: Hashable](
    searches: Mapping[StateKey, Sequence[ImageSearch]],
    *,
    monitor_index: int | None = None,
    search_options: SearchOptions | None = None,
    recognition: RecognitionSettings | None = None,
    linked_searches: Callable[[str], list[ImageSearch] | None] = loaded_image_searches,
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
        linked_searches: Gives what to search for on behalf of a StateImage that a
            search region is linked to, or None if no StateImage has the ID

    Returns:
        The states found, not found and undecided. A state is found if any
        pattern of any of its StateImages is; it is undecided if it was not
        found and one of its searches or pattern builds failed, or a search region
        that is linked to another image has no place. If that is because images
        that identify the same state are not on screen, the state is not found.
    """
    searcher = ImageSearcher(
        linked_searches,
        monitor_index=monitor_index,
        recognition=recognition,
        limit=asyncio.Semaphore(MAX_CONCURRENT_SEARCHES),
    )
    found_by: dict[StateKey, str] = {}
    searched: set[StateKey] = set()
    errors: dict[StateKey, list[str]] = {}
    patterns_searched = 0

    def failed(key: StateKey, label: str, cause: str) -> None:
        errors.setdefault(key, []).append(f"{label}: {cause}")

    async def look(key: StateKey, search: ImageSearch, pattern: Pattern) -> None:
        nonlocal patterns_searched
        try:
            result, unplaced = await searcher.look(
                search,
                pattern,
                search_options=search_options,
                is_wanted=lambda: key not in found_by,
            )
        except Exception as e:
            patterns_searched += 1
            failed(key, search.label, f"{type(e).__name__}: {e}")
            return
        own_images = {s.state_image_id for s in searches[key]}
        for region in unplaced:
            # The images of the state itself were checked, and are not there
            if not region.absent or not region.absent <= own_images:
                failed(key, search.label, region.cause)
        if result is None:
            return
        patterns_searched += 1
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
                failed(key, search.label, _could_not_build(e))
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
