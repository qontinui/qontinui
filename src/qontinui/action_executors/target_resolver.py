"""Target resolution for vision and mouse actions.

Handles resolving different target types (images, coordinates, regions and the
state-owned variants of them) into ActionResult objects with match locations.

Matches keep the coordinates they were found or configured in. The result says
which space that is: ``in_screen_coordinates`` for absolute screen points,
otherwise relative to ``monitor_index`` (None = the virtual desktop).
TargetResolver.point() and screen_point() give the point on the screen to act on.

# Multi-Monitor Coordinate System
# ===============================
#
# When targeting FIND results on multi-monitor setups, coordinate translation is critical.
#
# ## The Problem
#
# FIND can capture screenshots in two modes:
# 1. Virtual Desktop (monitor_index=None): Captures all monitors combined
# 2. Specific Monitor (monitor_index=N): Captures only that monitor
#
# The coordinate system of match results differs based on capture mode:
# - Virtual desktop capture: Coordinates are relative to (0,0) of combined screenshot
# - Specific monitor capture: Coordinates are relative to (0,0) of that monitor
#
# ## The Solution
#
# screen_point() uses CoordinateService with proper coordinate translation based on
# the coordinate space the ActionResult carries:
#
# - If in_screen_coordinates is set: Use the point as is (configured positions)
# - If monitor_index is None: Use match_to_screen() to add virtual desktop origin
# - If monitor_index is set: Use monitor_to_screen() to add that monitor's offset
#
# ## Example: Virtual Desktop Capture
#
# Monitor layout:
#     Left: (-1920, 702), 1920x1080
#     Primary: (0, 0), 3840x2160
#
# Virtual desktop origin: (-1920, 0)
# FIND captures virtual desktop, finds image at (65, 1372)
# After conversion: match_to_screen(65, 1372) -> ScreenPoint(-1855, 1372)
#
# ## Example: Specific Monitor Capture
#
# FIND captures monitor 1 (primary at 0,0), finds image at (1126, 141)
# After conversion: monitor_to_screen(1126, 141, monitor=1) -> ScreenPoint(1126, 141)
# (No offset needed since primary monitor is at 0,0)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

from .. import registry
from ..actions.action_result import ActionResult, ActionResultBuilder
from ..actions.result_mergers import add_matches
from ..config import (
    AccessibilityTarget,
    CoordinatesTarget,
    ImageTarget,
    LastFindResultTarget,
    RegionTarget,
    SearchOptions,
    SearchStrategy,
    StateImageTarget,
    StateLocationTarget,
    StateRegionTarget,
    StateStringTarget,
    TargetConfig,
    TextTarget,
)
from ..config.models.targets import (
    AllResultsTarget,
    CurrentPositionTarget,
    ResultByImageTarget,
    ResultIndexTarget,
)
from ..configured_search import (
    SearchedMonitors,
    configured_search_regions,
    first_monitor,
    linked_state_images,
    monitor_to_search,
    state_image_monitors,
)
from ..coordinates import CoordinateService, ScreenPoint
from ..exceptions import PermanentSearchError, VisualSearchError
from ..find.filters import NMSFilter
from ..find.match import Match as FindMatch
from ..hal.services.accessibility_session import TreeUnsettledError
from ..linked_regions import (
    LinkedImages,
    UnplacedRegionError,
    captured_areas,
    on_screen,
)
from ..model.element import Location, MatchAdjustmentOptions, Pattern, Position, Region
from ..model.match import Match as ModelMatch
from ..model.match import MatchMetadata
from .accessibility_action import first_element
from .base import TargetNotFoundError
from .search_options import (
    adjustment_of,
    enough_matches,
    matches_to_act_on,
    options_without_effect,
)

if TYPE_CHECKING:
    from ..json_executor.config_parser import Pattern as ConfigPattern
    from ..json_executor.config_parser import State, StateImage

logger = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL_MS = 500

type _PreviousResultTarget = (
    LastFindResultTarget | ResultIndexTarget | AllResultsTarget | ResultByImageTarget
)
_PREVIOUS_RESULT = (
    LastFindResultTarget,
    ResultIndexTarget,
    AllResultsTarget,
    ResultByImageTarget,
)


def _name(target: Any) -> str:
    """Name a target, for a message about its search options."""
    if isinstance(target, TextTarget):
        return f"Text '{target.text}'"
    if isinstance(target, StateStringTarget):
        return f"Strings {target.string_ids}"
    if isinstance(target, StateRegionTarget):
        return f"StateRegion '{target.region_id}'"
    if isinstance(target, StateLocationTarget):
        return f"StateLocation '{target.location_id}'"
    if isinstance(target, ImageTarget | StateImageTarget):
        return f"Images {target.image_ids}"
    return f"FIND of a target of type {target.type}"


def _configured_similarity(
    state_image: StateImage, pattern: ConfigPattern | None, image_id: str
) -> float | None:
    """Get the similarity a StateImage is configured to search an image at.

    Args:
        state_image: Configured StateImage the image belongs to
        pattern: The pattern that names the image, or None if none does
        image_id: ID of the image

    Returns:
        The pattern's similarity, else the StateImage's threshold, limited to
        0-1, or None when the configuration sets neither
    """
    similarity = pattern.similarity if pattern is not None else None
    if similarity is None:
        similarity = state_image.threshold
    return registry.limit_similarity(image_id, similarity)


class _Wait(NamedTuple):
    """How long to look for a target, and how often."""

    timeout: float  # seconds, 0 for a single look
    interval: float  # seconds
    max_attempts: int | None

    @classmethod
    def configured(cls, *sources: SearchOptions | None) -> _Wait:
        """Read the wait from search options.

        Args:
            sources: Search options, the first that sets a field decides it

        Returns:
            The wait. Without a timeout it is a single look, whatever the polling

        Raises:
            ValueError: If a value that is used is out of range
        """

        def first(name: str, lowest: int, values: list[int | None]) -> int | None:
            value = next((v for v in values if v is not None), None)
            if value is not None and value < lowest:
                raise ValueError(f"{name} must be at least {lowest}, not {value}")
            return value

        given = [options for options in sources if options is not None]
        timeout = first("timeout", 0, [options.timeout for options in given])
        if not timeout:
            return cls(timeout=0, interval=0, max_attempts=1)
        polling = [options.polling for options in given if options.polling is not None]
        interval = first("polling.interval", 1, [p.interval for p in polling])
        max_attempts = first(
            "polling.maxAttempts", 1, [p.max_attempts for p in polling]
        )
        return cls(
            timeout=timeout / 1000,
            interval=(interval or DEFAULT_POLL_INTERVAL_MS) / 1000,
            max_attempts=max_attempts,
        )


def _without(target: Any, *names: str) -> Any:
    """Get the target without these search options.

    An accessibility target stays the same object, by which the accessibility session
    tells its action from others. Its minMatches and useDefinedRegion have no effect.
    """
    if isinstance(target, AccessibilityTarget):
        return target
    options = getattr(target, "search_options", None)
    if options is None:
        return target
    options = options.model_copy(update=dict.fromkeys(names))
    return target.model_copy(update={"search_options": options})


def _adjusted(match: FindMatch, adjustment: MatchAdjustmentOptions) -> FindMatch:
    """Get a copy of a match with its region and target adjusted."""
    target = adjustment.apply_to(match.target)
    return replace(match, match_object=replace(match.match_object, target=target))


def _is_searched_for(target: Any) -> bool:
    """Whether the matches of a target were found, and are not a given place."""
    options = getattr(target, "search_options", None)
    if options and options.use_defined_region:
        if isinstance(target, ImageTarget | StateImageTarget):
            return False
    return isinstance(
        target,
        ImageTarget
        | StateImageTarget
        | TextTarget
        | StateStringTarget
        | AccessibilityTarget,
    )


class _SearchedPattern(NamedTuple):
    """A pattern to search for."""

    pattern: Pattern
    searched: SearchedMonitors  # the monitor to capture and those to search on it
    image_id: str  # of the target, which can stand for several patterns


class TargetResolver:
    """Resolves different target types into ActionResult objects.

    Responsibilities:
    - Convert CoordinatesTarget to ActionResult with single match
    - Convert RegionTarget to ActionResult with single match at region center
    - Retrieve cached ActionResult for "Last Find Result"
    - Find ImageTarget images through FindAction
    - Find TextTarget texts and the strings of a StateStringTarget through text_search
    - Tell which point of the screen an action on a target acts on
    """

    def __init__(self, context: Any):
        """Initialize resolver with context.

        Args:
            context: Execution context with last_action_result storage
        """
        self.context = context

    async def resolve(
        self,
        target_config: Any,
        *,
        find_all: bool | None = None,
        wait: bool = False,
        search_options: SearchOptions | None = None,
        vanishing: bool = False,
    ) -> ActionResult | None:
        """Locate a target and record the outcome as the last action result.

        A target that is not found, or whose lookup raises, is recorded as None
        so later actions cannot use a stale result.

        Args:
            target_config: Target configuration
            find_all: Whether an image search returns every match. None leaves it to
                the target's search options
            wait: Whether to wait for the target, instead of looking once
            search_options: The action's own search options, see wait_for()
            vanishing: The caller waits for the target to disappear

        Returns:
            ActionResult with matches or None if not found
        """
        result: ActionResult | None = None
        try:
            if wait:
                result = await self.wait_for(
                    target_config, search_options, find_all=find_all
                )
            else:
                result = await self.locate(
                    target_config, find_all=find_all, vanishing=vanishing
                )
        finally:
            self.context.update_last_action_result(result)
            if not vanishing:
                self.context.note_find(
                    result,
                    isinstance(target_config, AccessibilityTarget)
                    and self.context.accessibility.is_in_page(target_config),
                )
        return result

    async def wait_for(
        self,
        target_config: Any,
        search_options: SearchOptions | None = None,
        *,
        find_all: bool | None = None,
        acts_on_several: bool = False,
    ) -> ActionResult | None:
        """Look for a target until it is found or its configured timeout has passed.

        A target with fewer matches than its minMatches is not found.
        Without a timeout this is a single look. Otherwise the last look starts
        when the timeout has passed, however long the looks before it took,
        unless polling.maxAttempts or the deadline of the run ends the wait
        earlier. A stop ends it without another look. A look that failed counts
        as a miss, since a later one can succeed, unless the search can never succeed.

        Args:
            target_config: Target configuration
            search_options: The action's own search options. Their timeout and
                polling apply where the target does not set them
            find_all: As for locate()
            acts_on_several: The caller acts on as many matches as the target's
                maxMatchesToActOn says

        Returns:
            ActionResult with matches or None if not found

        Raises:
            ValueError: As for locate(), without waiting, or if the timeout or
                the polling is out of range
            PermanentSearchError: Without waiting, if the search can never succeed
            VisualSearchError or TreeUnsettledError: If the last look could not
                tell whether the target is on screen
            ExecutionStoppedException: If a stop ended the wait
            TimeoutError: If the time limit of the run ended it, and the last look
                did not fail
        """
        own_options = getattr(target_config, "search_options", None)
        wait = _Wait.configured(own_options, search_options)
        self._name_ignored(
            target_config,
            own_options or search_options,
            waits=True,
            counts=True,
            finds=True,
            acts_on_several=acts_on_several,
        )
        if not wait.timeout:
            return await self._look(target_config, find_all)

        time = self.context.time
        start = time.now()
        looks = 0
        reported: set[str] = set()
        while True:
            failure: VisualSearchError | TreeUnsettledError | None = None
            # A look shows the screen as it was when the look started
            waited = (time.now() - start).total_seconds()
            try:
                result = await self._look(target_config, find_all)
                if result is not None:
                    return result
            except PermanentSearchError:
                raise
            except (VisualSearchError, TreeUnsettledError) as error:
                failure = error
                if str(error) not in reported:
                    reported.add(str(error))
                    logger.warning(f"A look for the target failed: {error}")
            looks += 1

            is_over = waited >= wait.timeout or looks == wait.max_attempts
            halted = self.context.halt_reason()
            if is_over or halted:
                logger.debug(f"Target not found in {looks} looks")
                self.context.waited_in_vain = True
                if failure is not None:
                    raise failure
                if halted:
                    raise halted
                return None
            left = wait.timeout - (time.now() - start).total_seconds()
            if left > 0:
                pause = min(wait.interval, left)
                self.context.wait(self.context.within_time_limit(pause))

    async def look_once(self, target_config: Any) -> ActionResult | None:
        """Look at the screen a single time, for as many matches as the target needs.

        The timeout, the polling and useDefinedRegion of the target have no effect. The
        last action result does not change.

        Args:
            target_config: Target configuration

        Returns:
            ActionResult with matches, or None if not found

        Raises:
            ValueError: As for locate()
            VisualSearchError or TreeUnsettledError: If it is unknown whether the target
                is on screen
        """
        options = getattr(target_config, "search_options", None)
        self._name_ignored(target_config, options, waits=False, counts=True)
        return await self._look(_without(target_config, "use_defined_region"), None)

    async def locate(
        self,
        target_config: Any,
        *,
        find_all: bool | None = None,
        vanishing: bool = False,
    ) -> ActionResult | None:
        """Look for a target once, without changing the last action result.

        None means the target is not on screen, which VANISH reads as success.
        So minMatches has no effect here: one match is enough. Nor has
        useDefinedRegion, which does not look at the screen. A target that cannot be
        looked for raises instead. The maxMatches of its search options limits the
        matches of an image or text to the first, which are the best.

        Args:
            target_config: Target configuration
            find_all: Whether an image search returns every match. None leaves it to
                the target's search options
            vanishing: The caller waits for the target to disappear

        Returns:
            ActionResult with matches or None if not found

        Raises:
            ValueError: If the target type is not supported, the target is not
                registered or configured, a registered region has no area, there is no last
                find result, or a text uses a variable that has no value
            VisualSearchError: If no image was found and one could not be searched for,
                or the screen could not be read for a text
        """
        search_options = getattr(target_config, "search_options", None)
        self._name_ignored(target_config, search_options, waits=False)
        return await self._look(
            _without(target_config, "min_matches", "use_defined_region"),
            find_all,
            vanishing=vanishing,
        )

    async def point(self, target: TargetConfig | None) -> tuple[int, int] | None:
        """Get the screen point that an action on a target acts on.

        The last action result does not change.

        Args:
            target: Target configuration. The previous-result targets name a match of
                the last action result. Any other is looked for as wait_for() does

        Returns:
            The point, or None where the mouse is to stay (no target, or
            currentPosition) and if the target was not found, which is logged

        Raises:
            As wait_for() and screen_point()
        """
        if target is None or isinstance(target, CurrentPositionTarget):
            return None
        found: ActionResult | None
        if isinstance(target, _PREVIOUS_RESULT):
            found = self.context.last_action_result
            match = self._previous_match(target, found)
        else:
            found = await self.wait_for(target)
            match = found.matches[0] if found and found.matches else None
            if match is None:
                logger.error(f"{target.type} target was not found")
        if found is None or match is None:
            return None
        place = await self.screen_point(found, match)
        return (place.x, place.y)

    @staticmethod
    def _previous_match(
        target: _PreviousResultTarget, last: ActionResult | None
    ) -> FindMatch | None:
        """Pick the match of the last action result that a target names, or log why
        there is none."""
        name = type(target).__name__
        if last is None and isinstance(target, ResultIndexTarget | ResultByImageTarget):
            logger.error(f"{name} requested but no last_action_result available")
            return None
        if last is None or not last.matches:
            logger.error(f"{name} requested but no matches in last_action_result")
            return None
        matches = last.matches
        if isinstance(target, ResultIndexTarget):
            if 0 <= target.index < len(matches):
                return matches[target.index]
            logger.error(
                f"{name} index {target.index} out of bounds "
                f"(available: 0-{len(matches) - 1})"
            )
            return None
        if isinstance(target, ResultByImageTarget):
            for match in matches:
                metadata = getattr(match.match_object, "metadata", None)
                if getattr(metadata, "source_image_id", None) == target.image_id:
                    return match
            logger.error(
                f"{name}: no match found with source_image_id='{target.image_id}'"
            )
            return None
        if isinstance(target, AllResultsTarget):
            logger.warning(
                f"{name} not supported for single-location actions, using first match: "
                f"({matches[0].x}, {matches[0].y})"
            )
        return matches[0]

    async def screen_point(
        self, result: ActionResult, match: FindMatch
    ) -> ScreenPoint:
        """Convert a match to absolute screen coordinates.

        The coordinate space belongs to the result the match came from:
        - in_screen_coordinates: the match is already an absolute screen point
        - monitor_index set: the match is relative to that monitor
        - otherwise: the match is relative to the virtual desktop

        An accessibility element is where it is now, when its capture can tell.

        Args:
            result: ActionResult that holds the match
            match: Match to convert

        Returns:
            ScreenPoint with absolute screen coordinates

        Raises:
            ValueError: If the result names a monitor that does not exist
            RuntimeError: If the match is an element in a browser page, on no
                monitor, gone, or covered by another window
        """
        point = result.to_screen(match)
        element = first_element(replace(result, matches=(match,)))
        if element is None or not result.in_screen_coordinates:
            logger.debug(
                f"Translated ({match.x}, {match.y}) with "
                f"monitor_index={result.monitor_index} to screen {point}"
            )
            return point
        # The mouse would stop at the edge of the desktop and click there
        monitor_at = CoordinateService.get_instance().get_monitor_at_point
        if monitor_at(point.x, point.y) is not None:
            if self.context.accessibility is not None:
                now = await self.context.accessibility.point(element)
                if now is not None:
                    point = ScreenPoint(*now)
        if monitor_at(point.x, point.y) is None:
            raise RuntimeError(
                f"The element at ({point.x}, {point.y}) is on no monitor; "
                "its window may be minimized"
            )
        return point

    async def element_result(self, target: TargetConfig | None) -> ActionResult | None:
        """Get the result whose first match is the accessibility element meant.

        Args:
            target: Target configuration; None means the element last found or
                clicked, until the mouse goes elsewhere

        Returns:
            The result, or None when the target names no accessibility element

        Raises:
            TargetNotFoundError: If an accessibility target is not on screen
        """
        if isinstance(target, AccessibilityTarget):
            located = await self.wait_for(target)
            if located is None:
                raise TargetNotFoundError(target)
            return located
        index = 0
        last: ActionResult | None = self.context.last_action_result
        if target is None:
            last = self.context.pointed_at
        elif isinstance(target, ResultIndexTarget):
            index = target.index
        elif target.type not in ("lastFindResult", "allResults"):
            return None
        if last is None or not 0 <= index < len(last.matches):
            return None
        meant = replace(last, matches=(last.matches[index],)) if index else last
        return meant if first_element(meant) is not None else None

    async def several_results(
        self, target: TargetConfig | None
    ) -> list[ActionResult] | None:
        """Look for a target of which the action is to act on several matches.

        Args:
            target: Target configuration

        Returns:
            A result for each match to act on, the best first, or None if the action
            acts on one match only

        Raises:
            TargetNotFoundError: If the target was not found
            ValueError: If more matches are to be acted on than a search returns, and
                there are more
        """
        options = getattr(target, "search_options", None)
        limit = matches_to_act_on(options)
        if target is None or options is None or limit == 1:
            return None
        found = await self.wait_for(
            target, find_all=True, acts_on_several=True
        )
        if found is None:
            raise TargetNotFoundError(target)
        count = len(found.matches)
        most = options.max_matches
        if (
            (limit is None or limit > count)
            and found.limit_reached
            and (not most or most > count)
        ):
            raise ValueError(
                f"the target has more than the {count} matches that a search returns; "
                f"raise its similarity or limit maxMatchesToActOn to {count}"
            )
        return [replace(found, matches=(match,)) for match in found.matches[:limit]]

    def _name_ignored(
        self,
        target: Any,
        options: SearchOptions | None,
        *,
        waits: bool,
        counts: bool = False,
        finds: bool = False,
        acts_on_several: bool = False,
    ) -> None:
        """Warn once of the search options that have no effect on this target."""
        if isinstance(target, TextTarget | StateStringTarget):
            kind = "text"
        elif isinstance(target, ImageTarget | StateImageTarget):
            kind = "image"
        elif isinstance(target, AccessibilityTarget) and target.search_options:
            kind = "element"
        else:
            kind = "place"
            # The image that it is linked to is waited for, and so is an element
            waits &= isinstance(
                target, StateRegionTarget | StateLocationTarget | AccessibilityTarget
            )
        if ignored := options_without_effect(
            options,
            kind,
            waits=waits,
            counts=counts,
            finds=finds,
            acts_on_several=acts_on_several,
        ):
            self.context.warn_once(f"{_name(target)}: {ignored}")

    async def _look(
        self, target_config: Any, find_all: bool | None, *, vanishing: bool = False
    ) -> ActionResult | None:
        """Look for a target as locate() does, without a word about its options.

        Fewer matches than minMatches are none. The matches of an image or text are
        adjusted as its search options say.
        """
        search_options = getattr(target_config, "search_options", None)
        adjustment = None
        if not isinstance(target_config, AccessibilityTarget):
            adjustment = adjustment_of(search_options)
        try:
            result = await self._locate_all(target_config, find_all, vanishing)
        except PermanentSearchError:
            self.context.search_failed_for_good = True
            raise
        limit = search_options.max_matches if search_options else None
        if result is not None and limit and len(result.matches) > limit:
            result = replace(result, matches=result.matches[:limit], limit_reached=True)
        if result is not None and not vanishing and _is_searched_for(target_config):
            self.context.matches_found += len(result.matches)
        if result is None or adjustment is None:
            return result
        return replace(
            result, matches=tuple(_adjusted(m, adjustment) for m in result.matches)
        )

    async def _locate_all(
        self, target_config: Any, find_all: bool | None, vanishing: bool
    ) -> ActionResult | None:
        """Locate a target as locate() does, without the limit of maxMatches."""
        logger.debug(f"locate() called with target_config type: {type(target_config)}")
        logger.debug(f"  target_config value: {target_config}")

        if isinstance(target_config, ImageTarget):
            logger.debug("  Routing to _resolve_image_target()")
            return await self._resolve_image_target(target_config, find_all=find_all)
        elif isinstance(target_config, CoordinatesTarget):
            logger.debug("  Routing to _resolve_coordinates_target()")
            return self._resolve_coordinates_target(target_config)
        elif isinstance(target_config, RegionTarget):
            logger.debug("  Routing to _resolve_region_target()")
            return self._resolve_region_target(target_config)
        elif isinstance(target_config, LastFindResultTarget):
            logger.debug("  Routing to _resolve_last_find_result()")
            return self._resolve_last_find_result()
        elif isinstance(target_config, StateRegionTarget):
            logger.debug("  Routing to _resolve_state_region_target()")
            return await self._resolve_state_region_target(
                target_config, find_all=find_all
            )
        elif isinstance(target_config, StateLocationTarget):
            logger.debug("  Routing to _resolve_state_location_target()")
            return await self._resolve_state_location_target(
                target_config, find_all=find_all
            )
        elif isinstance(target_config, StateImageTarget):
            logger.debug("  Routing to _resolve_state_image_target()")
            return await self._resolve_state_image_target(
                target_config, find_all=find_all
            )
        elif isinstance(target_config, TextTarget):
            from .text_search import locate_text

            return await locate_text(
                target_config,
                getattr(self.context, "monitor_index", None),
                self._variables(),
            )
        elif isinstance(target_config, StateStringTarget):
            from .text_search import locate_state_strings

            return await locate_state_strings(
                target_config,
                self._config_map("state_map"),
                getattr(self.context, "monitor_index", None),
                self._variables(),
            )
        elif isinstance(target_config, AccessibilityTarget):
            return await self._resolve_accessibility_target(target_config, vanishing)
        else:
            raise ValueError(f"Unsupported target type: {type(target_config)}")

    async def _resolve_accessibility_target(
        self, target: AccessibilityTarget, vanishing: bool
    ) -> ActionResult | None:
        """Resolve AccessibilityTarget to one match per element.

        Args:
            target: AccessibilityTarget with the ref, role or name to look for
            vanishing: The caller waits for the element to disappear

        Returns:
            ActionResult whose matches carry the element they stand for, or None
        """
        found = await self.context.accessibility.find(target, vanishing=vanishing)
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

    async def _resolve_image_target(
        self,
        target: ImageTarget,
        owner_state_name: str | None = None,
        find_all: bool | None = None,
        linked_images: LinkedImages | None = None,
    ) -> ActionResult | None:
        """Resolve ImageTarget with full options cascade.

        Uses the builder pattern to properly cascade all options from:
        1. SearchOptions (JSON config)
        2. The pattern's own similarity, else its StateImage's threshold
        3. Recognition settings of the configuration
        4. Project config
        5. Library defaults

        Args:
            target: ImageTarget with image_ids and search options
            owner_state_name: Name of the state the images identify, if any
            find_all: Whether an image search returns every match. None leaves it to
                the target's search options
            linked_images: Finds the images that search regions are linked to, if this
                is part of a search that has begun to look for them

        Returns:
            ActionResult with found matches, by the strategy of the search options: those
            of the first pattern that is found, of the one with the best match (BEST),
            every match of every pattern (ALL) or the best of each (EACH). Matches of
            several patterns at the same place count once, the best of them.
            None if there are fewer than minMatches. With useDefinedRegion nothing is
            searched for, and every search region of a pattern is a match of it

        Raises:
            ValueError: If no image has a file to search for
            VisualSearchError: If the target was not found and an image could not be
                searched for, so whether the target is on screen is unknown. An
                UnplacedRegionError if that was in a region linked to another image
            PermanentSearchError: With useDefinedRegion, if no image has a region
        """
        logger.debug("_resolve_image_target() called")

        from ..actions.find import FindAction
        from ..actions.find.find_options_builder import (
            CascadeContext,
            build_find_options,
        )
        from ..config.settings import QontinuiSettings

        image_ids = target.image_ids
        logger.debug(f"  image_ids: {image_ids}")
        logger.debug(f"  target.search_options: {target.search_options}")

        # Get project config for cascade
        try:
            project_config = QontinuiSettings()
        except Exception:
            project_config = None
            logger.debug("  Could not load project config, using defaults")

        recognition = getattr(
            getattr(self.context, "config", None), "recognition_settings", None
        )

        search_options = target.search_options
        strategy = search_options and search_options.strategy or SearchStrategy.FIRST
        if strategy == SearchStrategy.ALL:
            find_all = True
        elif strategy == SearchStrategy.EACH:
            find_all = False
        elif (
            find_all is None
            and search_options
            and (search_options.min_matches or 0) > 1
        ):
            find_all = True

        patterns, errors = self._load_patterns(image_ids, owner_state_name)
        if not patterns:
            raise ValueError(f"No image file to search for in {image_ids}")

        logger.debug(f"  Strategy {strategy} with {len(patterns)} patterns")
        action = FindAction()
        found: list[ActionResult] = []
        unplaced = False
        linked_images = linked_images or self._linked_images()
        own_regions = search_options is not None and search_options.search_regions
        defined = search_options is not None and search_options.use_defined_region
        if defined and not own_regions:
            without = [p.name for p, _, _ in patterns if p.search_regions.is_empty()]
            errors += [f"image '{name}': it has no region" for name in without]
            patterns = [p for p in patterns if not p.pattern.search_regions.is_empty()]
            if not patterns:
                raise PermanentSearchError(
                    f"No defined region to use for {image_ids}: {'; '.join(errors)}"
                )
        for pattern, searched, image_id in patterns:
            monitor = searched.capture
            if (pattern.search_regions.unplaced_links or defined) and not own_regions:
                placed = await linked_images.place(
                    pattern.search_regions,
                    pattern,
                    (lambda: None)
                    if defined
                    else partial(captured_areas, monitor, searched.only),
                )
                unplaced = unplaced or bool(placed.unplaced)
                errors += [f"image '{pattern.name}': {c}" for c in placed.causes]
                if placed.regions.is_empty():
                    continue
                pattern.search_regions = placed.regions
            ctx = CascadeContext(
                search_options=search_options,
                pattern=pattern,
                state_image=None,  # Not available in this context
                recognition=recognition,
                project_config=project_config,
                monitor_index=monitor,
                only_monitors=searched.only,
            )
            options = build_find_options(ctx, explicit_find_all=find_all)
            logger.debug(
                f"    Searching for '{pattern.name}' with similarity={options.similarity}, monitor={options.monitor_index}"
            )
            if defined:
                space = options.search_regions_monitor
                if space is None and not options.search_regions_are_absolute:
                    space = monitor
                found.append(
                    self._as_matches(
                        options.search_regions[: None if options.find_all else 1],
                        space,
                        pattern,
                        image_id,
                    )
                )
                if strategy == SearchStrategy.FIRST and enough_matches(
                    found[-1].matches, search_options
                ):
                    break
                continue
            find_result = await action.find(pattern, options)
            if not (find_result.found and find_result.matches):
                if cause := (find_result.debug_data or {}).get("error"):
                    errors.append(f"image '{pattern.name}': {cause}")
                continue

            # The monitor tells which system the coordinates are in
            builder = (
                ActionResultBuilder()
                .with_success(True)
                .with_monitor_index(monitor)
                .with_limit_reached(find_result.limit_reached)
            )
            for match_obj in find_result.matches:
                match_obj.search_image = pattern.image
                # Required by FindMatch
                if not hasattr(match_obj, "metadata"):
                    match_obj.metadata = MatchMetadata()
                match_obj.metadata.source_image_id = image_id
                builder.add_match(FindMatch(match_object=match_obj))
            found.append(builder.build())
            if strategy == SearchStrategy.FIRST and enough_matches(
                found[-1].matches, search_options
            ):
                break

        together = strategy in (SearchStrategy.ALL, SearchStrategy.EACH)
        candidates = [
            result
            for result in ([self._merged(found)] if together and found else found)
            if enough_matches(result.matches, search_options)
        ]
        if candidates:
            if together and errors:
                logger.warning(
                    f"Not all of {image_ids} could be searched for: {'; '.join(errors)}"
                )
            # Only BEST can have several candidates
            return max(candidates, key=lambda result: result.matches[0].score)
        if errors:
            error_type = UnplacedRegionError if unplaced else VisualSearchError
            raise error_type(
                f"Could not tell whether {image_ids} is on screen: {'; '.join(errors)}"
            )
        logger.debug("  No match, or fewer than minMatches")
        return None

    @staticmethod
    def _as_matches(
        regions: list[Region], monitor: int | None, pattern: Pattern, image_id: str
    ) -> ActionResult:
        """Get a match for each region, without a search.

        Args:
            regions: Defined regions of the pattern
            monitor: Monitor they are relative to, None if they are absolute
            pattern: What the matches stand for
            image_id: ID of the image in the target
        """
        builder = ActionResultBuilder().with_success(True).with_screen_coordinates()
        for region in regions:
            place = region if monitor is None else on_screen(region, monitor)
            match = ModelMatch.from_region(place)
            match.score = 1.0
            match.name = pattern.name
            match.search_image = pattern.image
            match.metadata.source_image_id = image_id
            builder.add_match(FindMatch(match_object=match, in_screen_coordinates=True))
        return builder.build()

    def _linked_images(self) -> LinkedImages:
        """Get what finds the images that search regions are linked to, for one look."""

        def links_of(image_id: str) -> list[str] | None:
            configured = self._configured_state_image(image_id)
            return None if configured is None else linked_state_images(configured)

        async def find(image_id: str) -> Region | None:
            found = await self._find_linked_image(image_id, False, linked_images)
            if found is None:
                return None
            region = found.matches[0].region
            if region is None:
                raise VisualSearchError("found no region")
            return on_screen(region, found.monitor_index)

        linked_images = LinkedImages(links_of, find)
        return linked_images

    async def _find_linked_image(
        self,
        image_id: str,
        find_all: bool | None,
        linked_images: LinkedImages | None = None,
    ) -> ActionResult | None:
        """Find an image that something is linked to, by its own configuration."""
        state, _ = self._state_and_image(image_id)
        return await self._resolve_image_target(
            ImageTarget(image_ids=[image_id]),
            owner_state_name=state.name if state else None,
            find_all=find_all,
            linked_images=linked_images,
        )

    @staticmethod
    def _merged(results: list[ActionResult]) -> ActionResult:
        """Put the matches of several patterns into one result, the best first."""
        if len(results) == 1:
            return results[0]
        builder = ActionResultBuilder().with_success(True)
        add_matches(builder, *results)
        merged = builder.build()
        return replace(
            merged,
            matches=tuple(NMSFilter().filter(list(merged.matches))),
            # As those of several monitors are
            in_screen_coordinates=merged.matches[0].in_screen_coordinates,
        )

    def _load_patterns(
        self, image_ids: list[str], owner_state_name: str | None
    ) -> tuple[list[_SearchedPattern], list[str]]:
        """Load the patterns to search for, in the order they are configured.

        A StateImage ID stands for all patterns of that StateImage, each at the
        similarity, in the regions and on the monitor configured for it. Images
        come from the registry, else from the configuration, since not every
        executor registers them.

        Args:
            image_ids: Image or StateImage IDs of the target
            owner_state_name: Name of the state the images identify, if any

        Returns:
            Each pattern with the monitor to search it on: that of its StateImage,
            else of the image, else of the context.
            And why each of the other images cannot be searched for
        """
        image_map = self._config_map("image_map")
        patterns: list[_SearchedPattern] = []
        errors: list[str] = []

        for image_id in image_ids:
            configured = self._configured_state_image(image_id)
            pattern_ids = registry.get_state_image_pattern_ids(image_id) or [
                p.image_id
                for p in (configured.patterns if configured else [])
                if p.image_id
            ]
            monitors = state_image_monitors(
                image_id, configured.monitors if configured else None
            )

            searched_ids = list(dict.fromkeys(pattern_ids or [image_id]))
            owners = registry.resolve_configured_patterns(
                image_id,
                searched_ids,
                [(p.image_id, p) for p in configured.patterns] if configured else [],
            )
            for pattern_id, owner in zip(searched_ids, owners, strict=True):
                metadata = registry.get_image_metadata(pattern_id) or {}
                asset = image_map.get(pattern_id)
                file_path = metadata.get("file_path") or getattr(
                    asset, "file_path", None
                )
                if not file_path:
                    logger.warning(f"No image file for '{pattern_id}', skipping it")
                    errors.append(f"image '{pattern_id}': no image file")
                    continue
                searched = monitor_to_search(
                    monitors,
                    pattern_id,
                    default=getattr(self.context, "monitor_index", None),
                )

                name = metadata.get("name") or getattr(asset, "name", None)
                pattern = Pattern.from_file(
                    img_path=str(file_path), name=name or pattern_id
                )
                pattern.owner_state_name = owner_state_name
                if configured is not None:
                    pattern.similarity = _configured_similarity(
                        configured, owner, pattern_id
                    )
                    pattern.search_regions = configured_search_regions(
                        configured, owner
                    )
                patterns.append(_SearchedPattern(pattern, searched, image_id))

        return patterns, errors

    def _variables(self) -> dict[str, Any]:
        """Get the values of the variables as they are now."""
        variables = getattr(self.context, "variable_context", None)
        return variables.get_all_variables() if variables is not None else {}

    def _config_map(self, name: str) -> dict[str, Any]:
        """Get a lookup map of the configuration, empty if there is none."""
        config = getattr(self.context, "config", None)
        return getattr(config, name, None) or {}

    def _configured_state_image(self, state_image_id: str) -> StateImage | None:
        """Get a StateImage from the configured states, if it is one."""
        return self._state_and_image(state_image_id)[1]

    def _state_and_image(
        self, state_image_id: str
    ) -> tuple[State | None, StateImage | None]:
        """Get a configured StateImage and the state it identifies, if it is one."""
        for state in self._config_map("state_map").values():
            for state_image in state.identifying_images:
                if state_image.id == state_image_id:
                    return state, state_image
        return None, None

    def _resolve_coordinates_target(self, target: CoordinatesTarget) -> ActionResult:
        """Resolve CoordinatesTarget to ActionResult with single match.

        Args:
            target: CoordinatesTarget with x, y coordinates

        Returns:
            ActionResult with single match at coordinates
        """
        coords = target.coordinates
        logger.debug(f"Resolving CoordinatesTarget: ({coords.x}, {coords.y})")

        # Create match at exact coordinates
        # Set Location x/y to match the coordinates (center of 1x1 region)
        model_match = ModelMatch(
            score=1.0,
            target=Location(
                x=coords.x,
                y=coords.y,
                region=Region(x=coords.x, y=coords.y, width=1, height=1),
            ),
        )
        find_match = FindMatch(match_object=model_match)

        return (
            ActionResultBuilder()
            .with_success(True)
            .with_screen_coordinates()
            .add_match(find_match)
            .build()
        )

    def _resolve_region_target(self, target: RegionTarget) -> ActionResult:
        """Resolve RegionTarget to ActionResult with match at region center.

        Args:
            target: RegionTarget with region bounds

        Returns:
            ActionResult with single match at region center
        """
        region = target.region
        center_x = region.x + region.width // 2
        center_y = region.y + region.height // 2

        logger.debug(f"Resolving RegionTarget: center=({center_x}, {center_y})")

        # Create match for full region with target at center
        model_match = ModelMatch(
            score=1.0,
            target=Location(
                x=center_x,
                y=center_y,
                region=Region(
                    x=region.x, y=region.y, width=region.width, height=region.height
                ),
            ),
        )
        find_match = FindMatch(match_object=model_match)

        return (
            ActionResultBuilder()
            .with_success(True)
            .with_screen_coordinates()
            .add_match(find_match)
            .build()
        )

    def _resolve_last_find_result(self) -> ActionResult:
        """Retrieve cached ActionResult from previous FIND action.

        Returns:
            Cached ActionResult

        Raises:
            ValueError: If there is no previous result
        """
        if self.context.last_action_result:
            logger.debug("Resolving Last Find Result from context")
            return self.context.last_action_result  # type: ignore[no-any-return]
        else:
            raise ValueError("Last Find Result requested but there is none")

    def _configured_position_result(
        self, find_match: FindMatch, monitors: list[int] | None
    ) -> ActionResult:
        """Build the result for a position taken from the configuration.

        Args:
            find_match: Match in the coordinates the position is configured in
            monitors: Monitors the position is configured for, if any

        Returns:
            ActionResult carrying the coordinate space of the match
        """
        builder = ActionResultBuilder().with_success(True).add_match(find_match)
        monitor = first_monitor(monitors)
        if monitor is None:
            builder.with_screen_coordinates()
        else:
            builder.with_monitor_index(monitor)
        return builder.build()

    async def _resolve_linked(
        self,
        item: str,
        data: dict[str, Any],
        place_in: Callable[[Region], Location],
        find_all: bool | None,
    ) -> ActionResult | None:
        """Resolve a region or location that is linked to an image.

        Args:
            item: What is linked to the image, for the error
            data: Registered region or location
            place_in: Tells where it is, with its region, for a region of the image
            find_all: Whether to return it in every match of the image, or in the best

        Returns:
            ActionResult carrying the coordinate space of the image, or None if the
            image is not on screen

        Raises:
            ValueError: If there is no image file to search for, or the image was
                found without a region
            VisualSearchError: If the image could not be searched for
        """
        image_id = data["reference_image_id"]
        try:
            found = await self._find_linked_image(image_id, find_all)
        except ValueError as e:
            raise ValueError(f"{item} is linked to image '{image_id}': {e}") from e
        if found is None:
            return None
        builder = (
            ActionResultBuilder()
            .with_success(True)
            .with_monitor_index(found.monitor_index)
            .with_limit_reached(found.limit_reached)
        )
        for match in found.matches:
            if match.region is None:
                raise ValueError(
                    f"{item} is linked to image '{image_id}': found no region"
                )
            place = place_in(match.region)
            builder.add_match(
                FindMatch(match_object=ModelMatch(score=match.score, target=place))
            )
        return builder.build()

    async def _resolve_state_region_target(
        self, target: StateRegionTarget, find_all: bool | None = None
    ) -> ActionResult | None:
        """Resolve StateRegionTarget by looking up region from registry.

        A region linked to an image is the rectangle the image is found at, moved
        by the region's offsets. Any other region keeps its configured coordinates:
        relative to its first configured monitor, or absolute when it has none.

        Args:
            target: StateRegionTarget with region_id
            find_all: Whether to return a linked region in every match of its image

        Returns:
            ActionResult with single match at region center, or at the position
            configured in a linked region. None if the linked image is not on screen

        Raises:
            ValueError: If the region is not registered, its linked image has no
                file to search for, or an unlinked region has no area
            VisualSearchError: If the linked image could not be searched for
        """
        from qontinui import registry

        region_id = target.region_id
        logger.debug(f"Resolving StateRegionTarget: {region_id}")

        # Look up region from registry
        region_data = registry.get_region(region_id)
        if region_data is None:
            raise ValueError(f"StateRegion '{region_id}' not found in registry")

        if region_data["reference_image_id"] and not region_data["fixed"]:

            def region_in(image: Region) -> Location:
                linked = Region(
                    x=image.x + region_data["offset_x"],
                    y=image.y + region_data["offset_y"],
                    width=image.width,
                    height=image.height,
                )
                point = Location(
                    region=linked, position=region_data["position"] or Position()
                ).get_final_location()
                return Location(x=point.x, y=point.y, region=linked)

            return await self._resolve_linked(
                f"StateRegion '{region_id}'", region_data, region_in, find_all
            )

        x = region_data["x"]
        y = region_data["y"]
        width = region_data["width"]
        height = region_data["height"]
        monitors = region_data.get("monitors")

        if width <= 0 or height <= 0:
            raise ValueError(
                f"StateRegion '{region_id}' has no area ({width}x{height})"
            )

        # Calculate center
        center_x = x + width // 2
        center_y = y + height // 2

        logger.debug(
            f"StateRegion '{region_id}': center=({center_x}, {center_y}), monitors={monitors}"
        )

        # Create match for full region with target at center
        model_match = ModelMatch(
            score=1.0,
            target=Location(
                x=center_x,
                y=center_y,
                region=Region(x=x, y=y, width=width, height=height),
            ),
        )
        find_match = FindMatch(match_object=model_match)

        return self._configured_position_result(find_match, monitors)

    async def _resolve_state_location_target(
        self, target: StateLocationTarget, find_all: bool | None = None
    ) -> ActionResult | None:
        """Resolve StateLocationTarget by looking up location from registry.

        A location linked to an image is its position on the found image, plus its
        offsets. Any other location keeps its configured coordinates: relative to
        its first configured monitor, or absolute when it has none.

        Args:
            target: StateLocationTarget with location_id
            find_all: Whether to return a linked location in every match of its image

        Returns:
            ActionResult with single match at location, or None if the linked image
            is not on screen

        Raises:
            ValueError: If the location is not registered or its linked image has
                no file to search for
            VisualSearchError: If the linked image could not be searched for
        """
        from qontinui import registry

        location_id = target.location_id
        logger.debug(f"Resolving StateLocationTarget: {location_id}")

        # Look up location from registry
        location_data = registry.get_location(location_id)
        if location_data is None:
            raise ValueError(f"StateLocation '{location_id}' not found in registry")

        if location_data["reference_image_id"] and not location_data["fixed"]:

            def location_in(image: Region) -> Location:
                point = Location(
                    region=image,
                    position=location_data["position"] or Position(),
                    offset_x=location_data["offset_x"],
                    offset_y=location_data["offset_y"],
                ).get_final_location()
                region = Region(x=point.x, y=point.y, width=1, height=1)
                return Location(x=point.x, y=point.y, region=region)

            return await self._resolve_linked(
                f"StateLocation '{location_id}'", location_data, location_in, find_all
            )

        x = location_data["x"]
        y = location_data["y"]
        monitors = location_data.get("monitors")

        logger.debug(f"StateLocation '{location_id}': ({x}, {y}), monitors={monitors}")

        # Create match at location
        model_match = ModelMatch(
            score=1.0,
            target=Location(
                x=x,
                y=y,
                region=Region(x=x, y=y, width=1, height=1),
            ),
        )
        find_match = FindMatch(match_object=model_match)

        return self._configured_position_result(find_match, monitors)

    async def _resolve_state_image_target(
        self, target: StateImageTarget, find_all: bool | None = None
    ) -> ActionResult | None:
        """Resolve StateImageTarget by converting to ImageTarget and using same logic.

        StateImageTarget is used by navigation systems to verify state by finding
        images associated with the target state. We convert it to an ImageTarget
        and use the existing image resolution logic.

        Args:
            target: StateImageTarget with state_id, image_ids and search options
            find_all: Whether an image search returns every match. None leaves it to
                the target's search options

        Returns:
            ActionResult with found matches or None if not found
        """
        logger.debug("_resolve_state_image_target() called")
        logger.debug(f"  state_id: {target.state_id}")

        logger.debug(f"  image_ids: {target.image_ids}")
        logger.debug(f"  state_name: {target.state_name}")
        logger.debug(f"  image_names: {target.image_names}")

        # Convert StateImageTarget to ImageTarget and use existing logic
        # The image_ids in StateImageTarget are StateImage IDs
        image_target = ImageTarget(
            type="image",
            image_ids=target.image_ids,
            search_options=target.search_options,
        )

        logger.debug(f"  Converted to ImageTarget: {image_target}")

        # Use the existing image target resolution which handles StateImage expansion
        return await self._resolve_image_target(
            image_target, owner_state_name=target.state_name, find_all=find_all
        )
