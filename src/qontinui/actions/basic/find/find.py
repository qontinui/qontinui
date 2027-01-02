"""Find action - ported from Qontinui framework.

Core pattern matching action that locates GUI elements on the screen.

MIGRATION NOTE: This class now delegates to FindAction for actual pattern matching.
The ActionInterface pattern is preserved for compatibility with the Brobot-style model.
"""

import asyncio
from dataclasses import replace
from functools import partial

from ....actions.find import FindAction, FindResult
from ....actions.find import FindOptions as NewFindOptions
from ....actions.find.matches import Matches
from ....actions.find.state_image_find import find_state_images
from ....model.element import MatchAdjustmentOptions
from ....model.match import Match
from ....model.state.state_image import StateImage
from ....wrappers.time_wrapper import TimeWrapper
from ...action_interface import ActionInterface
from ...action_result import ActionResultBuilder
from ...action_type import ActionType
from ...object_collection import ObjectCollection
from .base_find_options import BaseFindOptions
from .defined_regions import defined_regions
from .find_strategy import FindStrategy
from .pattern_find_options import DoOnEach, PatternFindOptions

_LOOK_AGAIN_S = 0.5


class Find(ActionInterface):
    """Core pattern matching action that locates GUI elements on the screen.

    Port of Find from Qontinui framework class.

    Find is the fundamental action in Qontinui's visual GUI automation, implementing various
    pattern matching strategies to locate GUI elements. It embodies the visual recognition
    capability that enables the framework to interact with any GUI regardless of the underlying
    technology.

    Find strategies supported:
    - FIRST: Returns a match of the first StateImage found, and looks for no other
    - BEST: Returns the highest-scoring match from all possibilities
    - EACH: Returns one match per StateImage, the first or the best (DoOnEach)
    - ALL: Returns all matches found, useful for lists and grids
    - CUSTOM: User-defined find strategies for special cases

    Advanced features:
    - Multi-pattern matching with StateImages containing multiple templates
    - Color-based matching using k-means profiles
    - Text extraction from matched regions (OCR integration)
    - Match adjustment: moves or resizes the region and target of every match
    - Defined regions: the search regions of the StateImages are taken as matches
      without a search

    Find operations also handle non-image objects in ObjectCollections:
    - Existing Matches can be reused without re-searching
    - Regions are converted to matches for consistent handling
    - Locations provide direct targeting without pattern matching

    In the model-based approach, Find operations are context-aware through integration
    with StateMemory, automatically adjusting active states based on what is found. This
    enables the framework to maintain an accurate understanding of the current GUI state.
    """

    def __init__(self, find_action: FindAction | None = None) -> None:
        """Initialize Find action.

        Args:
            find_action: The FindAction for actual pattern matching
        """
        self.find_action = find_action or FindAction()

    def get_action_type(self) -> ActionType:
        """Return the action type.

        Returns:
            ActionType.FIND
        """
        return ActionType.FIND

    async def perform(
        self, matches: ActionResultBuilder, *object_collections: ObjectCollection
    ) -> None:
        """Execute the find operation to locate GUI elements on screen.

        This method now delegates to FindAction for actual pattern matching.

        When called directly (rather than through Action.perform), certain lifecycle
        operations are bypassed to avoid redundant processing:
        - Wait.pauseBeforeBegin - Pre-action delays
        - Matches.setSuccess - Success flag setting
        - Matches.setDuration - Timing measurements
        - Matches.saveSnapshots - Screenshot capturing
        - Wait.pauseAfterEnd - Post-action delays

        Args:
            matches: The ActionResultBuilder to populate with found matches. Must contain
                    valid BaseFindOptions configuration.
            object_collections: The collections containing patterns, regions, and other
                              objects to find. At least one collection must be provided.

        Raises:
            ValueError: If matches does not contain BaseFindOptions configuration, or
                the match adjustment leaves nothing of a region
        """
        # Local import to avoid circular dep through find.match → actions.
        from ....find.match import Match as FindMatch

        # Validate configuration
        action_config = matches.action_config
        if not isinstance(action_config, BaseFindOptions):
            raise ValueError("Find requires BaseFindOptions configuration")

        find_options_config = action_config

        state_images = [
            state_image
            for obj_coll in object_collections
            for state_image in obj_coll.state_images
        ]

        if state_images:
            results = await self._find_in_time(state_images, find_options_config)
            matches.with_limit_reached(any(result.limit_reached for result in results))
            errors: list[str] = []
            found: list[Match] = []
            for result in results:
                if result.found:
                    found += result.matches
                elif result.debug_data and result.debug_data.get("error"):
                    errors.append(result.debug_data["error"])

            limit = find_options_config.max_matches_to_act_on
            if 0 < limit < len(found):
                found = sorted(found, key=lambda match: match.score, reverse=True)
                found = found[:limit]
                matches.with_limit_reached()
            adjustment = find_options_config.match_adjustment_options
            for match in found:
                target = match.target
                if adjustment != MatchAdjustmentOptions() and target is not None:
                    match = replace(match, target=adjustment.apply_to(target))
                matches.add_match(
                    FindMatch(
                        match_object=match,
                        # Defined regions are absolute
                        in_screen_coordinates=find_options_config.use_defined_region,
                    )
                )

            if errors:
                matches.with_output_text("; ".join(errors))

        # Set success based on whether matches were found
        if matches.matches:
            matches.with_success(True)
        else:
            matches.with_success(False)

    async def _find_in_time(
        self, state_images: list[StateImage], config: BaseFindOptions
    ) -> list[FindResult]:
        """Look as _find() does until something is found or the search duration is over."""
        clock = TimeWrapper()
        start = clock.now()
        duration = 0.0 if config.use_defined_region else config.search_duration
        while True:
            # A look shows the screen as it was when the look started
            waited = (clock.now() - start).total_seconds()
            results = await self._find(state_images, config)
            if waited >= duration or any(r.found for r in results):
                return results
            left = duration - (clock.now() - start).total_seconds()
            pause = min(_LOOK_AGAIN_S, max(0.0, left))
            if clock.is_mock_mode():
                clock.wait(pause)
            else:
                await asyncio.sleep(pause)

    async def _find(
        self, state_images: list[StateImage], config: BaseFindOptions
    ) -> list[FindResult]:
        """Look for the StateImages, or take their regions, as the strategy says.

        Args:
            state_images: What to look for
            config: Configuration with the strategy

        Returns:
            One result per StateImage that was looked for, with the matches that
            the strategy selects
        """
        strategy = config.get_find_strategy()
        # The best match is only known once all are, since a StateImage with several
        # images is found by the first of them otherwise
        find_all = strategy != FindStrategy.FIRST
        if strategy == FindStrategy.EACH and isinstance(config, PatternFindOptions):
            find_all = config.do_on_each == DoOnEach.BEST
        options = NewFindOptions(similarity=config.similarity, find_all=find_all)
        look = defined_regions
        if not config.use_defined_region:
            look = find_state_images
            regions = config.search_regions
            if regions.unplaced_links:
                look = partial(find_state_images, instead=regions)
            else:
                options = replace(
                    options,
                    search_regions=regions.get_regions(fixed=True),
                    search_regions_monitor=regions.monitor_index,
                )

        if strategy == FindStrategy.FIRST:
            results: list[FindResult] = []
            for state_image in state_images:
                results += await look(self.find_action, [state_image], options)
                if results[-1].found:
                    break
            return results

        results = await look(self.find_action, state_images, options)
        if strategy not in (FindStrategy.BEST, FindStrategy.EACH):
            return results
        results = [
            replace(result, matches=Matches([best]))
            if (best := result.matches.best)
            else result
            for result in results
        ]
        if strategy == FindStrategy.BEST:
            found = [result for result in results if result.found]
            best_result = max(
                found, key=lambda result: result.matches[0].similarity, default=None
            )
            for result in found:
                if result is not best_result:
                    result.found, result.matches = False, Matches()
        return results
