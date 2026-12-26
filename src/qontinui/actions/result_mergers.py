"""Merging utilities for combining ActionResult instances.

Provides operations for merging matches and data from multiple ActionResult
instances into a single result.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from ..model.element.location import Location

if TYPE_CHECKING:
    from ..find.match import Match
    from .action_result import ActionResult, ActionResultBuilder


def _add_matches(builder: ActionResultBuilder, *results: ActionResult) -> None:
    """Add the matches of the results, each keeping its place on the screen.

    Matches of one coordinate system stay as they are, and the merged result gets
    that system. Otherwise all are translated to the screen. The merged result says
    that it was cut short if one of the results was.

    Raises:
        ValueError: If only some of the matches are positions in a browser page
    """
    builder.with_limit_reached(any(result.limit_reached for result in results))
    results = tuple(result for result in results if result.matches)
    placed = {result.has_screen_position for result in results}
    if len(placed) > 1:
        raise ValueError("Matches in a browser page do not merge with those on screen")
    if placed == {False}:
        builder.without_screen_position()
    systems = {(r.monitor_index, r.in_screen_coordinates) for r in results}
    if len(systems) == 1:
        [(monitor_index, in_screen_coordinates)] = systems
        builder.with_monitor_index(monitor_index)
        if in_screen_coordinates:
            builder.with_screen_coordinates()
    for result in results:
        for match in result.matches:
            builder.add_match(match if len(systems) == 1 else _on_screen(result, match))


def _on_screen(result: ActionResult, match: Match) -> Match:
    """Get a match of the result in absolute screen coordinates."""
    point = result.to_screen(match)
    region = match.region and match.region.offset(point.x - match.x, point.y - match.y)
    target = Location(point.x, point.y, region=region)
    return replace(
        match,
        match_object=replace(match.match_object, target=target),
        in_screen_coordinates=True,
    )


class ResultMerger:
    """Utility class for merging ActionResult instances.

    Provides methods for combining matches and non-match data from
    multiple results. Since ActionResult is immutable, these methods
    return new ActionResult instances.
    """

    @staticmethod
    def add_match_objects(target: ActionResult, source: ActionResult) -> ActionResult:
        """Merge match objects from source into target.

        Args:
            target: ActionResult to merge into
            source: ActionResult containing matches to add

        Returns:
            A new ActionResult with merged matches
        """
        from .action_result import ActionResultBuilder

        builder = ActionResultBuilder(target.action_config)
        builder.with_success(target.success)

        _add_matches(builder, target, *([source] if source else []))

        # Preserve other target fields
        if target.text:
            builder.add_text(target.text)
        if target.selected_text:
            builder.with_selected_text(target.selected_text)
        if target.action_description:
            builder.with_description(target.action_description)
        if target.output_text:
            builder.with_output_text(target.output_text)

        for region in target.defined_regions:
            builder.add_defined_region(region)
        for movement in target.movements:
            builder.add_movement(movement)
        for record in target.execution_history:
            builder.add_execution_record(record)

        builder.set_times_acted_on(target.times_acted_on)
        builder.with_timing(target.start_time, target.end_time, target.duration)

        return builder.build()

    @staticmethod
    def add_non_match_results(
        target: ActionResult, source: ActionResult
    ) -> ActionResult:
        """Merge non-match data from source into target.

        This includes text, states, regions, movements, and execution history.

        Args:
            target: ActionResult to merge into
            source: ActionResult containing data to merge

        Returns:
            A new ActionResult with merged non-match data
        """
        from .action_result import ActionResultBuilder

        builder = ActionResultBuilder(target.action_config)
        builder.with_success(target.success)

        _add_matches(builder, target)

        # Merge text fields (source overrides target if present)
        if source and source.text:
            builder.add_text(source.text)
        elif target.text:
            builder.add_text(target.text)

        if source and source.selected_text:
            builder.with_selected_text(source.selected_text)
        elif target.selected_text:
            builder.with_selected_text(target.selected_text)

        # Preserve target fields
        if target.action_description:
            builder.with_description(target.action_description)
        if target.output_text:
            builder.with_output_text(target.output_text)

        # Merge collections from target
        for region in target.defined_regions:
            builder.add_defined_region(region)
        for movement in target.movements:
            builder.add_movement(movement)
        for record in target.execution_history:
            builder.add_execution_record(record)

        # Merge collections from source
        if source:
            for region in source.defined_regions:
                builder.add_defined_region(region)
            for movement in source.movements:
                builder.add_movement(movement)
            for record in source.execution_history:
                builder.add_execution_record(record)

        builder.set_times_acted_on(target.times_acted_on)
        builder.with_timing(target.start_time, target.end_time, target.duration)

        return builder.build()

    @staticmethod
    def add_all_results(target: ActionResult, source: ActionResult) -> ActionResult:
        """Merge all data from source into target.

        Combines both match objects and non-match data.

        Args:
            target: ActionResult to merge into
            source: ActionResult to merge completely

        Returns:
            A new ActionResult with all merged data
        """
        if not source:
            return target

        from .action_result import ActionResultBuilder

        builder = ActionResultBuilder(target.action_config)
        builder.with_success(target.success or source.success)

        _add_matches(builder, target, source)

        # Merge text fields (source overrides target if present)
        if source.text:
            builder.add_text(source.text)
        elif target.text:
            builder.add_text(target.text)

        if source.selected_text:
            builder.with_selected_text(source.selected_text)
        elif target.selected_text:
            builder.with_selected_text(target.selected_text)

        # Preserve target fields
        if target.action_description:
            builder.with_description(target.action_description)
        if target.output_text:
            builder.with_output_text(target.output_text)

        # Merge collections from both
        for region in target.defined_regions:
            builder.add_defined_region(region)
        for region in source.defined_regions:
            builder.add_defined_region(region)

        for movement in target.movements:
            builder.add_movement(movement)
        for movement in source.movements:
            builder.add_movement(movement)

        for record in target.execution_history:
            builder.add_execution_record(record)
        for record in source.execution_history:
            builder.add_execution_record(record)

        builder.set_times_acted_on(max(target.times_acted_on, source.times_acted_on))
        builder.with_timing(
            target.start_time or source.start_time,
            target.end_time or source.end_time,
            target.duration or source.duration,
        )

        return builder.build()
