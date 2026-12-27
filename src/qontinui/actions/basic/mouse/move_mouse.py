"""Move mouse action - ported from Qontinui framework.

Moves the mouse to one or more locations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ....actions.find import FindAction
from ....wrappers.mouse import Mouse
from ....wrappers.time_wrapper import TimeWrapper
from ...action_interface import ActionInterface
from ...action_result import ActionResultBuilder
from ...action_type import ActionType
from ...object_collection import ObjectCollection
from ...screen_points import find_on_screen, point_match, screen_points
from .mouse_move_options import MouseMoveOptions

if TYPE_CHECKING:
    from ....find.match import Match


class MoveMouse(ActionInterface):
    """Moves the mouse to every object of its collections, one after the other.

    Within a collection the order is matches, regions (their centre), locations and
    StateImages, which are looked for on the screen. Use it to hover over an element
    or to move the mouse out of the way.
    """

    def __init__(self, find_action: FindAction | None = None) -> None:
        """Initialize MoveMouse action.

        Args:
            find_action: FindAction for locating StateImages
        """
        self.find_action = find_action or FindAction()

    def get_action_type(self) -> ActionType:
        """Return the action type.

        Returns:
            ActionType.MOVE
        """
        return ActionType.MOVE

    async def perform(
        self, matches: ActionResultBuilder, *object_collections: ObjectCollection
    ) -> None:
        """Move to every object, and succeed if every one of them was reached.

        Args:
            matches: Holds the MouseMoveOptions and takes a match for each point
                moved to
            object_collections: What to move to

        Raises:
            ValueError: If matches has no MouseMoveOptions
        """
        options = matches.action_config
        if not isinstance(options, MouseMoveOptions):
            raise ValueError("MoveMouse requires MouseMoveOptions configuration")

        duration = 0.0 if options.get_move_instantly() else options.get_move_speed()
        pause = options.get_pause_after_end()
        failures: list[str] = []
        matches.with_screen_coordinates()

        for index, collection in enumerate(object_collections):
            if index and pause > 0:
                TimeWrapper().wait(pause)
            for point in screen_points(collection):
                self._move(point_match(point), duration, matches, failures)
            found, missing = await find_on_screen(
                self.find_action, collection.state_images, similarity=0.8
            )
            for match in found:
                self._move(match, duration, matches, failures)
            failures += missing

        if not matches.matches and not failures:
            failures.append(
                "Nowhere to move to: no image, match, region or location was given"
            )
        matches.with_success(not failures)
        if failures:
            matches.with_output_text("; ".join(failures))

    @staticmethod
    def _move(
        match: Match,
        duration: float,
        matches: ActionResultBuilder,
        failures: list[str],
    ) -> None:
        """Move to a match on the screen, and note the match or the failure."""
        if Mouse.move(match.x, match.y, duration):
            matches.add_match(match)
        else:
            failures.append(f"The mouse did not move to ({match.x}, {match.y})")
