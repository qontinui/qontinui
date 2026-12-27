"""Drag action - presses the mouse at one place and releases it at another."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ....exceptions import InputControlError
from ....hal.interfaces import MouseButton
from ....model.element.location import Location
from ....wrappers.mouse import Mouse
from ....wrappers.time_wrapper import TimeWrapper
from ...action_interface import ActionInterface
from ...action_result import ActionResultBuilder
from ...action_type import ActionType
from ...basic.find.base_find_options import DEFAULT_MIN_SIMILARITY
from ...find import FindAction
from ...held_input import hold_button, require
from ...object_collection import ObjectCollection
from ...screen_points import find_on_screen, point_match, screen_points
from .drag_options import DragOptions

if TYPE_CHECKING:
    from ....find.match import Match


class Drag(ActionInterface):
    """Drags from the first object of one collection to the first of another.

    The first object is a match, else a region (its centre), else a location, else
    the best match of a StateImage, which is looked for on the screen.
    """

    def __init__(self, find_action: FindAction | None = None) -> None:
        """Initialize Drag action.

        Args:
            find_action: FindAction for locating StateImages
        """
        self.find_action = find_action or FindAction()

    def get_action_type(self) -> ActionType:
        """Return the action type.

        Returns:
            ActionType.DRAG
        """
        return ActionType.DRAG

    async def perform(
        self, matches: ActionResultBuilder, *object_collections: ObjectCollection
    ) -> None:
        """Drag with the button and timings of the DragOptions.

        Nothing is pressed unless both ends were found.

        Args:
            matches: Holds the DragOptions and takes a match for each end
            object_collections: The source and the destination

        Raises:
            ValueError: If matches has no DragOptions, or there is no source or
                destination
        """
        options = matches.action_config
        if not isinstance(options, DragOptions):
            raise ValueError("Drag requires DragOptions configuration")
        ends: list[Match] = []
        failures: list[str] = []
        for collection in object_collections:
            points = screen_points(collection)
            if points:
                ends.append(point_match(points[0]))
                continue
            found, missing = await find_on_screen(
                self.find_action, collection.state_images[:1], DEFAULT_MIN_SIMILARITY
            )
            ends += found
            failures += missing
        if failures:
            matches.with_success(False).with_output_text("; ".join(failures))
            return
        if len(object_collections) != 2 or len(ends) != 2:
            raise ValueError("Drag requires a source and a destination")

        source, destination = ends[0].target, ends[1].target
        try:
            _drag(source, destination, options)
        except InputControlError as e:
            matches.with_success(False).with_output_text(
                f"The mouse did not drag from ({source.x}, {source.y}) "
                f"to ({destination.x}, {destination.y}): {e}"
            )
            return

        matches.with_screen_coordinates()
        matches.add_match(ends[0]).add_match(ends[1])
        matches.with_success(True)


def _drag(source: Location, destination: Location, options: DragOptions) -> None:
    """Press, wait, move, release and wait."""
    clock = TimeWrapper()
    press = options.get_mouse_press_options()
    with hold_button(MouseButton[press.button.name], source):
        clock.wait(
            press.press_duration
            + press.pause_after_press
            + options.get_delay_between_mouse_down_and_move()
        )
        moved = Mouse.move(destination.x, destination.y, options.get_move_duration())
        require(moved, "mouse_move", "the destination")
    clock.wait(press.pause_after_release + options.get_delay_after_drag())
