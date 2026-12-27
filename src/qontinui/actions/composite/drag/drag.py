"""Drag action - presses the mouse at one place and releases it at another."""

from ....hal.interfaces import MouseButton
from ....wrappers.mouse import Mouse
from ....wrappers.time_wrapper import TimeWrapper
from ...action_interface import ActionInterface
from ...action_result import ActionResultBuilder
from ...action_type import ActionType
from ...object_collection import ObjectCollection
from ...screen_points import point_match, screen_points
from .drag_options import DragOptions


class Drag(ActionInterface):
    """Drags from the first object of one collection to the first of another."""

    def get_action_type(self) -> ActionType:
        """Return the action type.

        Returns:
            ActionType.DRAG
        """
        return ActionType.DRAG

    async def perform(
        self, matches: ActionResultBuilder, *object_collections: ObjectCollection
    ) -> None:
        """Drag with the button of the DragOptions.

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
        ends = [screen_points(collection)[:1] for collection in object_collections]
        if len(ends) != 2 or not all(ends):
            raise ValueError("Drag requires a source and a destination")
        [source], [destination] = ends

        button = MouseButton[options.get_mouse_press_options().button.name]
        clock = TimeWrapper()
        moved = False
        try:
            if Mouse.down(source.x, source.y, button):
                clock.wait(options.get_delay_between_mouse_down_and_move())
                moved = Mouse.move(destination.x, destination.y, options.get_move_duration())
        finally:
            # A press that failed may have landed
            released = Mouse.up(button=button)
        if not (moved and released):
            matches.with_success(False).with_output_text(
                f"The mouse did not drag from ({source.x}, {source.y}) "
                f"to ({destination.x}, {destination.y})"
            )
            return
        clock.wait(options.get_delay_after_drag())

        matches.with_screen_coordinates()
        matches.add_match(point_match(source)).add_match(point_match(destination))
        matches.with_success(True)
