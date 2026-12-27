"""Click action - ported from Qontinui framework.

Performs mouse click operations on GUI elements.
"""

from ....hal.interfaces import MouseButton
from ....model.element.location import Location
from ....wrappers.mouse import Mouse
from ....wrappers.time_wrapper import TimeWrapper
from ...action_interface import ActionInterface
from ...action_result import ActionResultBuilder
from ...action_type import ActionType
from ...object_collection import ObjectCollection
from ...screen_points import point_match, screen_points
from ...verification_options import Event
from .click_options import ClickOptions


class Click(ActionInterface):
    """Clicks on matches, regions (at their centre) and locations.

    Click does not search for images: use Find first, or Action.click, which
    finds a StateImage and clicks on it.
    """

    def get_action_type(self) -> ActionType:
        """Return the action type.

        Returns:
            ActionType.CLICK
        """
        return ActionType.CLICK

    async def perform(
        self, matches: ActionResultBuilder, *object_collections: ObjectCollection
    ) -> None:
        """Click on every match, region and location of the collections.

        Args:
            matches: Holds the ClickOptions and takes a match for each point clicked
            object_collections: What to click on

        Raises:
            ValueError: If matches has no ClickOptions, or they ask to verify the
                result, which a click does not do
        """
        options = matches.action_config
        if not isinstance(options, ClickOptions):
            raise ValueError("Click requires ClickOptions configuration")
        if options.get_verification_options().event is not Event.NONE:
            raise ValueError("Click cannot verify its result: use Find afterwards")

        points = [p for coll in object_collections for p in screen_points(coll)]
        if not points:
            matches.with_success(False).with_output_text(
                "Nothing to click: no match, region or location was given"
            )
            return

        matches.with_screen_coordinates()
        clock = TimeWrapper()
        pause = options.get_pause_between_individual_actions()
        repetitions = options.get_times_to_repeat_individual_action()
        for index, point in enumerate(points):
            match = point_match(point)
            for repetition in range(repetitions):
                if (index or repetition) and pause > 0:
                    clock.wait(pause)
                if not _click(point, options, clock):
                    matches.with_success(False).with_output_text(
                        f"The mouse did not click at ({point.x}, {point.y})"
                    )
                    return
                match.match_object.increment_times_acted_on()
            matches.add_match(match)
        matches.with_success(True)


def _click(point: Location, options: ClickOptions, clock: TimeWrapper) -> bool:
    """Click once, or as often as a double or triple click needs."""
    press = options.get_mouse_press_options()
    button = MouseButton[press.button.name]
    clicks = options.get_number_of_clicks()
    held = press.press_duration + press.pause_after_press
    if held <= 0 and press.pause_after_release <= 0:
        return Mouse.click(point.x, point.y, button, clicks)

    for _ in range(clicks):
        try:
            pressed = Mouse.down(point.x, point.y, button)
            clock.wait(held)
        finally:
            # A press that failed may have landed
            released = Mouse.up(point.x, point.y, button)
        if not (pressed and released):
            return False
        clock.wait(press.pause_after_release)
    return True
