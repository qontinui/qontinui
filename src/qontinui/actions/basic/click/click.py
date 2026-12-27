"""Click action - ported from Qontinui framework.

Performs mouse click operations on GUI elements.
"""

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
from ...find import FindAction
from ...held_input import hold_button, require
from ...object_collection import ObjectCollection
from ...screen_points import find_on_screen, point_match, screen_points
from ...verification_options import Event
from ..find.base_find_options import DEFAULT_MIN_SIMILARITY
from .click_options import ClickOptions

if TYPE_CHECKING:
    from ....find.match import Match


class Click(ActionInterface):
    """Clicks on every object of its collections, one after the other.

    Within a collection the order is matches, regions (their centre), locations and
    StateImages, which are looked for on the screen and clicked at their best match.
    """

    def __init__(self, find_action: FindAction | None = None) -> None:
        """Initialize Click action.

        Args:
            find_action: FindAction for locating StateImages
        """
        self.find_action = find_action or FindAction()

    def get_action_type(self) -> ActionType:
        """Return the action type.

        Returns:
            ActionType.CLICK
        """
        return ActionType.CLICK

    async def perform(
        self, matches: ActionResultBuilder, *object_collections: ObjectCollection
    ) -> None:
        """Click on every object of the collections.

        Nothing is clicked unless every StateImage was found.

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

        targets: list[Match] = []
        failures: list[str] = []
        for collection in object_collections:
            targets += [point_match(point) for point in screen_points(collection)]
            found, missing = await find_on_screen(
                self.find_action, collection.state_images, DEFAULT_MIN_SIMILARITY
            )
            targets += found
            failures += missing
        if not targets and not failures:
            failures.append(
                "Nothing to click: no image, match, region or location was given"
            )
        if failures:
            matches.with_success(False).with_output_text("; ".join(failures))
            return

        matches.with_screen_coordinates()
        clock = TimeWrapper()
        pause = options.get_pause_between_individual_actions()
        repetitions = options.get_times_to_repeat_individual_action()
        for index, match in enumerate(targets):
            point = match.target
            for repetition in range(repetitions):
                if (index or repetition) and pause > 0:
                    clock.wait(pause)
                try:
                    _click(point, options, clock)
                except InputControlError as e:
                    matches.with_success(False).with_output_text(
                        f"The mouse did not click at ({point.x}, {point.y}): {e}"
                    )
                    return
                match.match_object.increment_times_acted_on()
            matches.add_match(match)
        matches.with_success(True)


def _click(point: Location, options: ClickOptions, clock: TimeWrapper) -> None:
    """Click once, or as often as a double or triple click needs."""
    press = options.get_mouse_press_options()
    button = MouseButton[press.button.name]
    clicks = options.get_number_of_clicks()
    held = press.press_duration + press.pause_after_press
    if held <= 0 and press.pause_after_release <= 0:
        clicked = Mouse.click(point.x, point.y, button, clicks)
        require(clicked, "mouse_click", f"{button.value} button")
        return

    for _ in range(clicks):
        with hold_button(button, point):
            clock.wait(held)
        clock.wait(press.pause_after_release)
