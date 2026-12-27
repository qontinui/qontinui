"""Move mouse action - ported from Qontinui framework.

Moves the mouse to one or more locations.
"""

from ....actions.find import FindAction, FindOptions
from ....actions.find.state_image_find import find_state_images
from ....coordinates import CoordinateService
from ....model.element.location import Location
from ....wrappers.mouse import Mouse
from ....wrappers.time_wrapper import TimeWrapper
from ...action_interface import ActionInterface
from ...action_result import ActionResultBuilder
from ...action_type import ActionType
from ...object_collection import ObjectCollection
from ...screen_points import point_match, screen_points
from .mouse_move_options import MouseMoveOptions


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

        def move(point: Location, score: float = 1.0) -> None:
            if Mouse.move(point.x, point.y, duration):
                matches.add_match(point_match(point, score))
            else:
                failures.append(f"The mouse did not move to ({point.x}, {point.y})")

        for index, collection in enumerate(object_collections):
            if index and pause > 0:
                TimeWrapper().wait(pause)
            for point in screen_points(collection):
                move(point)

            state_images = collection.state_images
            results = await find_state_images(
                self.find_action, state_images, FindOptions(similarity=0.8)
            )
            for state_image, result in zip(state_images, results, strict=True):
                best = result.best_match
                if best is None:
                    reason = (result.debug_data or {}).get("error", "not on the screen")
                    failures.append(f"Could not find {state_image.name!r}: {reason}")
                    continue
                target = best.target or best.center
                place = CoordinateService.get_instance().to_screen(target.x, target.y)
                move(Location(place.x, place.y), best.similarity)

        if not matches.matches and not failures:
            failures.append(
                "Nowhere to move to: no image, match, region or location was given"
            )
        matches.with_success(not failures)
        if failures:
            matches.with_output_text("; ".join(failures))
