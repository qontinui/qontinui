"""Match class - ported from Qontinui framework.

Wrapper around MatchObject with additional functionality.
"""

from dataclasses import dataclass, field
from typing import Any

from ..actions.action_config import ActionConfig
from ..actions.action_result import ActionResult, ActionResultBuilder
from ..config.framework_settings import get_settings
from ..coordinates import CoordinateService
from ..model.element import Image, Location, Region
from ..model.match import Match as MatchObject


@dataclass
class Match:
    """Enhanced match result with action capabilities.

    Port of Match from Qontinui framework class.
    Extends MatchObject with action methods.
    """

    match_object: MatchObject
    in_screen_coordinates: bool = False
    """True if the target is an absolute screen point, False if it is relative to the
    virtual desktop, as in a search of the screen."""

    # Exposed properties from match_object
    location: Location | None = field(init=False)
    region: Region | None = field(init=False)
    similarity: float = field(init=False)
    pattern: Image | None = field(init=False)
    state_object_data: Any = field(init=False, default=None)

    def __post_init__(self):
        """Initialize match properties."""
        # Expose key properties directly
        self.location = self.match_object.target  # Match uses 'target' not 'location'
        self.region = self.match_object.get_region()
        self.similarity = self.match_object.score
        self.pattern = self.match_object.search_image
        # state_object_data is stored in metadata, not as direct attribute
        self.state_object_data = getattr(
            self.match_object.metadata, "state_object_data", None
        )

    @property
    def center(self) -> Location:
        """Get center location of match."""
        return self.match_object.center

    @property
    def target(self) -> Location:
        """Get target location for actions."""
        target = self.match_object.target
        if target is None:
            return self.center  # Fallback to center if target is None
        return target

    @property
    def score(self) -> float:
        """Get similarity score."""
        return self.match_object.score

    @property
    def confidence(self) -> float:
        """Get confidence score (alias for score/similarity)."""
        return self.match_object.score

    @property
    def x(self) -> int:
        """Get x coordinate of match target."""
        return int(self.target.x)

    @property
    def y(self) -> int:
        """Get y coordinate of match target."""
        return int(self.target.y)

    def get_region(self) -> Region | None:
        """Get the region of this match.

        Returns:
            Region of the match or None
        """
        return self.region

    def get_target(self) -> Location:
        """Get the target location for actions.

        Returns:
            Target location
        """
        return self.target

    def exists(self) -> bool:
        """Check if match exists (was found).

        Returns:
            True if match exists
        """
        if self.match_object is None:
            return False
        return self.similarity > 0

    def screen_point(self) -> Location:
        """Get the absolute screen point of the target, where the mouse acts."""
        if self.in_screen_coordinates:
            return Location(self.x, self.y)
        point = CoordinateService.get_instance().to_screen(self.x, self.y)
        return Location(point.x, point.y)

    async def click(self) -> ActionResult:
        """Click on this match.

        Returns:
            ActionResult from click action
        """
        from ..actions.basic.click.click_options import ClickOptionsBuilder

        return await self._perform(ClickOptionsBuilder().build())

    async def double_click(self) -> ActionResult:
        """Double-click on this match.

        Returns:
            ActionResult from double-click action
        """
        from ..actions.basic.click.click_options import ClickOptionsBuilder

        return await self._perform(
            ClickOptionsBuilder().set_number_of_clicks(2).build()
        )

    async def right_click(self) -> ActionResult:
        """Right-click on this match.

        Returns:
            ActionResult from right-click action
        """
        from ..actions.basic.click.click_options import ClickOptionsBuilder
        from ..actions.basic.mouse.mouse_press_options import (
            MouseButton,
            MousePressOptions,
        )

        press = MousePressOptions.builder().set_button(MouseButton.RIGHT).build()
        return await self._perform(
            ClickOptionsBuilder().set_press_options(press).build()
        )

    async def hover(self) -> ActionResult:
        """Move mouse to this match.

        Returns:
            ActionResult from move action
        """
        from ..actions.basic.mouse.mouse_move_options import MouseMoveOptionsBuilder

        return await self._perform(MouseMoveOptionsBuilder().build())

    async def drag_to(self, target: "Match") -> ActionResult:
        """Drag from this match to another.

        Args:
            target: Target match to drag to

        Returns:
            ActionResult from drag action
        """
        from ..actions.composite.drag import DragOptionsBuilder

        return await self._perform(DragOptionsBuilder().build(), target)

    async def type_text(self, text: str) -> ActionResult:
        """Click on this match, then type text.

        Args:
            text: Text to type

        Returns:
            ActionResult from type action, or from the click if it failed
        """
        from ..actions import Action

        click_result = await self.click()
        if not click_result.success:
            return click_result
        return await Action().type_text(text)

    async def _perform(self, options: ActionConfig, *others: "Match") -> ActionResult:
        """Perform an action on this match, then the others, one collection each."""
        from ..actions import Action
        from ..actions.object_collection import ObjectCollectionBuilder

        matches = (self, *others)
        if not all(match.exists() for match in matches):
            return _failure("Match does not exist")
        collections = [
            ObjectCollectionBuilder().with_locations(match.screen_point()).build()
            for match in matches
        ]
        return await Action().perform(options, *collections)

    def highlight(self, duration: float = 2.0) -> ActionResult:
        """Draw a box around the target of this match for a while.

        Args:
            duration: How long to show the box, in seconds

        Returns:
            ActionResult that fails in headless mode, where nothing is drawn
        """
        if not self.exists():
            return _failure("Match does not exist")
        if get_settings().core.headless:
            return _failure("Nothing can be highlighted in headless mode")

        # Local import: tkinter is only needed here
        from ..action_executors.highlight_overlay import HighlightOverlay

        point = self.screen_point()
        size = max(self.region.width, self.region.height) if self.region else 100
        HighlightOverlay(
            point.x, point.y, duration_ms=int(duration * 1000), size=size
        ).show()
        builder = ActionResultBuilder().with_success(True)
        if self.region:
            builder.add_defined_region(self.region)
        return builder.build()

    def distance_to(self, other: "Match") -> float:
        """Calculate distance to another match.

        Args:
            other: Other match

        Returns:
            Distance in pixels or float('inf') if either doesn't exist
        """
        if not self.exists() or not other.exists():
            return float("inf")

        return self.center.distance_to(other.center)

    def is_left_of(self, other: "Match") -> bool:
        """Check if this match is to the left of another.

        Args:
            other: Other match

        Returns:
            True if this match is to the left
        """
        if not self.exists() or not other.exists():
            return False
        if self.region is None or other.region is None:
            return False

        is_left: bool = self.region.right <= other.region.left
        return is_left

    def is_right_of(self, other: "Match") -> bool:
        """Check if this match is to the right of another.

        Args:
            other: Other match

        Returns:
            True if this match is to the right
        """
        if not self.exists() or not other.exists():
            return False
        if self.region is None or other.region is None:
            return False

        is_right: bool = self.region.left >= other.region.right
        return is_right

    def is_above(self, other: "Match") -> bool:
        """Check if this match is above another.

        Args:
            other: Other match

        Returns:
            True if this match is above
        """
        if not self.exists() or not other.exists():
            return False
        if self.region is None or other.region is None:
            return False

        is_above: bool = self.region.bottom <= other.region.top
        return is_above

    def is_below(self, other: "Match") -> bool:
        """Check if this match is below another.

        Args:
            other: Other match

        Returns:
            True if this match is below
        """
        if not self.exists() or not other.exists():
            return False
        if self.region is None or other.region is None:
            return False

        is_below: bool = self.region.top >= other.region.bottom
        return is_below

    def __str__(self) -> str:
        """String representation."""
        if not self.exists():
            return "Match(not found)"
        return str(self.match_object)

    def __repr__(self) -> str:
        """Developer representation."""
        return f"Match({self.match_object!r})"

    def __bool__(self) -> bool:
        """Boolean evaluation - True if match exists."""
        return self.exists()

    @classmethod
    def empty(cls) -> "Match":
        """Create an empty (not found) match.

        Returns:
            Empty Match instance
        """
        match_obj = MatchObject()
        match_obj.target = Location(0, 0)
        match_obj.score = 0.0
        return cls(match_obj)


def _failure(reason: str) -> ActionResult:
    return ActionResultBuilder().with_success(False).with_output_text(reason).build()
