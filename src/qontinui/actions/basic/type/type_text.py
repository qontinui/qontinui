"""Type text action - ported from Qontinui framework.

Types text to the window in focus.
"""

from contextlib import ExitStack

from ....wrappers.keyboard import Keyboard
from ...action_interface import ActionInterface
from ...action_result import ActionResultBuilder
from ...action_type import ActionType
from ...held_input import hold_key, require
from ...object_collection import ObjectCollection
from .type_options import TypeOptions


class TypeText(ActionInterface):
    """Types the strings of its object collections to the window in focus."""

    def get_action_type(self) -> ActionType:
        """Return the action type.

        Returns:
            ActionType.TYPE
        """
        return ActionType.TYPE

    async def perform(
        self, matches: ActionResultBuilder, *object_collections: ObjectCollection
    ) -> None:
        """Type every string of the collections, holding the modifiers.

        Args:
            matches: Holds the TypeOptions and takes the text typed
            object_collections: Collections with the strings to type

        Raises:
            ValueError: If matches has no TypeOptions
            InputControlError: If a key was not pressed or released, the first one
                if there are several. No modifier stays held.
        """
        options = matches.action_config
        if not isinstance(options, TypeOptions):
            raise ValueError("TypeText requires TypeOptions configuration")

        strings = [
            state_string.get_string()
            for collection in object_collections
            for state_string in collection.state_strings
        ]
        if not strings:
            matches.with_success(False).with_output_text(
                "Nothing to type: no string was given"
            )
            return

        modifiers = [
            name.strip().lower()
            for name in options.get_modifiers().split("+")
            if name.strip()
        ]
        with ExitStack() as held:
            for modifier in modifiers:
                held.enter_context(hold_key(modifier))
            for string in strings:
                typed = Keyboard.type(string, options.get_type_delay())
                require(typed, "type_text", "the text")
                matches.add_text(string)
        matches.with_success(True)
