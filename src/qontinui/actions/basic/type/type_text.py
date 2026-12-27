"""Type text action - ported from Qontinui framework.

Types text to the window in focus.
"""

from ....wrappers.keyboard import Keyboard
from ...action_interface import ActionInterface
from ...action_result import ActionResultBuilder
from ...action_type import ActionType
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
        held: list[str] = []
        failed = ""
        try:
            for modifier in modifiers:
                # Noted before the press: one that fails may have landed
                held.append(modifier)
                if not Keyboard.down(modifier):
                    failed = f"The keyboard did not press {modifier}"
                    break
            for string in [] if failed else strings:
                if not Keyboard.type(string, options.get_type_delay()):
                    failed = "The keyboard did not type the text"
                    break
                matches.add_text(string)
        finally:
            for modifier in reversed(held):
                if not Keyboard.up(modifier):
                    failed = failed or f"The keyboard did not release {modifier}"
        matches.with_success(not failed)
        if failed:
            matches.with_output_text(failed)
