"""What fakes of pynput's keyboard controller have in common."""

from collections.abc import Iterable
from contextlib import nullcontext

from pynput.keyboard import _NORMAL_MODIFIERS, Key


def held_modifiers(held: Iterable[object]) -> nullcontext[set[Key]]:
    """The answer of `Controller.modifiers` while these keys are held down.

    Like pynput: Key.ctrl for either Ctrl key, and nothing for other keys.
    """
    values = {key.value for key in held if isinstance(key, Key)}
    return nullcontext({_NORMAL_MODIFIERS[v] for v in values if v in _NORMAL_MODIFIERS})
