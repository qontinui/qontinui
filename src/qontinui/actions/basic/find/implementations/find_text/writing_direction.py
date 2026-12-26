"""The order of characters on the screen, in lines that mix writing directions."""

import unicodedata
from itertools import groupby

_MIRRORED = str.maketrans("()[]{}<>\u00ab\u00bb", ")(][}{><\u00bb\u00ab")


def columns(text: str) -> list[int]:
    """Get the place of each character on the screen, counted from the left.

    Right-to-left words, and the words and numbers between them, are placed as in
    the Unicode bidirectional algorithm (UAX 9), without its invisible control
    characters. The first letter gives the direction of the line. Numbers that mix
    European and Arabic digits, or have a sign twice, can be off by the sign.
    """
    return _columns(_levels(text))


def read_drawn(drawn: str) -> tuple[str, list[int]]:
    """Get the text of characters that were read from left to right.

    Args:
        drawn: Characters in the order in which they are on the screen

    Returns:
        The text in reading order, and the place of each of its characters
    """
    levels = _levels(drawn)
    places = _columns(levels)
    order = sorted(range(len(drawn)), key=places.__getitem__)
    # A bracket is drawn the other way round in right-to-left writing
    text = "".join(
        drawn[i].translate(_MIRRORED) if levels[i] == 1 else drawn[i] for i in order
    )
    return text, order


def _levels(text: str) -> list[int]:
    """Get the level of each character: odd for right-to-left writing."""
    kinds = [unicodedata.bidirectional(char) for char in text]
    if not {"R", "AL", "AN"}.intersection(kinds):
        return [0] * len(text)
    letters = [kind != "L" for kind in kinds if kind in ("L", "R", "AL")]
    line_is_rtl = letters[0] if letters else False
    ltr = 2 if line_is_rtl else 0  # The level of left-to-right words

    # The level of each character, and whether the writing beside it is taken to
    # go to the left; a number does what the letters before it do
    levels: list[int | None] = []
    leftwards: list[bool | None] = []
    word_is_rtl = line_is_rtl
    word_is_arabic = False
    for i, kind in enumerate(kinds):
        if kind == "NSM" and i:
            kind = kinds[i] = kinds[i - 1]  # A vowel mark goes with its letter
        beside = kinds[i - 1 : i] + kinds[i + 1 : i + 2]
        if kind == "CS" and beside in (["EN", "EN"], ["AN", "AN"]):
            kind = beside[0]  # 1.5
        elif not word_is_arabic and (
            (kind == "ES" and beside == ["EN", "EN"])  # 1-5
            or (kind == "ET" and "EN" in beside)  # 50%
        ):
            kind = "EN"
        if kind in ("L", "R", "AL"):
            word_is_rtl = kind != "L"
            word_is_arabic = kind == "AL"
            levels.append(1 if word_is_rtl else ltr)
            leftwards.append(word_is_rtl)
        elif kind in ("EN", "AN"):
            in_rtl = word_is_rtl or kind == "AN"
            levels.append(2 if in_rtl else ltr)
            leftwards.append(in_rtl)
        else:
            levels.append(None)
            leftwards.append(None)

    # A pair of brackets goes with the line if there is any writing in the line's
    # direction inside, and otherwise with the writing inside if that goes on
    # before the brackets
    for start, end in _bracket_pairs(text):
        inside = {side for side in leftwards[start + 1 : end] if side is not None}
        if inside:
            before = next(
                (side for side in reversed(leftwards[:start]) if side is not None),
                line_is_rtl,
            )
            is_rtl = line_is_rtl if line_is_rtl in inside else before
            for i in (start, end):
                levels[i] = 1 if is_rtl else ltr
                leftwards[i] = is_rtl

    # Spaces and signs go with the writing around them if both sides agree, and
    # with the line if not
    known = [line_is_rtl, *leftwards, line_is_rtl]
    resolved: list[int] = []
    for i, level in enumerate(levels):
        if level is None:
            before = next(k for k in reversed(known[: i + 1]) if k is not None)
            after = next(k for k in known[i + 2 :] if k is not None)
            is_rtl = before if before == after else line_is_rtl
            level = 1 if is_rtl else ltr
        resolved.append(level)
    return resolved


def _bracket_pairs(text: str) -> list[tuple[int, int]]:
    """Get the places of the brackets that belong together, by their start."""
    pairs = []
    opened: list[int] = []
    for i, char in enumerate(text):
        if char in "([{":
            opened.append(i)
        elif char in ")]}":
            start = next(
                (o for o in reversed(opened) if text[o] == char.translate(_MIRRORED)),
                None,
            )
            if start is not None:
                pairs.append((start, i))
                del opened[opened.index(start) :]
    return sorted(pairs)


def _columns(levels: list[int]) -> list[int]:
    order = list(range(len(levels)))  # The character in each place
    for lowest in (2, 1):
        placed = [levels[char] >= lowest for char in order]
        end = 0
        for reverse, places in groupby(placed):
            start, end = end, end + len(list(places))
            if reverse:
                order[start:end] = reversed(order[start:end])
    return sorted(range(len(order)), key=order.__getitem__)
