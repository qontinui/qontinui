"""What the search options of a target mean for what is searched for."""

from collections.abc import Sequence

from qontinui_schemas.config.models.search import MatchAdjustment, SearchOptions

from ..find.filters import NMSFilter
from ..find.match import Match
from ..model.element import Location, MatchAdjustmentOptions, Position
from ..model.element.position import PositionName

_ON_STATES = {
    "capture_image",
    "pattern.scale_invariant",
    "pattern.use_edges",
    "pattern.use_grayscale",
    "search_regions",
    "similarity",
}
_ON_IMAGES = _ON_STATES | {"adjustment", "max_matches", "strategy"}
_ON_TEXTS = {"adjustment", "max_matches", "search_regions"}

_WITH_EFFECT = {
    "image": _ON_IMAGES,
    "state": _ON_STATES,
    "text": _ON_TEXTS,
    "element": {"max_matches"},
    "place": set[str](),
}


def options_without_effect(
    options: SearchOptions | None,
    kind: str,
    *,
    waits: bool = False,
    counts: bool = False,
    finds: bool = False,
    acts_on_several: bool = False,
) -> str | None:
    """Say which of the given options are ignored.

    Args:
        options: Options of a target or action
        kind: What is searched for: "image", "state" (its images), "text",
            "element" (of an accessibility tree) or "place", which is not
            searched for itself
        waits: Whether what is searched for is waited for
        counts: Whether it needs as many matches as minMatches says, and not only one
        finds: Whether its matches are used, and it is not only asked whether it is on
            the screen
        acts_on_several: Whether the action acts on as many matches as
            maxMatchesToActOn says

    Returns:
        What to log about them, or None if every option has an effect
    """
    if options is None:
        return None
    given = options.model_dump(exclude_none=True)
    names = given.keys() - {"pattern"}
    names |= {f"pattern.{name}" for name in given.get("pattern", {})}
    if waits:
        # Without a timeout, a wait is over after the first look
        names -= {"timeout", "polling"} if options.timeout else {"timeout"}
    if counts and kind in ("image", "text"):
        names -= {"min_matches"}
    if finds and kind == "image":
        names -= {"use_defined_region"}
    # One match is what every other action acts on
    if acts_on_several or options.max_matches_to_act_on == 1:
        names -= {"max_matches_to_act_on"}
    unused = sorted(names - _WITH_EFFECT[kind])
    if not unused:
        return None
    return f"search options without effect: {', '.join(unused)}"


def enough_matches(matches: Sequence[Match], options: SearchOptions | None) -> bool:
    """Say whether there are as many matches as the minMatches of the options.

    Args:
        matches: Matches in the same coordinates, of which those that overlap
            count as one
        options: Search options of the target

    Returns:
        True if there are. Without minMatches, one match is enough
    """
    minimum = max(1, (options and options.min_matches) or 1)
    if minimum == 1 or len(matches) < minimum:
        return len(matches) >= minimum
    return len(NMSFilter().filter(list(matches), limit=minimum)) >= minimum


def matches_to_act_on(options: SearchOptions | None) -> int | None:
    """Get how many matches of a target a click acts on at most.

    Returns:
        The maxMatchesToActOn of the options, 1 without it, or None for no limit
    """
    limit = options.max_matches_to_act_on if options else None
    if limit is None:
        return 1
    return limit if limit > 0 else None


def adjustment_of(options: SearchOptions | None) -> MatchAdjustmentOptions | None:
    """Get how the matches of a target are to be adjusted, None if they are not.

    Raises:
        ValueError: If the target position is not a known one
    """
    given: MatchAdjustment | None = options.adjustment if options else None
    if given is None:
        return None
    offset = given.target_offset
    return MatchAdjustmentOptions(
        target_position=_position(given.target_position),
        target_offset=Location(offset.x, offset.y) if offset else None,
        add_w=given.add_w or 0,
        add_h=given.add_h or 0,
        absolute_w=-1 if given.absolute_w is None else given.absolute_w,
        absolute_h=-1 if given.absolute_h is None else given.absolute_h,
        add_x=given.add_x or 0,
        add_y=given.add_y or 0,
    )


def _position(name: str | None) -> Position | None:
    """Get a position by its name, in any case and with or without separators."""
    if name is None:
        return None
    plain = name.upper().replace("_", "").replace("-", "").replace(" ", "")
    if plain in ("CENTER", "CENTRE", "MIDDLE"):
        plain = "MIDDLEMIDDLE"
    try:
        return Position.from_name(PositionName(plain))
    except ValueError:
        known = ", ".join(position.value for position in PositionName)
        raise ValueError(
            f"Unknown targetPosition {name!r}: use CENTER or one of {known}"
        ) from None
