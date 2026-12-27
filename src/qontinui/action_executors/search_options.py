"""What the search options of a target mean for what is searched for."""

from collections.abc import Sequence

from ..config.models.search import SearchOptions
from ..find.filters import NMSFilter
from ..find.match import Match

_ON_STATES = {
    "capture_image",
    "pattern.scale_invariant",
    "pattern.use_edges",
    "pattern.use_grayscale",
    "search_regions",
    "similarity",
}
_ON_IMAGES = _ON_STATES | {"max_matches", "strategy"}
_ON_TEXTS = {"max_matches", "search_regions"}

_WITH_EFFECT = {
    "image": _ON_IMAGES,
    "state": _ON_STATES,
    "text": _ON_TEXTS,
    "element": {"max_matches"},
    "place": set[str](),
}


def options_without_effect(
    options: SearchOptions | None, kind: str, *, waits: bool = False
) -> str | None:
    """Say which of the given options are ignored.

    Args:
        options: Options of a target or action
        kind: What is searched for: "image", "state" (its images), "text",
            "element" (of an accessibility tree) or "place", which is not
            searched for itself
        waits: Whether what is searched for is waited for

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
        if kind in ("image", "text"):
            names -= {"min_matches"}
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
