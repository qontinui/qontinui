"""Which search options have an effect on what is searched for."""

from ..config.models.search import SearchOptions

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
    "place": set[str](),
}


def options_without_effect(
    options: SearchOptions | None, kind: str, *, waits: bool = False
) -> str | None:
    """Say which of the given options are ignored.

    Args:
        options: Options of a target or action
        kind: What is searched for: "image", "state" (its images), "text"
            or "place", which is not searched for itself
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
    unused = sorted(names - _WITH_EFFECT[kind])
    strategy = options.strategy and options.strategy.value
    if kind == "image" and strategy in ("ALL", "EACH"):
        unused.append(f"the strategy {strategy}, which acts as FIRST")
    if not unused:
        return None
    return f"search options without effect: {', '.join(unused)}"
