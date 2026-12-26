"""List of matches that knows whether the search was cut short."""

from collections.abc import Iterable


class MatchList[T](list[T]):
    """The matches of a search, and whether it stopped at a limit.

    It is an ordinary list in every other way, so code that expects a plain
    list of matches keeps working. Slicing or copying it gives a plain list.

    Attributes:
        limit_reached: True if the search stopped at its limit and there are
            more matches. The best ones are in the list, but its length
            is then not the number of matches on the screen.
    """

    def __init__(self, matches: Iterable[T] = (), limit_reached: bool = False) -> None:
        """Initialize with matches.

        Args:
            matches: Matches to hold
            limit_reached: Whether the search stopped at a limit
        """
        super().__init__(matches)
        self.limit_reached = limit_reached


def is_cut_short(matches: object) -> bool:
    """Whether the search that returned these matches stopped at a limit.

    Args:
        matches: What a matcher returned. A plain list was not cut short.

    Returns:
        True if there may be more matches than are listed
    """
    return bool(getattr(matches, "limit_reached", False))
