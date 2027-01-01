"""Which monitor the system calls the main one, read from a monitor list of MSS."""

from collections.abc import Mapping, Sequence
from typing import Any


def marked_primary(mss_monitors: Sequence[Mapping[str, Any]]) -> int | None:
    """Get the 0-based index of the monitor that the system marks as the main one.

    MSS passes the mark on where the system has one. It leaves it out on macOS and
    where RandR cannot tell, and RandR may also mark no monitor at all.

    Args:
        mss_monitors: ``sct.monitors``, whose first entry is the virtual desktop

    Returns:
        The index among the physical monitors, None if none is marked
    """
    for index, monitor in enumerate(mss_monitors[1:]):
        if monitor.get("is_primary"):
            return index
    return None
