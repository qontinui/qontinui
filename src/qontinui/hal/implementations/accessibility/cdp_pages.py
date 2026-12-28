"""Which of the open tabs of a browser is meant."""

import re
from typing import Any
from urllib.parse import urlsplit

_EXTENSION = "chrome-extension://"

# What the messages call a text that they do not repeat
_THE_TEXT = "the text in cdpPageUrl or accessibility_cdp_page_url"

# A user name and password before the host. When there is a password, it may hold a
# / ? or # that was not encoded; the digits of a port are none
_USER = re.compile(r"^([^/?#;]*//)(?:[^/?#]*|[^/?#@:\[]*:(?!\d*[/?#])[^@]*)@")

# How much of an address, and how many of them, a message shows
_LONGEST_SHOWN = 120
_MOST_LISTED = 20


class UnclearTabError(RuntimeError):
    """The open tabs do not tell which one is meant."""


class ClosedTabError(UnclearTabError):
    """The tab that was used before is closed."""


class NoMatchingTabError(UnclearTabError):
    """No open tab has the address that is meant; one that is opening may get it."""


def shown(address: str) -> str:
    """Shorten an address for a message or a log, leaving out what can be a secret.

    That is a user name and password, and all from the first ? # or ; on.
    """
    start, mark, rest = _parts(address)
    if len(start) > _LONGEST_SHOWN:
        return f"{start[:_LONGEST_SHOWN]}…"
    return start + mark + ("…" if rest else "")


def shows_no_secret(wanted: str) -> bool:
    """Tell whether shown() leaves nothing secret of what a user wrote as an address.

    Any other text can be a part of the query, as "token=…".
    """
    return re.match(r"/|[a-z][a-z0-9+.-]*://", wanted, re.IGNORECASE) is not None


def _parts(address: str) -> tuple[str, str, str]:
    """Split an address at its first ? # or ; without user name and password."""
    address = _USER.sub(r"\1", address)
    found = re.search("[?#;]", address)
    if found is None:
        return address, "", ""
    return address[: found.start()], found[0], address[found.end() :]


def choose_tab(
    targets: list[dict[str, Any]],
    wanted: str | int | None,
    known_id: str | None = None,
    *,
    may_replace: bool = False,
) -> dict[str, Any] | None:
    """Choose the tab to connect to.

    Args:
        targets: What the browser lists under /json. A page that it loads in advance is
            not in there
        wanted: The address of the tab, or a text in the address of only that tab; its
            place among the tabs; or None for the only one
        known_id: The tab that was used before for the same wish. It is taken wherever it
            has gone to since, unless a place is wanted
        may_replace: Whether to choose again when the known tab is closed

    Returns:
        The tab, or None when no tab is open and none was named or used before

    Raises:
        ClosedTabError: If the known tab is closed and must not be replaced
        UnclearTabError: If that is not exactly one tab
    """
    tabs = [target for target in targets if _is_tab(target, wanted)]
    if isinstance(wanted, int):
        if 0 <= wanted < len(tabs):
            return tabs[wanted]
        raise UnclearTabError(f"There is no browser tab with the index {wanted}. {_listed(tabs)}")

    if known_id is not None:
        for target in targets:
            if target.get("type") == "page" and target["id"] == known_id:
                return target
        if not may_replace:
            raise ClosedTabError(f"The browser tab that was used is closed. {_listed(tabs)}")
    if wanted is None:
        if len(tabs) > 1:
            raise UnclearTabError(
                "Several browser tabs are open. Name the one that is meant with "
                f"cdpPageUrl. {_listed(tabs)}"
            )
        return tabs[0] if tabs else None

    text = f"'{shown(wanted)}'" if shows_no_secret(wanted) else _THE_TEXT
    matching = [tab for tab in tabs if tab["url"] == wanted] or [
        tab for tab in tabs if wanted in tab["url"]
    ]
    if not matching:
        raise NoMatchingTabError(f"No open browser tab has {text} in its address. {_listed(tabs)}")
    if len(matching) > 1:
        raise UnclearTabError(
            f"{len(matching)} open browser tabs match {text}. "
            "Name more of the address of the one that is meant. "
            f"{_listed(matching + [tab for tab in tabs if tab not in matching])}"
        )
    return matching[0]


def _is_tab(target: dict[str, Any], wanted: str | int | None) -> bool:
    if target.get("type") != "page":
        return False
    url = target.get("url", "")
    if url.startswith(_EXTENSION):
        return isinstance(wanted, str) and wanted.startswith(_EXTENSION)
    address = urlsplit(url)
    # The latter are parts of the browser's own window, such as its tab search
    return address.scheme != "devtools" and not address.netloc.endswith(".top-chrome")


def _listed(tabs: list[dict[str, Any]]) -> str:
    """List tabs for a message, those that matter most first."""
    if not tabs:
        return "No tab is open."
    lines = [shown(tab["url"]) for tab in tabs[:_MOST_LISTED]]
    if left_out := len(tabs) - len(lines):
        lines.append(f"and {left_out} more")
    return "Open tabs:" + "".join(f"\n  {line}" for line in lines) + _why_alike(tabs)


def _why_alike(tabs: list[dict[str, Any]]) -> str:
    """Tell what is left out of tabs that look the same but are not."""
    alike: dict[str, set[str]] = {}
    for tab in tabs:
        alike.setdefault(shown(tab["url"]), set()).add(tab["url"])
    different = [addresses for addresses in alike.values() if len(addresses) > 1]
    if not different:
        return ""
    # With the user name, which may be the difference
    is_after_mark = all(
        len({address.removesuffix(_parts(address)[2]) for address in same}) == 1
        for same in different
    )
    where = "after the ?, # or ;" if is_after_mark else "in what is left out here"
    return (
        f"\nSome of them look the same, as they differ only {where}. Name enough of that part too."
    )
