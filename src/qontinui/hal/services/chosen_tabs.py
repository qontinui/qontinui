"""Which browser tabs a run has chosen."""

# The backend, and the host, port and tab address for a browser page
TabKey = tuple[str, str, int, str | None]


class ChosenTabs:
    """The browser tabs that a run uses, for all captures that belong to it.

    A choice is kept for each backend, host, port and wanted address. The host counts as
    it is written, so localhost and 127.0.0.1 are two browsers here even when they are
    one: a second browser on the same port can listen on another address of the computer.
    """

    def __init__(self) -> None:
        self._ids: dict[TabKey, str] = {}
        self._closed: set[TabKey] = set()

    def get(self, key: TabKey) -> str | None:
        """Get the id of the tab in use, for the tab_id of a capture."""
        return self._ids.get(key)

    def set(self, key: TabKey, tab_id: str) -> None:
        """Keep the tab that a capture connected to."""
        self._ids[key] = tab_id
        self._closed.discard(key)

    def note_closed(self, key: TabKey, tab_id: str) -> None:
        """Record that an action failed because this tab was closed.

        Without effect when another one has been chosen since.
        """
        if self._ids.get(key) == tab_id:
            self._closed.add(key)

    def was_closed(self, key: TabKey) -> bool:
        """Tell whether an action already failed because the tab in use was closed."""
        return key in self._closed
