"""Which browser tabs a run has chosen."""


class ChosenTabs:
    """The browser tabs that a run uses, for all captures that belong to it.

    A choice is kept for each host, port and wanted address. The names of this computer
    are one host.
    """

    def __init__(self) -> None:
        self._ids: dict[tuple[str, int, str | None], str] = {}
        # The id of a closed tab -> the action that found it closed
        self._found_closed_by: dict[str, object] = {}

    def get(self, host: str, port: int, wanted: str | None) -> str | None:
        """Get the id of the tab in use, for the tab_id of a capture."""
        return self._ids.get((_one_name(host), port, wanted))

    def set(self, host: str, port: int, wanted: str | None, tab_id: str) -> None:
        """Keep the tab that a capture connected to."""
        self._ids[_one_name(host), port, wanted] = tab_id

    def note_closed(self, tab_id: str, action: object) -> None:
        """Record that an action failed because its tab was closed.

        Args:
            tab_id: The id of the closed tab
            action: Any object that stands for the action and for no other
        """
        self._found_closed_by[tab_id] = action

    def may_replace(self, tab_id: str | None, action: object) -> bool:
        """Tell whether an action before this one already failed because of the closed tab."""
        found_by = self._found_closed_by.get(tab_id) if tab_id else None
        return found_by is not None and found_by is not action


def _one_name(host: str) -> str:
    name = host.lower()
    return "localhost" if name in ("127.0.0.1", "::1", "[::1]") else name
