"""Mouse.scroll passes both scroll directions on, in mock and in live mode."""

from __future__ import annotations

import pytest

from qontinui.mock.mock_input import MockInput
from qontinui.mock.mock_mode_manager import MockModeManager
from qontinui.wrappers.mouse import Mouse


@pytest.mark.parametrize("mock_mode", [True, False])
@pytest.mark.parametrize(
    "clicks, options, horizontal",
    [(3, {}, 0), (0, {"horizontal_clicks": 2}, 2), (0, {"horizontal_clicks": -2}, -2)],
)
def test_scroll_passes_on_the_clicks_of_both_directions(
    monkeypatch: pytest.MonkeyPatch,
    mock_mode: bool,
    clicks: int,
    options: dict[str, int],
    horizontal: int,
):
    used, unused = MockInput(), MockInput()
    monkeypatch.setattr(MockModeManager, "is_mock_mode", lambda: mock_mode)
    monkeypatch.setattr(Mouse, "_mock_input", used if mock_mode else unused)
    monkeypatch.setattr(Mouse, "_controller", unused if mock_mode else used)

    assert Mouse.scroll(clicks, **options) is True

    [scroll] = used.get_action_history()
    assert (scroll["clicks"], scroll["horizontal_clicks"]) == (clicks, horizontal)
    assert unused.get_action_history() == []
