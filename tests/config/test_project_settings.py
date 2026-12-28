"""The settings of a project are read from its .env file."""

from pathlib import Path

import pytest

from qontinui.actions.find import FindOptions


def test_a_setting_that_no_longer_exists_does_not_hide_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    settings = "QONTINUI_SIMILARITY_THRESHOLD=0.95\nQONTINUI_TIMEOUT=30\n"
    tmp_path.joinpath(".env").write_text(settings, "utf-8")
    monkeypatch.delenv("QONTINUI_SIMILARITY_THRESHOLD", raising=False)
    monkeypatch.chdir(tmp_path)
    assert FindOptions().similarity == 0.95
