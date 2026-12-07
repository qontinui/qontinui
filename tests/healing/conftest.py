"""Healing tests never reach a live Aria endpoint.

``HealingConfig.from_env()`` auto-enables Aria in development when something on
127.0.0.1:8100 lists the model, so a box that runs llama-swap there would send real
requests from tests that build a default ``VisionHealer``. Tests that exercise
``from_env`` set their own environment and override this.
"""

import pytest


@pytest.fixture(autouse=True)
def _no_live_aria_endpoint(monkeypatch):
    monkeypatch.setenv("QONTINUI_ARIA_UI_ENABLED", "false")
