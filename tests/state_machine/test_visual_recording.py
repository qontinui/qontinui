"""The visual recorder keeps one snapshot of a screen that does not change."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from PIL import Image

from qontinui.hal.services.paired_capture import PairedCaptureResult
from qontinui.state_machine.visual_recording import VisualRecordingSession


def test_unreadable_screens_do_not_pile_up():
    captures = MagicMock()
    captures.capture = AsyncMock(
        side_effect=[
            PairedCaptureResult(
                screenshot=Image.new("RGB", (64, 48)), content_hash=content_hash
            )
            for content_hash in ("menu", "", "", "", "menu")
        ]
    )
    recording = VisualRecordingSession(captures)

    async def take() -> list[str]:
        return [await recording._take_capture() for _ in range(5)]

    menu, unreadable, *repeated, menu_again = asyncio.run(take())
    assert repeated == [unreadable, unreadable]
    assert len({menu, unreadable, menu_again}) == 3
