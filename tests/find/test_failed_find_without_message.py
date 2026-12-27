"""A find that failed says so, even if its exception has no message."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from qontinui.actions.find.find_options import FindOptions
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.model.element import Pattern


def pattern(name: str) -> Pattern:
    pixels = np.random.default_rng(1).integers(0, 255, (20, 30, 3), dtype=np.uint8)
    return Pattern(
        id=name,
        name=name,
        pixel_data=pixels,
        mask=np.ones((20, 30), dtype=np.uint8),
    )


def finder(error: BaseException) -> RealFindImplementation:
    implementation = RealFindImplementation()
    implementation.screenshot_provider = MagicMock()
    implementation.screenshot_provider.capture.side_effect = error
    return implementation


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (MemoryError(), "MemoryError"),
        (RuntimeError("no screen"), "no screen"),
    ],
)
def test_the_error_of_a_failed_find_is_never_empty(
    error: Exception, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    implementation = finder(error)
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        implementation,
        "_emit_image_recognition_event",
        lambda **event: events.append(event),
    )

    [result] = asyncio.run(implementation.execute([pattern("button")], FindOptions()))

    assert not result.found
    assert result.debug_data == {"error": expected}
    assert events[-1]["debug_data"] == {"error": expected}


def test_an_error_that_escapes_a_single_find_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    implementation = finder(MemoryError())

    async def singles(*_: Any) -> list[BaseException]:
        return [MemoryError()]

    monkeypatch.setattr(implementation, "_execute_singles", singles)

    [result] = asyncio.run(implementation.execute([pattern("button")], FindOptions()))

    assert result.debug_data == {"error": "MemoryError"}
