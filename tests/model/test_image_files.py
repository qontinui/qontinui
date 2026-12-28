"""An image that was read from a file leaves the file closed."""

import builtins
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image as PILImage

from qontinui.diagnostics.image_loader import ImageLoader
from qontinui.mock.mock_capture import MockCapture
from qontinui.model.element import Image


def read_image(path: Path) -> PILImage.Image | None:
    return Image.from_file(path).pil_image


def read_cached_screenshot(path: Path) -> PILImage.Image | None:
    return MockCapture(screenshot_dir=str(path.parent))._load_from_cache(path.name)


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The files that were opened, which are open until something closes them."""
    files: list[Any] = []
    real_open = builtins.open

    def recorded(*args: Any, **kwargs: Any) -> Any:
        files.append(real_open(*args, **kwargs))
        return files[-1]

    monkeypatch.setattr(builtins, "open", recorded)
    return files


def write_image(folder: Path, mode: str) -> Path:
    path = folder / "image.png"
    pixels = np.array([[[9, 9, 9], [1, 2, 3]]], dtype=np.uint8)
    PILImage.fromarray(pixels).convert(mode).save(path)
    return path


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
@pytest.mark.parametrize("read", [read_image, read_cached_screenshot])
def test_reading_an_image_closes_its_file(
    tmp_path: Path,
    opened: list[Any],
    read: Callable[[Path], PILImage.Image | None],
    mode: str,
) -> None:
    path = write_image(tmp_path, mode)
    opened.clear()

    image = read(path)

    # Before anything looks at the pixels: that alone would close the file
    assert opened
    assert all(file.closed for file in opened)
    assert image is not None
    assert image.convert("RGB").getpixel((1, 0)) == (1, 2, 3)


def test_diagnosing_an_image_closes_its_file(tmp_path: Path, opened: list[Any]) -> None:
    path = write_image(tmp_path, "RGB")
    opened.clear()

    assert ImageLoader().load_image(str(path)).image_dimensions == (2, 1)

    assert opened
    assert all(file.closed for file in opened)
