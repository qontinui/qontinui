"""The images of a configuration are looked up and saved by their own ID."""

import base64
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from qontinui.json_executor.config_parser import ConfigParser, QontinuiConfig


def _image(image_id: str, **fields: Any) -> dict[str, Any]:
    return {
        "id": image_id,
        "name": f"{image_id}.png",
        "data": base64.b64encode(image_id.encode()).decode(),
        "format": "png",
        "width": 100,
        "height": 50,
        "hash": "",
    } | fields


def _state(state_id: str, **state_images: list[str]) -> dict[str, Any]:
    """A state whose StateImages have one pattern for each image ID given."""
    return {
        "id": state_id,
        "name": state_id,
        "stateImages": [
            {
                "id": state_image_id,
                "name": state_image_id,
                "patterns": [{"imageId": image_id} for image_id in image_ids],
            }
            for state_image_id, image_ids in state_images.items()
        ],
    }


def _config(images: list[str], *states: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": "2.0.0",
        "metadata": {"name": "Test Config"},
        "images": [_image(image_id) for image_id in images],
        "states": list(states),
        "workflows": [],
        "transitions": [],
    }


@pytest.mark.parametrize(
    "states",
    [
        pytest.param([], id="no-states"),
        pytest.param([_state("s", button=["light", "dark"])], id="two-variations"),
        pytest.param(
            [_state("s", button=["light"]), _state("t", icon=["light"])], id="shared"
        ),
        pytest.param([_state("s", button=[])], id="no-patterns"),
        pytest.param([_state("s", button=["missing"])], id="missing-image"),
    ],
)
def test_image_map_holds_one_entry_per_image(states: list[dict[str, Any]]):
    """A StateImage ID there would hide all but one of its images."""
    config = QontinuiConfig.model_validate(_config(["light", "dark"], *states))
    assert config.image_map == {image.id: image for image in config.images}
    assert set(config.image_map) == {"light", "dark"}


def test_every_pattern_keeps_the_image_it_names():
    config = QontinuiConfig.model_validate(
        _config(["light", "dark"], _state("s", button=["light", "dark"]))
    )
    [state_image] = config.states[0].identifying_images
    assert [p.image_id for p in state_image.patterns] == ["light", "dark"]


@pytest.fixture
def parser() -> Iterator[ConfigParser]:
    parser = ConfigParser()
    yield parser
    parser.cleanup()


def _saved(parser: ConfigParser, *images: dict[str, Any]) -> list[Path]:
    """The files the images are saved to, each checked to hold its own data."""
    config = parser.parse_config(_config([]) | {"images": list(images)})
    paths = []
    for image in config.images:
        assert image.file_path is not None, f"{image.id} was not saved"
        path = Path(image.file_path)
        assert path.read_bytes() == base64.b64decode(image.data)
        assert path.resolve().parent == parser.image_manager.temp_dir.resolve()
        paths.append(path)
    return paths


def test_images_with_one_name_are_saved_to_two_files(parser: ConfigParser):
    paths = _saved(
        parser, _image("light", name="button.png"), _image("dark", name="button.png")
    )
    assert len(set(paths)) == 2


@pytest.mark.parametrize("field", ["name", "id"])
@pytest.mark.parametrize("place", ["../escaped.png", "sub/inside.png", "{tmp}/abs.png"])
def test_an_image_is_saved_inside_the_directory(
    parser: ConfigParser, tmp_path: Path, field: str, place: str
):
    place = place.format(tmp=tmp_path)
    _saved(parser, _image("light") | {field: place})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "image_format, suffix",
    [("png", ".png"), ("JPG", ".jpg"), ("", ".png"), ("x/../../y", ".png")],
)
def test_the_file_has_an_image_extension(
    parser: ConfigParser, image_format: str, suffix: str
):
    [path] = _saved(parser, _image("light", format=image_format))
    assert path.suffix == suffix
