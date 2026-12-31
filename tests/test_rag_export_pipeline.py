"""A library export is found again by the runtime finder, and is incremental.

The embedding models are stood in for. The export pipeline, the vector database
and the finder's choice of database are real.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from qontinui.rag import export
from qontinui.rag.runtime import RuntimeElementFinder
from qontinui.rag.vector_db import RAGIndex

SIZES = {name: config["size"] for name, config in RAGIndex.VECTOR_CONFIGS.items()}


class FakeTextEmbedder:
    model_version = "text-1"

    def batch_encode(self, texts: list[str], **_: Any) -> list[list[float]]:
        return [[0.1] * SIZES["text_embedding"] for _ in texts]


class FakeImageEmbedder:
    dinov2_version = "dinov2-1"

    def __init__(self) -> None:
        self.images: list[Image.Image] = []

    def batch_encode(self, images: list[Image.Image]) -> dict[str, list[list[float]]]:
        self.images += images
        return {
            "clip": [[0.2] * SIZES["clip_embedding"] for _ in images],
            "dinov2": [[0.3] * SIZES["dinov2_embedding"] for _ in images],
        }

    def get_model_versions(self) -> dict[str, str]:
        return {"clip": "clip-1", "dinov2": self.dinov2_version}


@pytest.fixture
def pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(export, "TextEmbedder", FakeTextEmbedder)
    monkeypatch.setattr(export, "HybridImageEmbedder", FakeImageEmbedder)
    screenshots = tmp_path / "project" / "screenshots"
    screenshots.mkdir(parents=True)
    Image.new("RGB", (40, 40), "blue").save(screenshots / "s.png")
    return export.ConfigExportPipeline(tmp_path)


def element(element_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": element_id,
        "bbox": [0, 0, 20, 10],
        "screenshot_path": "s.png",
        **extra,
    }


async def run(pipeline, *elements: dict[str, Any], **kwargs: Any):
    result = await pipeline.export(
        {"elements": list(elements)}, "project", **kwargs
    )
    assert result.success, result.error
    return result


async def indexed(tmp_path: Path) -> dict[str, Any]:
    """Return what the finder of the exported project sees, by element ID."""
    finder = RuntimeElementFinder(tmp_path, "project")
    try:
        return {e.id: e for e in await finder.index.list_all_elements()}
    finally:
        finder.db.close()


async def test_the_finder_opens_the_exported_database(pipeline, tmp_path: Path):
    await run(pipeline, element("btn_login"))

    finder = RuntimeElementFinder(tmp_path, "project")
    try:
        found = await finder.index.get_element("btn_login")
    finally:
        finder.db.close()

    assert found is not None
    assert found.id == "btn_login"


async def test_screenshots_are_cropped_from_the_project_directory(pipeline):
    await run(pipeline, element("a"))

    (crop,) = pipeline.image_embedder.images
    assert crop.size == (20, 10)
    assert crop.convert("RGB").getpixel((0, 0)) == (0, 0, 255)


async def test_only_new_and_changed_elements_are_embedded_again(pipeline):
    await run(pipeline, element("a"), element("b"))

    again = await run(pipeline, element("a"), element("b"))
    changed = await run(
        pipeline, element("a"), element("b", semantic_action="submit")
    )

    assert (again.elements_embedded, again.elements_unchanged) == (0, 2)
    assert (changed.elements_embedded, changed.elements_unchanged) == (1, 1)


async def test_a_new_screenshot_under_the_same_name_is_embedded(
    pipeline, tmp_path: Path
):
    await run(pipeline, element("a"))
    Image.new("RGB", (40, 40), "red").save(
        tmp_path / "project" / "screenshots" / "s.png"
    )

    assert (await run(pipeline, element("a"))).elements_embedded == 1


async def test_another_model_version_embeds_everything_again(pipeline):
    await run(pipeline, element("a"))
    pipeline.image_embedder.dinov2_version = "dinov2-2"

    assert (await run(pipeline, element("a"))).elements_embedded == 1


async def test_force_reembed_embeds_unchanged_elements(pipeline):
    await run(pipeline, element("a"))

    assert (await run(pipeline, element("a"), force_reembed=True)).elements_embedded


async def test_a_removed_element_leaves_the_index(pipeline, tmp_path: Path):
    await run(pipeline, element("a"), element("b"))

    await run(pipeline, element("a"))

    assert list(await indexed(tmp_path)) == ["a"]


async def test_the_element_threshold_is_kept_only_when_set(
    pipeline, tmp_path: Path
):
    await run(pipeline, element("own", similarity_threshold=0.9), element("none"))

    elements = await indexed(tmp_path)

    assert elements["own"].similarity_threshold == 0.9
    assert elements["none"].similarity_threshold is None
