"""A library export is found again by the runtime finder, and is incremental.

The embedding models are stood in for. The export pipeline, the vector database
and the finder's choice of database are real.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from qontinui.rag import export
from qontinui.rag.embeddings.text import TextDescriptionGenerator
from qontinui.rag.models import GUIElementChunk
from qontinui.rag.runtime import RuntimeElementFinder
from qontinui.rag.segment_vectorizer import SegmentVector, SegmentVectorizer
from qontinui.rag.vector_db import RAGIndex

SIZES = {name: config["size"] for name, config in RAGIndex.VECTOR_CONFIGS.items()}


class FakeTextEmbedder:
    model_version = "text-1"

    def batch_encode(self, texts: list[str], **_: Any) -> list[list[float]]:
        return [[0.1] * SIZES["text_embedding"] for _ in texts]


def clip_vector(image: Image.Image) -> list[float]:
    """Return a vector that says which colour the image is."""
    red, _, blue = image.convert("RGB").getpixel((0, 0))
    half = SIZES["clip_embedding"] // 2
    return [float(red > blue)] * half + [float(blue >= red)] * half


def is_red(vector: list[float]) -> bool:
    return vector[0] > vector[-1]


class FakeImageEmbedder:
    dinov2_version = "dinov2-1"

    def __init__(self) -> None:
        self.images: list[Image.Image] = []

    def batch_encode(self, images: list[Image.Image]) -> dict[str, list[list[float]]]:
        self.images += images
        return {
            "clip": [clip_vector(image) for image in images],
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


def paint(tmp_path: Path, colour: str) -> None:
    Image.new("RGB", (40, 40), colour).save(
        tmp_path / "project" / "screenshots" / "s.png"
    )


async def test_only_new_and_changed_elements_are_embedded_again(
    pipeline, tmp_path: Path
):
    await run(pipeline, element("a"), element("b"))

    again = await run(pipeline, element("a"), element("b"))
    changed = await run(pipeline, element("a"), element("b", semantic_action="submit"))

    assert (again.elements_embedded, again.elements_unchanged) == (0, 2)
    assert (changed.elements_embedded, changed.elements_unchanged) == (1, 1)
    assert (await indexed(tmp_path))["b"].semantic_action == "submit"


async def test_a_new_screenshot_under_the_same_name_is_embedded(
    pipeline, tmp_path: Path
):
    await run(pipeline, element("a"))
    paint(tmp_path, "red")

    await run(pipeline, element("a"))

    assert is_red((await indexed(tmp_path))["a"].image_embedding)


@pytest.mark.parametrize("cause", ["model version", "force_reembed"])
async def test_everything_is_embedded_again(pipeline, cause: str):
    await run(pipeline, element("a"))
    if cause == "model version":
        pipeline.image_embedder.dinov2_version = "dinov2-2"

    await run(pipeline, element("a"), force_reembed=cause == "force_reembed")

    assert len(pipeline.image_embedder.images) == 2


async def test_a_missing_screenshot_keeps_what_is_indexed(pipeline, tmp_path: Path):
    await run(pipeline, element("a"))
    screenshot = tmp_path / "project" / "screenshots" / "s.png"
    screenshot.unlink()

    await run(pipeline, element("a", semantic_action="submit"), element("new"))
    elements = await indexed(tmp_path)

    assert elements["a"].semantic_action == "submit"
    assert elements["a"].image_embedding is not None
    assert elements["new"].image_embedding is None
    assert elements["new"].text_embedding is not None

    paint(tmp_path, "red")
    await run(pipeline, element("a"), element("new"))

    assert all(is_red(e.image_embedding) for e in (await indexed(tmp_path)).values())


async def test_an_export_after_a_failed_write_restores_the_index(
    pipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    await run(pipeline, element("a"), element("b"))

    async def fail(*_: Any) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        # Fails after the removed element "b" is gone from the index
        delete = RAGIndex.delete_elements_except

        async def delete_then_fail(self: RAGIndex, ids: list[str]) -> None:
            await delete(self, ids)
            await fail()

        patch.setattr(RAGIndex, "delete_elements_except", delete_then_fail)
        failed = await pipeline.export({"elements": [element("a")]}, "project")

    await run(pipeline, element("a"), element("b"))

    assert not failed.success
    assert sorted(await indexed(tmp_path)) == ["a", "b"]


async def test_a_removed_element_leaves_the_index(pipeline, tmp_path: Path):
    await run(pipeline, element("a"), element("b"))
    # As after an export that saved no hashes, or with the metadata lost
    (tmp_path / "project" / "metadata.json").unlink()

    await run(pipeline, element("a"))

    assert list(await indexed(tmp_path)) == ["a"]


@pytest.mark.parametrize("fail_first", [False, True], ids=["", "after failure"])
async def test_only_vectors_of_unchanged_models_are_kept(
    pipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_first: bool
):
    await run(pipeline, element("a"))
    (tmp_path / "project" / "screenshots" / "s.png").unlink()
    pipeline.image_embedder.dinov2_version = "dinov2-2"

    if fail_first:

        async def fail(*_: Any) -> None:
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(RAGIndex, "index_elements", fail)
            assert not (
                await pipeline.export({"elements": [element("a")]}, "project")
            ).success

    await run(pipeline, element("a"))
    kept = (await indexed(tmp_path))["a"]

    assert kept.image_embedding is not None
    assert kept.dinov2_embedding is None


async def test_a_new_text_model_keeps_the_image_vectors(
    pipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    await run(pipeline, element("a"))
    (tmp_path / "project" / "screenshots" / "s.png").unlink()
    monkeypatch.setattr(pipeline.text_embedder, "model_version", "text-2")

    await run(pipeline, element("a"))
    kept = (await indexed(tmp_path))["a"]

    assert kept.image_embedding is not None
    assert kept.dinov2_embedding is not None


async def test_exporting_while_a_finder_is_open_changes_nothing(
    pipeline, tmp_path: Path
):
    await run(pipeline, element("a"))
    finder = RuntimeElementFinder(tmp_path, "project")

    refused = await pipeline.export({"elements": [element("a")]}, "project")
    finder.db.close()

    assert not refused.success
    assert (await run(pipeline, element("a"))).elements_unchanged == 1


@pytest.mark.parametrize(
    "ids",
    [("a", "a"), ("0000000a-0000-0000-0000-000000000000",) * 2],
    ids=["text", "uuid"],
)
async def test_duplicate_element_ids_are_refused(pipeline, ids: tuple[str, str]):
    first, second = ids
    result = await pipeline.export(
        {"elements": [element(first), element(second.upper() if "-" in second else second)]},
        "project",
    )

    assert not result.success
    assert "Duplicate element IDs" in result.error


async def test_an_integer_id_is_exported_as_a_string(pipeline, tmp_path: Path):
    await run(pipeline, {**element("x"), "id": 7})

    assert (await run(pipeline, {**element("x"), "id": 7})).elements_unchanged == 1
    assert list(await indexed(tmp_path)) == ["7"]


async def test_name_metadata_and_threshold_are_kept(pipeline, tmp_path: Path):
    await run(
        pipeline,
        element("own", name="Sign in", metadata={"k": 1}, similarity_threshold=0.9),
        element("none"),
    )

    elements = await indexed(tmp_path)

    assert elements["own"].name == "Sign in"
    assert elements["own"].metadata == {"k": 1}
    assert elements["own"].similarity_threshold == 0.9
    assert elements["none"].similarity_threshold is None


def test_the_description_names_the_element(pipeline):
    described = pipeline._generate_description(element("a", name="Sign in"))

    assert described == "element named Sign in"


def test_null_fields_are_left_out_of_the_description(pipeline):
    described = pipeline._generate_description(
        element("a", name=None, parent_region=None, semantic_action=None)
    )

    assert described == "element"


async def test_null_text_fields_are_indexed_as_empty(pipeline, tmp_path: Path):
    await run(
        pipeline, element("a", name=None, source_app=None, semantic_action=None)
    )

    indexed_element = (await indexed(tmp_path))["a"]

    assert indexed_element.name == ""
    assert indexed_element.source_app == ""
    assert indexed_element.semantic_action == ""


async def test_an_element_described_otherwise_is_embedded_again(
    pipeline, monkeypatch: pytest.MonkeyPatch
):
    await run(pipeline, element("a"))
    monkeypatch.setattr(pipeline, "_generate_description", lambda _: "otherwise")

    assert (await run(pipeline, element("a"))).elements_embedded == 1


async def test_a_match_carries_the_name_and_metadata(pipeline, tmp_path: Path):
    await run(pipeline, element("a", name="Sign in", metadata={"k": 1}))

    class Vectorizer:
        def vectorize_screenshot(self, *_: Any, **__: Any) -> list[SegmentVector]:
            return [
                SegmentVector(
                    mask=np.ones((10, 20)),
                    bbox=(0, 0, 20, 10),
                    image_embedding=clip_vector(Image.new("RGB", (1, 1), "blue")),
                )
            ]

        find_matches = SegmentVectorizer().find_matches

    class Embedder:
        def encode_query(self, _: str) -> list[float]:
            return [0.1] * SIZES["text_embedding"]

    finder = RuntimeElementFinder(tmp_path, "project")
    finder._segment_vectorizer = Vectorizer()
    finder.embedder = Embedder()
    try:
        (found,) = await finder.find_element("sign in", Image.new("RGB", (40, 40)))
    finally:
        finder.close()

    assert found.metadata["name"] == "Sign in"
    assert found.metadata["element_metadata"] == {"k": 1}
    # Closed, so the project can be exported again
    await run(pipeline, element("a"))


def test_a_generated_description_names_the_element():
    described = TextDescriptionGenerator().generate(
        GUIElementChunk(id="a", name="Sign in")
    )

    assert described == "unknown named Sign in"
