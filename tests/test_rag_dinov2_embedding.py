"""The DINOv2 vector reaches the ``dinov2_embedding`` slot of the RAG index."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

from qontinui.rag.embeddings import DINOv2Embedder
from qontinui.rag.export import ConfigExportPipeline
from qontinui.rag.models import GUIElementChunk
from qontinui.rag.vector_db import QdrantLocalDB, RAGIndex

DINOV2_SIZE = RAGIndex.VECTOR_CONFIGS["dinov2_embedding"]["size"]


def test_default_dinov2_model_matches_the_index_vector_size():
    model_name = inspect.signature(DINOv2Embedder).parameters["model_name"].default

    assert DINOv2Embedder._MODEL_CONFIGS[model_name]["embed_dim"] == DINOV2_SIZE


def test_export_keeps_the_dinov2_embedding_in_the_qdrant_point():
    chunk = ConfigExportPipeline._element_dict_to_chunk(
        None,  # type: ignore[arg-type]  # the method reads no instance state
        {"id": "e1"},
        "a button",
        [0.1],
        [0.2],
        [0.3],
    )

    point = chunk.to_qdrant_point()

    assert point["vector"] == {
        "text_embedding": [0.1],
        "clip_embedding": [0.2],
        "dinov2_embedding": [0.3],
    }
    assert "dinov2_embedding" not in point["payload"]


def test_a_dinov2_vector_is_not_read_back_as_the_clip_vector():
    point = SimpleNamespace(payload={"id": "e1"}, vector={"dinov2_embedding": [0.3]})

    chunk = GUIElementChunk.from_qdrant_point(point)

    assert chunk.dinov2_embedding == [0.3]
    assert chunk.image_embedding is None


def test_dict_round_trip_keeps_the_dinov2_embedding():
    chunk = GUIElementChunk(id="e1", dinov2_embedding=[0.3])

    assert GUIElementChunk.from_dict(chunk.to_dict()).dinov2_embedding == [0.3]


async def test_search_and_get_return_the_indexed_embeddings(tmp_path: Path):
    """``find_element`` skips a candidate that comes back without an image vector."""
    index = RAGIndex(QdrantLocalDB(tmp_path / "e.qvdb"))
    await index.initialize()
    element_id = "00000000-0000-0000-0000-000000000001"
    await index.index_elements(
        [
            GUIElementChunk(
                id=element_id,
                state_id="login",
                text_embedding=[0.1] * 384,
                image_embedding=[0.2] * 512,
                dinov2_embedding=[0.3] * DINOV2_SIZE,
            )
        ]
    )

    found = (await index.search_by_text([0.1] * 384))[0].element
    fetched = await index.get_element(element_id)
    (in_state,) = await index.get_elements_by_state("login")

    assert fetched is not None
    for element in (found, fetched, in_state):
        assert element.image_embedding is not None
        assert len(element.image_embedding) == 512
        assert element.dinov2_embedding is not None
        assert len(element.dinov2_embedding) == DINOV2_SIZE
