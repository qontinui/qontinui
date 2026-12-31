"""The CLIP embedder reads the features out of what transformers 5 returns."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from qontinui.perception.embeddings import EmbeddingGenerator
from qontinui.perception.vectorization import ObjectVectorizer
from qontinui.rag.embeddings import CLIPEmbedder


class Inputs(dict):
    def to(self, _device: str) -> Inputs:
        return self


def test_image_and_text_features_are_normalized_vectors():
    torch = pytest.importorskip("torch")

    def features(**_: Any) -> SimpleNamespace:
        return SimpleNamespace(pooler_output=torch.tensor([[3.0, 4.0]]))

    embedder = CLIPEmbedder.__new__(CLIPEmbedder)  # loads no model
    embedder._device = "cpu"
    embedder._processor = lambda **_: Inputs()
    embedder._model = SimpleNamespace(
        get_image_features=features, get_text_features=features
    )
    image = Image.new("RGB", (2, 2))
    expected = pytest.approx([0.6, 0.8])

    assert embedder.encode_image(image) == expected
    assert embedder.encode_text("a button") == expected
    assert embedder.batch_encode_images([image]) == [expected]


def test_perception_embedders_read_the_same_features():
    torch = pytest.importorskip("torch")

    def features(**_: Any) -> SimpleNamespace:
        return SimpleNamespace(pooler_output=torch.tensor([[3.0, 4.0]]))

    model = SimpleNamespace(get_image_features=features, get_text_features=features)

    generator = EmbeddingGenerator.__new__(EmbeddingGenerator)  # loads no model
    generator.device = "cpu"
    generator.use_cache = False
    generator._cache = None
    generator.processor = lambda **_: Inputs()
    generator.model = model

    vectorizer = ObjectVectorizer.__new__(ObjectVectorizer)
    vectorizer.device = "cpu"
    vectorizer.clip_processor = lambda **_: {}
    vectorizer.clip_model = model

    expected = pytest.approx([0.6, 0.8])
    assert list(generator.encode_image(Image.new("RGB", (2, 2)))) == expected
    assert list(generator.encode_text("a button")) == expected
    crop = np.zeros((2, 2, 3), dtype=np.uint8)
    assert list(vectorizer._vectorize_with_clip(crop)) == expected
