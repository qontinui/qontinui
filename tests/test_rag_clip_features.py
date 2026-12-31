"""The CLIP embedder reads the features out of what transformers 5 returns."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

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
