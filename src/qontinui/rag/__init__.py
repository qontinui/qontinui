"""
Qontinui RAG (Retrieval-Augmented Generation) module.

Provides vector database storage and retrieval for GUI elements with multimodal embeddings.
"""

from .embeddings import (
                         CLIPEmbedder,
                         DINOv2Embedder,
                         HybridImageEmbedder,
                         TextDescriptionGenerator,
                         TextEmbedder,
                         colors_to_semantic,
)
from .export import (
                         ConfigExportPipeline,
                         ConfigExportResult,
                         ConfigMetadata,
                         check_model_compatibility,
                         load_config_metadata,
)
from .filters import PredictedFilters, SearchQuery, build_filter_query
from .models import (
                         BoundingBox,
                         ElementType,
                         EmbeddedElement,
                         ExportResult,
                         GUIElementChunk,
                         SearchResult,
)
from .runtime import (
                         FindOptions,
                         FoundElement,
                         OCRConfig,
                         OCRFilter,
                         OCRMatchMode,
                         ProjectDefaults,
                         RuntimeElementFinder,
                         RuntimeEmbedder,
                         SearchSession,
)
from .segment_vectorizer import MatchingStrategy, RAGMatch, SegmentVector, SegmentVectorizer
from .vector_db import QdrantLocalDB, RAGIndex

__all__ = [
    # Models
    "BoundingBox",
    "ElementType",
    "GUIElementChunk",
    "EmbeddedElement",
    "SearchResult",
    "ExportResult",
    # Embeddings - Text
    "TextEmbedder",
    "TextDescriptionGenerator",
    "colors_to_semantic",
    # Embeddings - Image
    "CLIPEmbedder",
    "DINOv2Embedder",
    "HybridImageEmbedder",
    # Export
    "ConfigExportPipeline",
    "ConfigExportResult",
    "ConfigMetadata",
    "check_model_compatibility",
    "load_config_metadata",
    # Filters
    "PredictedFilters",
    "SearchQuery",
    "build_filter_query",
    # Vector DB
    "QdrantLocalDB",
    "RAGIndex",
    # Runtime
    "FindOptions",
    "FoundElement",
    "OCRConfig",
    "OCRFilter",
    "OCRMatchMode",
    "ProjectDefaults",
    "RuntimeEmbedder",
    "RuntimeElementFinder",
    "SearchSession",
    # Segment Vectorizer
    "SegmentVectorizer",
    "SegmentVector",
    "RAGMatch",
    "MatchingStrategy",
]
