"""Config export pipeline for Qontinui RAG.

This module provides the pipeline for exporting GUI configurations with embeddings
to the local vector database. It handles incremental updates, version tracking,
and metadata management.
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from PIL import Image
from qontinui_schemas.common import utc_now

from ..logging import get_logger
from .embeddings import HybridImageEmbedder, TextEmbedder
from .models import GUIElementChunk, point_id
from .vector_db import QdrantLocalDB, RAGIndex, project_db_path

logger = get_logger(__name__)


@dataclass
class ConfigMetadata:
    """Metadata for an exported config.

    Attributes:
        project_id: Project identifier
        export_timestamp: When config was exported
        embedding_versions: Model versions used for embeddings
        element_count: Total number of elements
        elements_embedded: Number of elements newly embedded
        elements_unchanged: Number of elements skipped (unchanged)
    """

    project_id: str
    export_timestamp: datetime
    embedding_versions: dict[str, str]
    element_count: int
    elements_embedded: int
    elements_unchanged: int

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "project_id": self.project_id,
            "export_timestamp": self.export_timestamp.isoformat(),
            "embedding_versions": self.embedding_versions,
            "element_count": self.element_count,
            "elements_embedded": self.elements_embedded,
            "elements_unchanged": self.elements_unchanged,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfigMetadata":
        """Create from dictionary."""
        return cls(
            project_id=data["project_id"],
            export_timestamp=datetime.fromisoformat(data["export_timestamp"]),
            embedding_versions=data["embedding_versions"],
            element_count=data["element_count"],
            elements_embedded=data["elements_embedded"],
            elements_unchanged=data["elements_unchanged"],
        )


@dataclass
class ConfigExportResult:
    """Result of config export operation.

    Attributes:
        success: Whether export succeeded
        config_path: Path to exported config.json
        embeddings_path: Path to vector database
        elements_embedded: Number of elements newly embedded
        elements_unchanged: Number of elements skipped
        metadata: Export metadata
    """

    success: bool
    config_path: str | None = None
    embeddings_path: str | None = None
    elements_embedded: int = 0
    elements_unchanged: int = 0
    metadata: ConfigMetadata | None = None
    error: str | None = None


class ConfigExportPipeline:
    """Pipeline for exporting configs with embeddings.

    This pipeline handles:
    - Incremental embedding (skip unchanged elements)
    - Batch processing for efficiency
    - Model version tracking
    - Metadata persistence
    """

    def __init__(self, config_dir: Path) -> None:
        """Initialize export pipeline.

        Args:
            config_dir: Base directory for config storage
        """
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)

        # Initialize embedders
        logger.info("initializing_embedders")
        self.text_embedder = TextEmbedder()
        self.image_embedder = HybridImageEmbedder()

        logger.info("export_pipeline_initialized", config_dir=str(config_dir))

    async def export(
        self,
        config: dict[str, Any],
        project_id: str,
        force_reembed: bool = False,
    ) -> ConfigExportResult:
        """Export config with embeddings to local storage.

        Args:
            config: Configuration dictionary with elements
            project_id: Unique project identifier
            force_reembed: Force re-embedding even if elements unchanged

        Returns:
            ConfigExportResult with paths and statistics
        """
        try:
            logger.info(
                "starting_config_export", project_id=project_id, force=force_reembed
            )

            # Create project directory
            project_dir = self.config_dir / project_id
            project_dir.mkdir(parents=True, exist_ok=True)

            screenshots_dir = project_dir / "screenshots"
            db_path = project_db_path(self.config_dir, project_id)

            elements = [
                {**element, "id": str(element["id"])}
                for element in config.get("elements", [])
            ]
            ids = [element["id"] for element in elements]
            # By point ID, since UUIDs that differ only in form share a point
            counts = Counter(point_id(i) for i in ids)
            duplicates = sorted(i for i in ids if counts[point_id(i)] > 1)
            if duplicates:
                raise ValueError(f"Duplicate element IDs: {', '.join(duplicates)}")

            # Hashes of the elements as they were last exported
            existing_hashes = await self._load_existing_hashes(project_dir)
            previous = await load_config_metadata(project_dir)
            versions = self._get_model_versions()
            reuse_vectors = (
                not force_reembed
                and db_path.exists()
                and previous is not None
                and check_model_compatibility(previous, versions)
            )

            # Determine which elements need embedding
            elements_to_embed = []
            elements_unchanged = []
            element_hashes: dict[str, str] = {}

            for element in elements:
                element_hash = self._compute_element_hash(element, screenshots_dir)
                element_hashes[element["id"]] = element_hash

                if reuse_vectors and existing_hashes.get(element["id"]) == element_hash:
                    elements_unchanged.append(element["id"])
                    logger.debug("element_unchanged", id=element["id"])
                else:
                    elements_to_embed.append(element)

            logger.info(
                "element_analysis",
                total=len(elements),
                to_embed=len(elements_to_embed),
                unchanged=len(elements_unchanged),
            )

            chunks = await self._batch_embed(elements_to_embed, screenshots_dir)

            # Image models whose indexed vectors are still good. An unknown
            # one counts as unchanged: the metadata may be lost.
            old_versions = previous.embedding_versions if previous else {}
            keep = {
                model
                for model in ("clip", "dinov2")
                if old_versions.get(model, versions[model]) == versions[model]
            }
            await self._store_embeddings(db_path, chunks, ids, keep)

            # Save config JSON (without embeddings - shareable)
            config_path = project_dir / "config.json"
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)

            logger.debug("config_saved", path=str(config_path))

            # Create metadata
            metadata = ConfigMetadata(
                project_id=project_id,
                export_timestamp=utc_now(),
                embedding_versions=self._get_model_versions(),
                element_count=len(elements),
                elements_embedded=len(elements_to_embed),
                elements_unchanged=len(elements_unchanged),
            )

            # Save metadata
            await self._save_metadata(project_dir, metadata, element_hashes)

            logger.info(
                "export_complete",
                project_id=project_id,
                config_path=str(config_path),
                embeddings_path=str(db_path),
            )

            return ConfigExportResult(
                success=True,
                config_path=str(config_path),
                embeddings_path=str(db_path),
                elements_embedded=metadata.elements_embedded,
                elements_unchanged=metadata.elements_unchanged,
                metadata=metadata,
            )

        except Exception as e:
            logger.error("export_failed", project_id=project_id, error=str(e))
            return ConfigExportResult(success=False, error=str(e))

    def _compute_element_hash(
        self, element: dict[str, Any], screenshots_dir: Path
    ) -> str:
        """Compute hash for change detection.

        Args:
            element: Element dictionary
            screenshots_dir: Directory containing screenshots

        Returns:
            SHA256 hash of the element, of the description made of it and of the
            screenshot it is cropped from
        """
        digest = hashlib.sha256(
            json.dumps(element, sort_keys=True, default=str).encode()
        )
        # So a change in how elements are described embeds them again
        digest.update(self._generate_description(element).encode())
        screenshot = self._find_screenshot(element, screenshots_dir)
        if screenshot is not None:
            digest.update(screenshot.read_bytes())
        return digest.hexdigest()

    async def _load_existing_hashes(self, project_dir: Path) -> dict[str, str]:
        """Load hashes from previous export.

        Args:
            project_dir: Project directory

        Returns:
            Dictionary mapping element_id to hash
        """
        metadata_path = project_dir / "metadata.json"
        if not metadata_path.exists():
            return {}

        try:
            with open(metadata_path, encoding="utf-8") as f:
                metadata = json.load(f)
                return cast(dict[str, str], metadata.get("element_hashes", {}))
        except Exception as e:
            logger.warning("failed_to_load_hashes", error=str(e))
            return {}

    async def _batch_embed(
        self,
        elements: list[dict[str, Any]],
        screenshots_dir: Path,
    ) -> list[GUIElementChunk]:
        """Batch embed elements for efficiency.

        Args:
            elements: List of element dictionaries
            screenshots_dir: Directory containing the project's screenshots

        Returns:
            The elements as GUIElementChunks
        """
        if not elements:
            return []

        logger.info("batch_embedding", count=len(elements))

        results: list[GUIElementChunk] = []

        # Generate text descriptions
        descriptions = []
        for element in elements:
            desc = self._generate_description(element)
            descriptions.append(desc)

        logger.debug("descriptions_generated", count=len(descriptions))

        # Batch text embeddings
        text_embeddings = self.text_embedder.batch_encode(
            descriptions,
            batch_size=32,
            show_progress=True,
        )

        logger.debug("text_embeddings_generated", count=len(text_embeddings))

        # Batch image embeddings, of the elements that have an image
        images: dict[int, Image.Image] = {}

        for i, element in enumerate(elements):
            try:
                images[i] = self._crop_element_image(element, screenshots_dir)
            except Exception as e:
                logger.warning(
                    "failed_to_crop_element",
                    id=element.get("id"),
                    error=str(e),
                )

        logger.debug("images_prepared", count=len(images))

        image_embeddings = self.image_embedder.batch_encode(list(images.values()))
        clip = dict(zip(images, image_embeddings["clip"], strict=True))
        dinov2 = dict(zip(images, image_embeddings["dinov2"], strict=True))

        logger.debug("image_embeddings_generated", clip=len(clip))

        # Combine into GUIElementChunk objects
        for i, element in enumerate(elements):
            # Create GUIElementChunk from element dict
            chunk = self._element_dict_to_chunk(
                element,
                descriptions[i],
                text_embeddings[i],
                clip.get(i),
                dinov2.get(i),
            )

            results.append(chunk)

        logger.info("batch_embedding_complete", count=len(results))
        return results

    def _element_dict_to_chunk(
        self,
        element: dict[str, Any],
        text_description: str,
        text_embedding: list[float],
        clip_embedding: list[float] | None,
        dinov2_embedding: list[float] | None,
    ) -> GUIElementChunk:
        """Convert element dictionary to GUIElementChunk.

        Args:
            element: Element dictionary from config
            text_description: Generated text description
            text_embedding: Text embedding vector
            clip_embedding: CLIP image embedding
            dinov2_embedding: DINOv2 image embedding

        Returns:
            GUIElementChunk object
        """
        from .models import BoundingBox, ElementType

        # Parse bounding box
        bbox_data = element.get("bounding_box") or element.get("bbox") or [0, 0, 0, 0]
        if isinstance(bbox_data, list) and len(bbox_data) == 4:
            bbox = BoundingBox(
                x=bbox_data[0], y=bbox_data[1], width=bbox_data[2], height=bbox_data[3]
            )
        else:
            bbox = BoundingBox(x=0, y=0, width=0, height=0)

        # Parse element type
        element_type_str = (
            element.get("element_type") or element.get("type") or "unknown"
        )
        try:
            element_type = ElementType(element_type_str)
        except ValueError:
            element_type = ElementType.UNKNOWN

        # Create chunk
        return GUIElementChunk(
            id=element.get("id", ""),
            name=element.get("name") or "",
            metadata=element.get("metadata") or {},
            source_app=element.get("source_app") or "",
            source_state_id=element.get("state_id"),
            source_screenshot_id=element.get("screenshot_path")
            or element.get("source_screenshot_id"),
            bounding_box=bbox,
            width=bbox.width,
            height=bbox.height,
            area=bbox.width * bbox.height,
            aspect_ratio=bbox.width / bbox.height if bbox.height > 0 else 0.0,
            has_text=bool(element.get("ocr_text") or element.get("text")),
            ocr_text=element.get("ocr_text") or element.get("text") or "",
            element_type=element_type,
            text_embedding=text_embedding,
            text_description=text_description,
            image_embedding=clip_embedding,  # Using CLIP as primary image embedding
            dinov2_embedding=dinov2_embedding,
            state_id=element.get("state_id"),
            parent_region=element.get("parent_region"),
            similarity_threshold=element.get("similarity_threshold"),
            semantic_action=element.get("semantic_action") or "",
        )

    async def _store_embeddings(
        self,
        db_path: Path,
        chunks: list[GUIElementChunk],
        element_ids: list[str],
        keep: set[str],
    ) -> None:
        """Update the vector database.

        Args:
            db_path: Path to the vector database
            chunks: Elements to add or replace
            element_ids: IDs of all elements of the config; others are deleted
            keep: Models ("clip", "dinov2") whose indexed vectors an element
                keeps if its image could not be read
        """
        logger.info("storing_embeddings", count=len(chunks))

        db = QdrantLocalDB(db_path)
        try:
            rag_index = RAGIndex(db)

            # Initialize collection if needed
            await rag_index.initialize()

            for chunk in chunks:
                if chunk.image_embedding is None:
                    indexed = await rag_index.get_element(chunk.id)
                    if indexed is not None:
                        if "clip" in keep:
                            chunk.image_embedding = indexed.image_embedding
                        if "dinov2" in keep:
                            chunk.dinov2_embedding = indexed.dinov2_embedding

            self._forget_element_hashes(db_path.parent)

            if chunks:
                await rag_index.index_elements(chunks)
            await rag_index.delete_elements_except(element_ids)
        finally:
            # A local Qdrant database is locked until it is closed.
            db.close()

        logger.info("embeddings_stored", count=len(chunks), path=str(db_path))

    def _forget_element_hashes(self, project_dir: Path) -> None:
        """Make the next export embed everything, until this one is saved.

        That repairs a database left half written. The model versions stay, as
        they say what made the vectors in it.

        Args:
            project_dir: Project directory
        """
        metadata_path = project_dir / "metadata.json"
        if not metadata_path.exists():
            return

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["element_hashes"] = {}
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        except (ValueError, TypeError):
            metadata_path.unlink()

    async def _save_metadata(
        self,
        project_dir: Path,
        metadata: ConfigMetadata,
        element_hashes: dict[str, str],
    ) -> None:
        """Save export metadata.

        Args:
            project_dir: Project directory
            metadata: Metadata to save
            element_hashes: Hash of each element, by element ID
        """
        metadata_path = project_dir / "metadata.json"

        metadata_dict = metadata.to_dict()

        # For the next incremental export
        metadata_dict["element_hashes"] = element_hashes

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata_dict, f, indent=2)

        logger.debug("metadata_saved", path=str(metadata_path))

    def _get_model_versions(self) -> dict[str, str]:
        """Get current model versions.

        Returns:
            Dictionary of model versions
        """
        versions = {
            "text": self.text_embedder.model_version,
        }

        # Add image model versions
        image_versions = self.image_embedder.get_model_versions()
        versions.update(image_versions)

        return versions

    def _crop_element_image(
        self,
        element: dict[str, Any],
        screenshots_dir: Path,
    ) -> Image.Image:
        """Crop element image from screenshot.

        Args:
            element: Element dictionary with bbox
            screenshots_dir: Directory containing screenshots

        Returns:
            Cropped PIL Image
        """
        # Get bounding box
        bbox = element.get("bounding_box") or element.get("bbox")
        if not bbox or len(bbox) != 4:
            raise ValueError(f"Invalid bbox: {bbox}")

        full_path = self._find_screenshot(element, screenshots_dir)
        if full_path is None:
            raise FileNotFoundError(f"No screenshot for element: {element.get('id')}")

        screenshot = Image.open(full_path)

        # Crop element
        x, y, w, h = bbox
        cropped = screenshot.crop((x, y, x + w, y + h))

        return cropped

    def _find_screenshot(
        self, element: dict[str, Any], screenshots_dir: Path
    ) -> Path | None:
        """Find the screenshot file an element refers to.

        Args:
            element: Element dictionary
            screenshots_dir: Directory containing screenshots

        Returns:
            Path of the screenshot, or None if the element names none that exists
        """
        screenshot_path = element.get("screenshot_path") or element.get(
            "source_screenshot_id"
        )
        if not screenshot_path:
            return None

        # As given, else by file name alone
        for candidate in (screenshot_path, Path(screenshot_path).name):
            full_path = screenshots_dir / candidate
            if full_path.is_file():
                return full_path
        return None

    def _generate_description(self, element: dict[str, Any]) -> str:
        """Generate text description for element.

        Args:
            element: Element dictionary

        Returns:
            Natural language description
        """
        parts = []

        # Element type
        element_type = element.get("element_type") or element.get("type") or "element"
        parts.append(element_type.replace("_", " "))

        name = element.get("name")
        if name:
            parts.append(f"named {name}")

        # OCR text
        ocr_text = element.get("ocr_text") or element.get("text")
        if ocr_text:
            parts.append(f'with text "{ocr_text}"')

        # Additional metadata
        if element.get("parent_region"):
            parts.append(f"in {element['parent_region']}")

        if element.get("semantic_action"):
            parts.append(f"for {element['semantic_action']}")

        description = " ".join(parts)
        return description


async def load_config_metadata(project_dir: Path) -> ConfigMetadata | None:
    """Load config metadata from project directory.

    Args:
        project_dir: Project directory

    Returns:
        ConfigMetadata if found, None otherwise
    """
    metadata_path = project_dir / "metadata.json"
    if not metadata_path.exists():
        return None

    try:
        with open(metadata_path, encoding="utf-8") as f:
            data = json.load(f)
            return ConfigMetadata.from_dict(data)
    except Exception as e:
        logger.error("failed_to_load_metadata", path=str(metadata_path), error=str(e))
        return None


def check_model_compatibility(
    metadata: ConfigMetadata,
    current_models: dict[str, str],
) -> bool:
    """Check if config embeddings are compatible with current models.

    Args:
        metadata: Config metadata
        current_models: Current model versions

    Returns:
        True if compatible, False otherwise
    """
    for model_type, version in metadata.embedding_versions.items():
        if current_models.get(model_type) != version:
            logger.warning(
                "model_version_mismatch",
                model=model_type,
                expected=version,
                current=current_models.get(model_type),
            )
            return False
    return True
