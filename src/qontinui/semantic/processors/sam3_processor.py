"""SAM3 processor for semantic segmentation."""

import logging
import time
from collections.abc import Iterator
from typing import Any

import numpy as np

from ..._sam3 import (
    Box,
    Sam3Model,
    Sam3PointSegment,
    Sam3Segment,
    find_checkpoint,
    grid_points,
)
from ...exceptions import OCRError
from ...text_reading import read_text_in
from ..core import PixelLocation, SemanticObject, SemanticScene
from ..core.semantic_object import ObjectType
from ..description import BasicDescriptionGenerator, DescriptionGenerator
from .base import SemanticProcessor

logger = logging.getLogger(__name__)


class SAM3Processor(SemanticProcessor):
    """Semantic processor using SAM3 for pixel-level segmentation.

    SAM3 (Segment Anything Model 3) provides pixel-perfect segmentation masks
    for objects in images with support for text-based concept prompting.
    This processor generates semantic descriptions for the segmented regions
    and can optionally apply OCR to extract text.
    """

    def __init__(
        self,
        checkpoint_path: str | None = None,
        description_generator: DescriptionGenerator | None = None,
    ) -> None:
        """Initialize SAM3 processor.

        Args:
            checkpoint_path: Path to model checkpoint (if None, uses the one on this
                computer, or lets the sam3 package download it)
            description_generator: Generator for creating semantic descriptions

        Raises:
            ImportError: If torch or the sam3 package is missing
            RuntimeError: If there is no CUDA GPU
        """
        super().__init__()

        self.checkpoint_path = checkpoint_path

        # Use provided generator or fall back to basic
        self.description_generator = (
            description_generator or BasicDescriptionGenerator()
        )

        self._model = Sam3Model(checkpoint_path or find_checkpoint())

    def set_description_generator(self, generator: DescriptionGenerator) -> None:
        """Set the description generator for segments.

        Args:
            generator: DescriptionGenerator instance for creating semantic descriptions
        """
        self.description_generator = generator

    def process(
        self, screenshot: np.ndarray[Any, Any], text_prompt: str | None = None
    ) -> SemanticScene:
        """Process screenshot for semantic segmentation.

        Args:
            screenshot: Screenshot as numpy array
            text_prompt: Optional text description for concept-based segmentation

        Returns:
            SemanticScene with segmented objects. If OCR is enabled, an object whose
            text could not be read has the reason in its attribute "ocr_error".
        """
        start_time = time.time()
        scene = SemanticScene(source_image=screenshot)

        # Convert numpy array to PIL Image
        from PIL import Image

        if screenshot.dtype == np.uint8:
            pil_image = Image.fromarray(screenshot)
        else:
            # Normalize to 0-255 if needed
            normalized = (
                (screenshot - screenshot.min())
                * (255.0 / (screenshot.max() - screenshot.min()))
            ).astype(np.uint8)
            pil_image = Image.fromarray(normalized)

        self._model.set_image(pil_image)

        for segment in self._segments(screenshot, text_prompt, start_time):
            if len(scene.objects) >= self._config.max_objects or self._check_timeout(
                start_time
            ):
                break
            semantic_obj = self._to_semantic_object(segment, screenshot)
            if semantic_obj and semantic_obj.confidence >= self._config.min_confidence:
                scene.add_object(semantic_obj)

        self._warn_of_unread(scene)
        self._record_processing_time(start_time)
        return scene

    def _segments(
        self,
        screenshot: np.ndarray[Any, Any],
        text_prompt: str | None,
        start_time: float,
    ) -> Iterator[Sam3Segment]:
        """What the text describes, or the different segments under a grid of points."""
        if text_prompt:
            yield from self._model.segment_text(
                text_prompt, self._config.min_confidence
            )
            return

        height, width = screenshot.shape[:2]
        seen_masks: list[np.ndarray[Any, Any]] = []
        for x, y in grid_points(width, height, per_side=32):
            if self._check_timeout(start_time):
                return
            segment = self._model.segment_point(x, y)
            if segment and not self._is_duplicate_mask(segment.mask, seen_masks):
                seen_masks.append(segment.mask)
                yield segment

    @staticmethod
    def _warn_of_unread(scene: SemanticScene) -> None:
        """Log how many objects have text that could not be read, and why."""
        errors = [
            obj.get_attribute("ocr_error")
            for obj in scene.objects
            if "ocr_error" in obj.attributes
        ]
        if errors:
            logger.warning(
                f"Could not read the text of {len(errors)} of "
                f"{len(scene.objects)} segments: {errors[0]}"
            )

    def _to_semantic_object(
        self, segment: Sam3Segment, image: np.ndarray[Any, Any]
    ) -> SemanticObject | None:
        """Convert a segment to a SemanticObject.

        Args:
            segment: Segment of the image
            image: Original image

        Returns:
            SemanticObject, or None if the mask is empty
        """
        if not segment.mask.any():
            return None
        bbox = segment.box

        # The mask is as large as the image, so its pixels are already in place
        location = PixelLocation.from_mask(segment.mask)

        # Generate description
        description = self._generate_description(image, segment.mask, bbox)

        # Create semantic object
        obj = SemanticObject(
            location=location,
            description=description,
            confidence=segment.score,
            object_type=self._classify_segment(segment.mask, bbox),
        )

        # Extract OCR text if enabled
        if self._config.enable_ocr:
            try:
                obj.ocr_text = read_text_in(image, bbox)
            except OCRError as e:
                obj.add_attribute("ocr_error", str(e))

        obj.add_attribute("area", int(segment.mask.sum()))
        if isinstance(segment, Sam3PointSegment):
            obj.add_attribute("stability_score", segment.stability)

        return obj

    def _generate_description(
        self, image: np.ndarray[Any, Any], mask: np.ndarray[Any, Any], bbox: Box
    ) -> str:
        """Generate semantic description for masked region.

        Args:
            image: Full image
            mask: Segmentation mask
            bbox: Bounding box [x, y, w, h]

        Returns:
            Text description
        """
        # Use the modular description generator
        return self.description_generator.generate(image, mask=mask, bbox=bbox)

    def _classify_segment(self, mask: np.ndarray[Any, Any], bbox: Box) -> ObjectType:
        """Classify segment into object type.

        Args:
            mask: Segmentation mask
            bbox: Bounding box

        Returns:
            Estimated ObjectType
        """
        x, y, w, h = bbox
        aspect_ratio = w / h if h > 0 else 1

        # Simple heuristics for classification
        if aspect_ratio > 3:
            # Wide objects might be toolbars or text fields
            if h < 50:
                return ObjectType.TOOLBAR
            else:
                return ObjectType.TEXT_FIELD
        elif 0.8 <= aspect_ratio <= 1.2 and w < 100:
            # Small square objects might be icons or checkboxes
            if w < 30:
                return ObjectType.CHECKBOX
            else:
                return ObjectType.ICON
        elif aspect_ratio > 1.5 and h < 60:
            # Wide, short objects might be buttons
            return ObjectType.BUTTON

        return ObjectType.UNKNOWN

    def _is_duplicate_mask(
        self,
        mask: np.ndarray[Any, Any],
        seen_masks: list[np.ndarray[Any, Any]],
        threshold: float = 0.8,
    ) -> bool:
        """Check if a mask is a duplicate of any seen masks.

        Args:
            mask: Current mask to check
            seen_masks: List of previously seen masks
            threshold: IoU threshold for considering masks as duplicates

        Returns:
            True if mask is a duplicate
        """
        for seen_mask in seen_masks:
            if mask.shape != seen_mask.shape:
                continue

            intersection = np.logical_and(mask, seen_mask).sum()
            union = np.logical_or(mask, seen_mask).sum()

            if union > 0:
                iou = intersection / union
                if iou > threshold:
                    return True

        return False

    def get_supported_object_types(self) -> set[str]:
        """Get supported object types.

        Returns:
            Set of all object types (SAM3 can segment anything)
        """
        return {obj_type.value for obj_type in ObjectType}

    def supports_incremental_processing(self) -> bool:
        """Check if incremental processing is supported.

        Returns:
            True - SAM3 can process specific regions incrementally
        """
        return True
