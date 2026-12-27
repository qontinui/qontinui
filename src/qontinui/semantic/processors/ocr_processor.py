"""OCR-based semantic processor for text detection."""

import time
from typing import Any

import cv2
import numpy as np

from ...text_reading import choose_engine, read_text
from ..core import PixelLocation, SemanticObject, SemanticScene
from ..core.semantic_object import ObjectType
from .base import SemanticProcessor


class OCRProcessor(SemanticProcessor):
    """Semantic processor focused on text detection and recognition.

    Can use Tesseract or EasyOCR.
    """

    def __init__(self, engine: str = "auto") -> None:
        """Initialize OCR processor.

        Args:
            engine: OCR engine to use ('tesseract', 'easyocr', or 'auto' for the
                one that is installed)
        """
        super().__init__()

        self.engine = engine

    def process(self, screenshot: np.ndarray[Any, Any]) -> SemanticScene:
        """Process screenshot for text detection.

        Args:
            screenshot: Screenshot as numpy array

        Returns:
            SemanticScene with detected text objects

        Raises:
            OCRError: If the engine is not installed or the screenshot could not be read
        """
        start_time = time.time()
        scene = SemanticScene(source_image=screenshot)

        engine = choose_engine(self.engine)
        image = screenshot
        if screenshot.ndim == 3:
            # EasyOCR works better with color
            wanted = cv2.COLOR_BGR2GRAY if engine == "tesseract" else cv2.COLOR_BGR2RGB
            image = cv2.cvtColor(screenshot, wanted)

        for found in read_text(
            image, engine, min_confidence=self._config.min_confidence
        ):
            obj = SemanticObject(
                location=PixelLocation.from_rectangle(*found.bounds),
                description=f"Text: {found.text}",
                confidence=found.confidence,
                object_type=ObjectType.TEXT,
            )
            obj.set_text(found.text)
            if engine == "easyocr":
                self._classify_text_object(obj, found.text, found.height)
            elif found.height > 30:  # Large single words are headings
                obj.object_type = ObjectType.HEADING
            scene.add_object(obj)

        self._record_processing_time(start_time)
        return scene

    def _classify_text_object(
        self, obj: SemanticObject, text: str, height: int
    ) -> None:
        """Classify text object based on content and appearance.

        Args:
            obj: Semantic object to classify
            text: Text content
            height: Text height in pixels
        """
        text_lower = text.lower()

        # Check for button-like text
        button_keywords = [
            "ok",
            "cancel",
            "submit",
            "apply",
            "close",
            "save",
            "open",
            "delete",
            "add",
            "remove",
            "yes",
            "no",
        ]
        if any(keyword in text_lower for keyword in button_keywords):
            obj.object_type = ObjectType.BUTTON
            obj.set_interactable(True)
            return

        # Check for link patterns
        if text.startswith("http") or text.startswith("www."):
            obj.object_type = ObjectType.LINK
            obj.set_interactable(True)
            return

        # Check for heading (large text)
        if height > 30:
            obj.object_type = ObjectType.HEADING
            return

        # Check for paragraph (multi-word text)
        if len(text.split()) > 5:
            obj.object_type = ObjectType.PARAGRAPH
            return

    def get_supported_object_types(self) -> set[str]:
        """Get supported object types.

        Returns:
            Set of object type names this processor can detect
        """
        return {
            ObjectType.TEXT.value,
            ObjectType.HEADING.value,
            ObjectType.PARAGRAPH.value,
            ObjectType.BUTTON.value,
            ObjectType.LINK.value,
        }

    def supports_incremental_processing(self) -> bool:
        """Check if incremental processing is supported.

        Returns:
            False - OCR doesn't benefit much from incremental processing
        """
        return False
