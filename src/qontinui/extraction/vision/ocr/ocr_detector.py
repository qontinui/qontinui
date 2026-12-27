"""
OCR Detection for StateImage Candidate Discovery.

Uses OCR (EasyOCR or Tesseract) to detect text elements in screenshots.
Text regions often correspond to labels, buttons, or other interactive elements.
"""

import base64
import logging
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from ....hal.interfaces.ocr_engine import TextRegion
from ....text_reading import is_installed, read_text
from ..models import BoundingBox, ExtractedStateImageCandidate, OCRConfig, OCRResult

logger = logging.getLogger(__name__)


class OCRDetector:
    """
    OCR-based text detection for UI element discovery.

    Uses EasyOCR (default) or Tesseract to detect text regions,
    which often correspond to labels, buttons, and other UI elements.
    """

    def __init__(self, config: OCRConfig | None = None) -> None:
        """
        Initialize the OCR detector.

        Args:
            config: OCR configuration. Uses defaults if not provided.
        """
        self.config = config or OCRConfig()
        self._result_counter = 0

    @property
    def is_available(self) -> bool:
        """Whether OCR is enabled and the package of its engine is installed."""
        return self.config.enabled and is_installed(self.config.engine)

    def detect(
        self,
        screenshot: np.ndarray,
        screenshot_id: str,
    ) -> tuple[list[OCRResult], np.ndarray | None]:
        """
        Detect text regions using OCR.

        Args:
            screenshot: BGR image as numpy array.
            screenshot_id: ID of the screenshot for reference.

        Returns:
            Tuple of:
                - List of OCRResult
                - OCR overlay image (debug visualization)

        Raises:
            OCRError: If the configured engine is not available or could not read.
        """
        if not self.config.enabled:
            return [], None

        logger.info("Running OCR detection...")

        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(screenshot, cv2.COLOR_BGR2RGB)

        results = [
            self._result(found)
            for found in read_text(
                image_rgb, self.config.engine, self.config.languages or ["en"]
            )
        ]

        # Filter by confidence
        filtered_results = [
            r for r in results if r.confidence >= self.config.confidence_threshold
        ]

        # Filter by text height
        filtered_results = [
            r
            for r in filtered_results
            if self.config.min_text_height
            <= r.bbox.height
            <= self.config.max_text_height
        ]

        # Create debug overlay
        overlay = self._create_ocr_overlay(screenshot, filtered_results)

        logger.info(
            f"OCR found {len(results)} text regions, {len(filtered_results)} passed filters"
        )

        return filtered_results, overlay

    def _result(self, found: TextRegion) -> OCRResult:
        """Give a text its ID."""
        self._result_counter += 1
        return OCRResult(
            id=f"ocr_{self._result_counter:06d}",
            bbox=BoundingBox(x=found.x, y=found.y, width=found.width, height=found.height),
            text=found.text,
            confidence=found.confidence,
            language=self.config.languages[0] if self.config.languages else "en",
        )

    def _create_ocr_overlay(
        self,
        screenshot: np.ndarray,
        results: list[OCRResult],
    ) -> np.ndarray:
        """
        Create debug visualization with OCR boxes and text overlaid.

        Args:
            screenshot: Original screenshot.
            results: OCR detection results.

        Returns:
            BGR image with OCR overlays.
        """
        overlay = screenshot.copy()

        for result in results:
            bbox = result.bbox

            # Color based on confidence (green = high, red = low)
            conf = result.confidence
            green = int(conf * 255)
            red = int((1 - conf) * 255)
            color = (0, green, red)

            # Draw bounding box
            cv2.rectangle(
                overlay,
                (bbox.x, bbox.y),
                (bbox.x2, bbox.y2),
                color,
                2,
            )

            # Draw text label above box
            label = f"{result.text[:20]}..." if len(result.text) > 20 else result.text
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)

            # Background for text
            cv2.rectangle(
                overlay,
                (bbox.x, bbox.y - label_size[1] - 4),
                (bbox.x + label_size[0] + 4, bbox.y),
                color,
                -1,
            )

            # Text
            cv2.putText(
                overlay,
                label,
                (bbox.x + 2, bbox.y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )

        return overlay

    def results_to_candidates(
        self,
        ocr_results: list[OCRResult],
        screenshot_id: str,
    ) -> list[ExtractedStateImageCandidate]:
        """
        Convert OCR results to StateImage candidates.

        Args:
            ocr_results: Results from OCR detection.
            screenshot_id: ID of the source screenshot.

        Returns:
            List of ExtractedStateImageCandidate.
        """
        candidates = []

        for result in ocr_results:
            # Classify based on text content and size
            category = self._classify_text(result)

            candidate = ExtractedStateImageCandidate(
                id=f"ocr_{result.id}",
                bbox=result.bbox,
                confidence=result.confidence,
                screenshot_id=screenshot_id,
                category=category,
                text=result.text,
                detection_technique="ocr",
                is_clickable=(category in ("button", "link")),
                metadata={
                    "language": result.language,
                    "text_length": len(result.text),
                },
            )
            candidates.append(candidate)

        return candidates

    def _classify_text(self, result: OCRResult) -> str:
        """
        Classify text region as element category.

        This is for description only - categories don't have
        functional significance in the state machine.
        """
        text = result.text.lower().strip()
        bbox = result.bbox

        # Check for common button text patterns
        button_keywords = [
            "submit",
            "cancel",
            "ok",
            "yes",
            "no",
            "save",
            "delete",
            "add",
            "remove",
            "edit",
            "update",
            "create",
            "close",
            "next",
            "back",
            "previous",
            "continue",
            "done",
            "finish",
            "login",
            "logout",
            "sign in",
            "sign out",
            "sign up",
            "search",
            "filter",
            "sort",
            "reset",
            "clear",
        ]

        if any(keyword in text for keyword in button_keywords):
            return "button"

        # Check for link-like text (URLs, "click here", etc.)
        if text.startswith("http") or "click" in text or "learn more" in text:
            return "link"

        # Short text with specific aspect ratio: likely button
        if len(text) < 15 and 1.5 < bbox.width / max(bbox.height, 1) < 6:
            return "button"

        # Longer text: label or paragraph
        if len(text) > 50:
            return "paragraph"

        # Default to label
        return "label"

    def get_overlay_base64(self, overlay: np.ndarray) -> str:
        """
        Convert overlay image to base64 for API transport.

        Args:
            overlay: BGR numpy array.

        Returns:
            Base64-encoded PNG string.
        """
        rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        buffer = BytesIO()
        pil_image.save(buffer, format="PNG")

        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def reset_counter(self) -> None:
        """Reset the result counter (call between screenshots)."""
        self._result_counter = 0
