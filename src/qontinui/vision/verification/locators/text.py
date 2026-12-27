"""Text-based locator using OCR.

Provides element detection using OCR (EasyOCR or Tesseract)
with support for exact match, contains, and regex patterns.
"""

import logging
import re
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from numpy.typing import NDArray
from qontinui_schemas.testing.assertions import BoundingBox, LocatorType

from qontinui.text_reading import read_text
from qontinui.vision.verification.locators.base import BaseLocator, LocatorMatch

if TYPE_CHECKING:
    from qontinui.vision.verification.config import VisionConfig

logger = logging.getLogger(__name__)


class TextLocator(BaseLocator):
    """Locator using OCR text detection.

    Finds elements by detecting text on screen and matching against
    the specified text pattern.

    Usage:
        # Exact match
        locator = TextLocator("Submit")
        matches = await locator.find_all(screenshot)

        # Contains match
        locator = TextLocator("Submit", exact=False)

        # Regex match
        locator = TextLocator(r"Order #\\d+", regex=True)
    """

    def __init__(
        self,
        text: str,
        config: "VisionConfig | None" = None,
        exact: bool = True,
        case_sensitive: bool = True,
        regex: bool = False,
        language: str | None = None,
        ocr_engine: str | None = None,
        confidence_threshold: float | None = None,
        **options: Any,
    ) -> None:
        """Initialize text locator.

        Args:
            text: Text to search for (or regex pattern).
            config: Vision configuration.
            exact: Require exact text match.
            case_sensitive: Case-sensitive matching.
            regex: Treat text as regex pattern.
            language: OCR language code.
            ocr_engine: OCR engine ('easyocr', 'tesseract', 'auto').
            confidence_threshold: Minimum OCR confidence.
            **options: Additional options.
        """
        super().__init__(text, config, **options)

        self._text = text
        self._exact = exact
        self._case_sensitive = case_sensitive
        self._regex = regex
        self._language = language
        self._ocr_engine = ocr_engine
        self._confidence_threshold = confidence_threshold

        # Compiled regex pattern
        self._pattern: re.Pattern[str] | None = None
        if regex:
            flags = 0 if case_sensitive else re.IGNORECASE
            self._pattern = re.compile(text, flags)

    @property
    def locator_type(self) -> LocatorType:
        """Get the locator type."""
        return LocatorType.TEXT

    def _get_language(self) -> str:
        """Get OCR language code.

        Returns:
            Language code.
        """
        if self._language is not None:
            return self._language
        if self._config is not None:
            return self._config.detection.ocr_language
        return "en"

    def _get_ocr_engine(self) -> str:
        """Get OCR engine to use.

        Returns:
            OCR engine name.
        """
        if self._ocr_engine is not None:
            return self._ocr_engine
        if self._config is not None:
            return self._config.detection.ocr_engine
        return "easyocr"

    def _get_confidence_threshold(self) -> float:
        """Get OCR confidence threshold.

        Returns:
            Confidence threshold.
        """
        if self._confidence_threshold is not None:
            return self._confidence_threshold
        if self._config is not None:
            return self._config.detection.ocr_confidence_threshold
        return 0.7

    async def _find_matches(
        self,
        screenshot: NDArray[np.uint8],
        region: BoundingBox | None = None,
    ) -> list[LocatorMatch]:
        """Find all text matches.

        Args:
            screenshot: Screenshot to search.
            region: Optional region constraint.

        Returns:
            List of matches.

        Raises:
            OCRError: If the screenshot could not be read.
        """
        # Crop to region if specified
        search_area = screenshot
        offset_x, offset_y = 0, 0
        if region is not None:
            search_area = self._crop_to_region(screenshot, region)
            offset_x, offset_y = region.x, region.y

        # Run OCR, which expects RGB
        if search_area.ndim == 3 and search_area.shape[2] == 3:
            search_area = cv2.cvtColor(search_area, cv2.COLOR_BGR2RGB).astype(np.uint8)
        found = read_text(
            search_area,
            self._get_ocr_engine(),
            [self._get_language()],
            self._get_confidence_threshold(),
            use_gpu=self._config is not None and self._config.detection.ocr_gpu,
        )

        # Filter by text match
        return [
            LocatorMatch(
                bounds=BoundingBox(
                    x=text.x + offset_x,
                    y=text.y + offset_y,
                    width=text.width,
                    height=text.height,
                ),
                confidence=text.confidence,
                text=text.text,
            )
            for text in found
            if self._matches_text(text.text)
        ]

    def _matches_text(self, detected_text: str) -> bool:
        """Check if detected text matches the target.

        Args:
            detected_text: Text detected by OCR.

        Returns:
            True if text matches.
        """
        if self._regex and self._pattern is not None:
            return self._pattern.search(detected_text) is not None

        target = self._text
        candidate = detected_text

        if not self._case_sensitive:
            target = target.lower()
            candidate = candidate.lower()

        if self._exact:
            return candidate.strip() == target.strip()
        else:
            return target in candidate


__all__ = ["TextLocator"]
