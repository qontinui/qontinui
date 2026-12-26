"""Base OCR engine interface.

Abstract base class for OCR engine implementations.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .......model.element.region import Region


@dataclass
class OCRResult:
    """Result from OCR operation.

    Contains recognized text and metadata.
    """

    text: str
    confidence: float
    region: Region
    word_boxes: list[tuple[str, Region]] | None = None
    """The words that make up the text when joined with spaces, if known."""
    columns: list[int] | None = None
    """The place of each character on the screen, counted from the left, if known."""


def allowed_characters(whitelist: str, blacklist: str) -> str:
    """Get the characters of a whitelist that a blacklist does not forbid.

    Raises:
        ValueError: If both are given and no character remains, since an engine
            would take the empty list for "all characters"
    """
    allowed = "".join(char for char in whitelist if char not in blacklist)
    if whitelist and not allowed:
        raise ValueError(
            f"The blacklist {blacklist!r} forbids every character of the "
            f"whitelist {whitelist!r}"
        )
    return allowed


class BaseOCREngine(ABC):
    """Abstract base class for OCR engines.

    Implements the Strategy pattern for different OCR backends.
    """

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this OCR engine is available.

        Returns:
            True if engine dependencies are installed
        """
        pass

    @abstractmethod
    def extract_text(
        self,
        image: np.ndarray,
        region: Region,
        language: str,
        confidence_threshold: float,
    ) -> list[OCRResult]:
        """Extract text from an image.

        Args:
            image: Preprocessed image to perform OCR on
            region: Source region coordinates
            language: Language code for OCR
            confidence_threshold: Minimum confidence for results

        Returns:
            List of OCR results with text, confidence, and regions. Empty only
            if the engine ran and recognised nothing.

        Raises:
            OCRError: If the engine is not installed or could not run
        """
        pass
