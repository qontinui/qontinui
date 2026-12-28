"""Base OCR engine interface.

Abstract base class for OCR engine implementations.
"""

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib.util import find_spec
from typing import ClassVar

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

    package: ClassVar[str]
    """The Python package that the engine reads with."""

    @classmethod
    def is_installed(cls) -> bool:
        """Whether the package of the engine is installed.

        The package is not imported, so one whose import fails counts as
        installed. Extracting text tells why it cannot be used.
        """
        if cls.package in sys.modules:
            return sys.modules[cls.package] is not None
        return find_spec(cls.package) is not None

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
            OCRUnavailableError: If the engine is not installed
            OCRError: If the engine could not run
        """
        pass
