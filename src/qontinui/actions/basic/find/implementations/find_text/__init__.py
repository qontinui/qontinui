"""Find text implementation - modular OCR and matching components.

Refactored architecture with separated concerns:
- OCR engines: Strategy pattern for different OCR backends
- Text matchers: Strategy pattern for text matching algorithms
- Image preprocessor: Centralized image preprocessing
"""

from .image_preprocessor import ImagePreprocessor
from .ocr_engines import BaseOCREngine, EasyOCREngine, OCRResult, PaddleOCREngine, TesseractEngine
from .text_matchers import (
                          BaseMatcher,
                          ContainsMatcher,
                          EndsWithMatcher,
                          ExactMatcher,
                          FuzzyMatcher,
                          RegexMatcher,
                          StartsWithMatcher,
                          TextOccurrence,
)

__all__ = [
    # OCR engines
    "BaseOCREngine",
    "OCRResult",
    "TesseractEngine",
    "EasyOCREngine",
    "PaddleOCREngine",
    # Text matchers
    "BaseMatcher",
    "TextOccurrence",
    "ExactMatcher",
    "ContainsMatcher",
    "StartsWithMatcher",
    "EndsWithMatcher",
    "FuzzyMatcher",
    "RegexMatcher",
    # Preprocessor
    "ImagePreprocessor",
]
