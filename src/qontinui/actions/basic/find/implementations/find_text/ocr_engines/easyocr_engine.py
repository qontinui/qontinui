"""EasyOCR engine implementation."""

import logging
from typing import Any

import numpy as np

from .......exceptions import OCRError
from .......model.element.region import Region
from ..writing_direction import read_drawn
from .base_ocr_engine import BaseOCREngine, OCRResult, allowed_characters

logger = logging.getLogger(__name__)

_ARABIC_AS_DRAWN = "arabic, characters from left to right"


class EasyOCREngine(BaseOCREngine):
    """EasyOCR engine implementation.

    Modern neural network-based OCR with support for 80+ languages.
    """

    def __init__(
        self,
        whitelist_chars: str = "",
        blacklist_chars: str = "",
        readers: dict[str, Any] | None = None,
    ) -> None:
        """Initialize EasyOCR engine.

        Args:
            whitelist_chars: Characters to recognize (empty = all)
            blacklist_chars: Characters to ignore
            readers: Loaded models by language, to share them between engines

        Raises:
            ValueError: If the blacklist forbids the whole whitelist
        """
        # EasyOCR ignores the blacklist when it gets a whitelist
        self._allowlist = allowed_characters(whitelist_chars, blacklist_chars)
        self._blocklist = "" if self._allowlist else blacklist_chars
        self._readers = {} if readers is None else readers

    def is_available(self) -> bool:
        """Check if EasyOCR is available.

        Returns:
            True if easyocr is installed
        """
        try:
            import easyocr  # noqa: F401

            return True
        except ImportError:
            logger.debug("EasyOCR not available")
            return False

    def extract_text(
        self,
        image: np.ndarray,
        region: Region,
        language: str,
        confidence_threshold: float,
    ) -> list[OCRResult]:
        """Extract text using EasyOCR.

        Args:
            image: Preprocessed image
            region: Source region coordinates
            language: Language code (e.g., 'en', 'fr')
            confidence_threshold: Minimum confidence (0.0-1.0)

        Returns:
            List of OCR results, one per line of text

        Raises:
            OCRError: If EasyOCR is not installed, does not know the language,
                or fails
        """
        try:
            import easyocr
        except ImportError as e:
            raise OCRError(
                f"EasyOCR is not available ({e}). "
                "Install it with: pip install qontinui[ml]"
            ) from e

        try:
            # Loading a reader is slow, so keep one per language
            if language not in self._readers:
                reader = easyocr.Reader([language], verbose=False)
                if reader.model_lang == "arabic":
                    # EasyOCR would put the characters in reading order, and
                    # their places on the screen could not be told from that
                    reader.model_lang = _ARABIC_AS_DRAWN
                self._readers[language] = reader

            reader = self._readers[language]
            lines = reader.readtext(
                image,
                allowlist=self._allowlist or None,
                blocklist=self._blocklist or None,
            )
        except Exception as e:
            raise OCRError(f"EasyOCR failed with language '{language}': {e}") from e

        ocr_results = []
        for bbox, text, confidence in lines:
            if confidence < confidence_threshold:
                continue

            # bbox is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            x = min(bbox[0][0], bbox[3][0]) + region.x
            y = min(bbox[0][1], bbox[1][1]) + region.y
            w = max(bbox[1][0], bbox[2][0]) - min(bbox[0][0], bbox[3][0])
            h = max(bbox[2][1], bbox[3][1]) - min(bbox[0][1], bbox[1][1])

            columns = None
            if reader.model_lang == _ARABIC_AS_DRAWN:
                text, columns = read_drawn(text)

            text_region = Region(int(x), int(y), int(w), int(h))
            ocr_results.append(
                OCRResult(
                    text=text,
                    confidence=confidence,
                    region=text_region,
                    columns=columns,
                )
            )

        return ocr_results
