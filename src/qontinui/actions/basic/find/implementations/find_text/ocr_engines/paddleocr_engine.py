"""PaddleOCR engine implementation."""

import logging
from typing import Any

import cv2
import numpy as np

from .......exceptions import OCRError
from .......model.element.region import Region
from .base_ocr_engine import BaseOCREngine, OCRResult

logger = logging.getLogger(__name__)


class PaddleOCREngine(BaseOCREngine):
    """PaddleOCR engine implementation.

    High-performance OCR based on PaddlePaddle framework.

    The text of a line is in reading order, also for an Arabic line that contains
    Latin words or numbers. Measured with paddleocr 3.5.0, paddlex 3.5.2,
    paddlepaddle 3.3.1 and the model arabic_PP-OCRv5_mobile_rec.
    """

    def __init__(self, use_gpu: bool = False) -> None:
        """Initialize PaddleOCR engine.

        Args:
            use_gpu: Whether to use GPU acceleration
        """
        self.use_gpu = use_gpu
        self._pipelines: dict[str, Any] = {}

    def is_available(self) -> bool:
        """Check if PaddleOCR is available.

        Returns:
            True if paddleocr is installed
        """
        try:
            from paddleocr import PaddleOCR  # noqa: F401

            return True
        except ImportError:
            logger.debug("PaddleOCR not available")
            return False

    def extract_text(
        self,
        image: np.ndarray,
        region: Region,
        language: str,
        confidence_threshold: float,
    ) -> list[OCRResult]:
        """Extract text using PaddleOCR.

        Args:
            image: Preprocessed image
            region: Source region coordinates
            language: Language code (e.g., 'en', 'ch')
            confidence_threshold: Minimum confidence (0.0-1.0)

        Returns:
            List of OCR results, one per line of text

        Raises:
            OCRError: If PaddleOCR is not installed, does not know the
                language, or fails
        """
        try:
            from paddleocr import PaddleOCR
        except ImportError as e:
            raise OCRError(
                f"PaddleOCR is not available ({e}). "
                "Install it with: pip install qontinui[omniparser]"
            ) from e

        try:
            # Loading the models is slow, so keep one pipeline per language.
            # The document steps rotate and warp the image, which would move
            # the text away from its place on the screen.
            if language not in self._pipelines:
                self._pipelines[language] = PaddleOCR(
                    lang=language,
                    device="gpu" if self.use_gpu else "cpu",
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                )

            # The models take 3-channel images
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

            pages = list(self._pipelines[language].predict(image))
        except Exception as e:
            raise OCRError(f"PaddleOCR failed with language '{language}': {e}") from e

        ocr_results = []
        for page in pages:
            for text, confidence, polygon in zip(
                page["rec_texts"], page["rec_scores"], page["rec_polys"], strict=True
            ):
                if confidence < confidence_threshold:
                    continue

                # polygon is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                xs = [int(point[0]) for point in polygon]
                ys = [int(point[1]) for point in polygon]
                text_region = Region(
                    min(xs) + region.x,
                    min(ys) + region.y,
                    max(xs) - min(xs),
                    max(ys) - min(ys),
                )
                ocr_results.append(
                    OCRResult(
                        text=text, confidence=float(confidence), region=text_region
                    )
                )

        return ocr_results
