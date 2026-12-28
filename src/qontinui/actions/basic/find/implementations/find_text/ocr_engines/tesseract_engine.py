"""Tesseract OCR engine implementation."""

import shlex
import sys

import numpy as np

from .......exceptions import OCRError, OCRUnavailableError
from .......model.element.region import Region
from .base_ocr_engine import BaseOCREngine, OCRResult, allowed_characters


def _character_option(name: str, characters: str) -> str:
    """Build the option that gives Tesseract a list of characters.

    pytesseract splits its options like a shell, except on Windows, where it
    takes quotes as they are and has no way to pass a space.
    """
    option = f"{name}={characters}"
    if sys.platform != "win32":
        return f" -c {shlex.quote(option)}"
    if any(char.isspace() for char in characters):
        raise ValueError(
            "Tesseract cannot be given a character list with a space on Windows: "
            f"{characters!r}"
        )
    return f" -c {option}"


class TesseractEngine(BaseOCREngine):
    """Tesseract OCR engine implementation.

    Traditional open-source OCR engine with broad language support. It takes
    grayscale and RGB images.
    """

    package = "pytesseract"

    def __init__(
        self,
        psm_mode: int = 3,
        oem_mode: int = 3,
        whitelist_chars: str = "",
        blacklist_chars: str = "",
        return_word_boxes: bool = False,
        return_lines: bool = False,
    ) -> None:
        """Initialize Tesseract engine.

        Args:
            psm_mode: Page Segmentation Mode (default: 3 - fully automatic)
            oem_mode: OCR Engine Mode (default: 3 - default)
            whitelist_chars: Characters to recognize (empty = all)
            blacklist_chars: Characters to ignore
            return_word_boxes: Return one result per word
            return_lines: Return one result per line of text. Without either,
                the whole image is one result.

        Raises:
            ValueError: If the options exclude each other or cannot be passed on
        """
        if return_word_boxes and return_lines:
            raise ValueError("Tesseract returns either words or lines, not both")

        self.return_word_boxes = return_word_boxes
        self.return_lines = return_lines

        whitelist = allowed_characters(whitelist_chars, blacklist_chars)
        self._config = f"--psm {psm_mode} --oem {oem_mode}"
        if whitelist:
            self._config += _character_option("tessedit_char_whitelist", whitelist)
        elif blacklist_chars:
            self._config += _character_option(
                "tessedit_char_blacklist", blacklist_chars
            )

    def extract_text(
        self,
        image: np.ndarray,
        region: Region,
        language: str,
        confidence_threshold: float,
    ) -> list[OCRResult]:
        """Extract text using Tesseract.

        Args:
            image: Preprocessed image, grayscale or RGB
            region: Source region coordinates
            language: Language code (e.g., 'eng', 'fra')
            confidence_threshold: Minimum confidence (0.0-1.0) of a word, or of
                a line on average when lines are returned

        Returns:
            List of OCR results

        Raises:
            OCRUnavailableError: If pytesseract or Tesseract is not installed
            OCRError: If the language is not installed, or Tesseract fails
        """
        try:
            import pytesseract
        except ImportError as e:
            raise OCRUnavailableError(
                f"Tesseract is not available ({e}). Install the tesseract program, "
                "and its Python package with: pip install qontinui[tesseract]"
            ) from e
        except Exception as e:
            # For example a library that could not be loaded for lack of memory
            raise OCRError(f"pytesseract could not be loaded: {e}") from e

        try:
            data = pytesseract.image_to_data(
                image,
                lang=language,
                config=self._config,
                output_type=pytesseract.Output.DICT,
            )
        except pytesseract.TesseractNotFoundError as e:
            # pytesseract raises this for every OSError of its first start of the
            # program, for example for lack of memory
            if not isinstance(e.__context__, FileNotFoundError):
                raise OCRError(
                    f"Tesseract could not be started: {e.__context__ or e}"
                ) from e
            raise OCRUnavailableError(
                f"Tesseract is not available ({e}). Install the tesseract program"
            ) from e
        except Exception as e:
            raise OCRError(f"Tesseract failed with language '{language}': {e}") from e

        words: list[OCRResult] = []
        lines: dict[tuple[int, int, int], list[OCRResult]] = {}
        for i, raw_text in enumerate(data["text"]):
            text = raw_text.strip()
            if not text:
                continue
            word = OCRResult(
                text=text,
                confidence=float(data["conf"][i]) / 100.0,
                region=Region(
                    region.x + data["left"][i],
                    region.y + data["top"][i],
                    data["width"][i],
                    data["height"][i],
                ),
            )
            words.append(word)
            line = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(line, []).append(word)

        if self.return_lines:
            # Filtered as a whole, so that a weak word does not drop out of it
            merged = [_merge(line, _bounds(line)) for line in lines.values()]
            return [r for r in merged if r.confidence >= confidence_threshold]

        words = [word for word in words if word.confidence >= confidence_threshold]
        if self.return_word_boxes or not words:
            return words
        return [_merge(words, region)]


def _bounds(words: list[OCRResult]) -> Region:
    """Get the region that encloses the words."""
    left = min(word.region.left for word in words)
    top = min(word.region.top for word in words)
    right = max(word.region.right for word in words)
    bottom = max(word.region.bottom for word in words)
    return Region(left, top, right - left, bottom - top)


def _merge(words: list[OCRResult], region: Region) -> OCRResult:
    """Join words to one result that covers a region."""
    return OCRResult(
        text=" ".join(word.text for word in words),
        confidence=sum(word.confidence for word in words) / len(words),
        region=region,
        word_boxes=[(word.text, word.region) for word in words],
    )
