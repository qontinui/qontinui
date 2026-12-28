"""Reads the text in an image with the OCR engine that is wanted.

It is for code that has an image and wants its texts, whichever engine reads
them. Reading raises OCRError if it fails, so no result always means that the
image was read and has no text.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from .exceptions import OCRError, OCRUnavailableError
from .hal.config import HALConfig
from .hal.interfaces.ocr_engine import TextRegion

if TYPE_CHECKING:
    from .hal.implementations.easyocr_engine import EasyOCREngine

# The engine keeps loaded models, and is not made for use by several threads
_reading = threading.Lock()

# Tesseract's names of the languages that have another name in EasyOCR
_TESSERACT_LANGUAGES = {
    "en": "eng",
    "es": "spa",
    "fr": "fra",
    "de": "deu",
    "it": "ita",
    "pt": "por",
    "ru": "rus",
    "ja": "jpn",
    "ko": "kor",
    "zh": "chi_sim",
    "ch_sim": "chi_sim",
    "ch_tra": "chi_tra",
    "ar": "ara",
    "hi": "hin",
    "tr": "tur",
    "pl": "pol",
    "nl": "nld",
    "sv": "swe",
    "da": "dan",
    "no": "nor",
    "cs": "ces",
    "hu": "hun",
    "ro": "ron",
    "bg": "bul",
    "uk": "ukr",
    "th": "tha",
    "vi": "vie",
    "id": "ind",
    "ms": "msa",
    "fa": "fas",
}
_EASYOCR_LANGUAGES = {
    theirs: ours for ours, theirs in _TESSERACT_LANGUAGES.items() if ours != "zh"
} | {"zh": "ch_sim"}


@cache
def _easyocr(use_gpu: bool) -> EasyOCREngine:
    """Get the engine of a device, which keeps one reader per set of languages."""
    from .hal.implementations.easyocr_engine import EasyOCREngine

    return EasyOCREngine(HALConfig(ocr_gpu_enabled=use_gpu))


def choose_engine(engine: str) -> str:
    """Get the engine to read with.

    Args:
        engine: 'easyocr', 'tesseract', or 'auto' for EasyOCR if it is installed
            and Tesseract otherwise. An installed EasyOCR that does not work is
            chosen too, so that reading tells what is wrong with it.

    Returns:
        'easyocr' or 'tesseract'

    Raises:
        OCRUnavailableError: If none is installed for 'auto'
        OCRError: If there is no such engine
    """
    if engine in ("easyocr", "tesseract"):
        return engine
    if engine != "auto":
        raise OCRError(f"The OCR engine {engine!r} is not supported")
    for candidate in ("easyocr", "tesseract"):
        if is_installed(candidate):
            return candidate
    raise OCRUnavailableError("Neither easyocr nor pytesseract is installed")


def is_installed(engine: str) -> bool:
    """Whether the Python package of 'easyocr' or 'tesseract' is installed."""
    from .actions.basic.find.implementations.find_text import ocr_engines

    engines: dict[str, type[ocr_engines.BaseOCREngine]] = {
        "easyocr": ocr_engines.EasyOCREngine,
        "tesseract": ocr_engines.TesseractEngine,
    }
    return engine in engines and engines[engine].is_installed()


def read_text(
    image: np.ndarray[Any, Any],
    engine: str = "auto",
    languages: Sequence[str] = ("en",),
    min_confidence: float = 0.0,
    use_gpu: bool = True,
) -> list[TextRegion]:
    """Read the texts in an image: words with Tesseract, lines with EasyOCR.

    Args:
        image: RGB or grayscale image
        engine: 'easyocr', 'tesseract' or 'auto', see choose_engine
        languages: Codes of the languages, as EasyOCR or as Tesseract names them
        min_confidence: Minimum confidence, from 0 to 1
        use_gpu: Whether EasyOCR may use the GPU, if there is one

    Returns:
        The texts, with their places in the image

    Raises:
        OCRError: If the image could not be read
    """
    if choose_engine(engine) == "easyocr":
        codes = [_EASYOCR_LANGUAGES.get(code, code) for code in languages]
        with _reading:
            return _easyocr(use_gpu).get_text_regions(
                Image.fromarray(image), codes, min_confidence
            )

    from .actions.basic.find.implementations.find_text import TesseractEngine
    from .model.element.region import Region

    code = "+".join(_TESSERACT_LANGUAGES.get(code, code) for code in languages)
    height, width = image.shape[:2]
    words = TesseractEngine(return_word_boxes=True).extract_text(
        image, Region(0, 0, width, height), code, min_confidence
    )
    return [
        TextRegion(
            text=word.text,
            x=word.region.x,
            y=word.region.y,
            width=word.region.width,
            height=word.region.height,
            confidence=word.confidence,
            language=code,
        )
        for word in words
    ]


def read_text_in(
    image: np.ndarray[Any, Any], bbox: tuple[int, int, int, int]
) -> str | None:
    """Read the text in a part of an RGB or grayscale image with Tesseract.

    Args:
        image: The whole image
        bbox: The part to read, as x, y, width and height

    Returns:
        The text, or None if there is none

    Raises:
        OCRError: If the image could not be read
    """
    x, y, w, h = (int(value) for value in bbox)
    part = image[max(y, 0) : max(y + h, 0), max(x, 0) : max(x + w, 0)]
    if part.size == 0:
        return None
    return " ".join(word.text for word in read_text(part, "tesseract")) or None
