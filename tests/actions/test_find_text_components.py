"""The OCR engines, text matchers and preprocessor work with the OCR packages' APIs.

The OCR packages are optional, so each is replaced by a stand-in with the same calls.
"""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from qontinui.actions.basic.find.implementations.find_text import (
    ContainsMatcher,
    EasyOCREngine,
    EndsWithMatcher,
    ExactMatcher,
    FuzzyMatcher,
    ImagePreprocessor,
    PaddleOCREngine,
    RegexMatcher,
    StartsWithMatcher,
    TesseractEngine,
)
from qontinui.actions.basic.find.options.text_find_options import (
    TextFindOptions,
    TextPreprocessing,
)
from qontinui.model.element import Region

SEARCHED = Region(1000, 500, 300, 100)
IMAGE = np.zeros((100, 300), dtype=np.uint8)
BOX = [[10, 20], [60, 20], [60, 35], [10, 35]]
FOUND = Region(1010, 520, 50, 15)


@pytest.fixture
def tesseract(monkeypatch):
    calls = []

    def image_to_data(image, lang, config, output_type):
        calls.append((lang, config))
        return {
            "text": ["Save", "", "as", "blur"],
            "conf": [90, -1, 80, 10],
            "left": [10, 0, 70, 0],
            "top": [20, 0, 20, 0],
            "width": [50, 0, 20, 5],
            "height": [15, 0, 15, 5],
        }

    fake = SimpleNamespace(
        image_to_data=image_to_data, Output=SimpleNamespace(DICT="dict")
    )
    monkeypatch.setitem(sys.modules, "pytesseract", fake)
    return calls


def test_tesseract_returns_word_boxes_on_the_screen(tesseract):
    engine = TesseractEngine(psm_mode=6, whitelist_chars="abc", return_word_boxes=True)
    words = engine.extract_text(IMAGE, SEARCHED, "eng", 0.5)
    assert [(w.text, w.region) for w in words] == [
        ("Save", FOUND),
        ("as", Region(1070, 520, 20, 15)),
    ]
    assert tesseract == [
        ("eng", "--psm 6 --oem 3 -c tessedit_char_whitelist=abc"),
    ]


def test_tesseract_merges_words(tesseract):
    (line,) = TesseractEngine().extract_text(IMAGE, SEARCHED, "eng", 0.5)
    assert line.text == "Save as"
    assert line.region == SEARCHED
    assert line.confidence == pytest.approx(0.85)
    assert [text for text, _ in line.word_boxes] == ["Save", "as"]


def test_easyocr_loads_one_reader_per_language(monkeypatch):
    loaded = []

    class Reader:
        def __init__(self, languages):
            loaded.append(languages)
            self.text = f"text-{languages[0]}"

        def readtext(self, image):
            return [(BOX, self.text, 0.9), (BOX, "blur", 0.1)]

    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=Reader))
    engine = EasyOCREngine()

    results = [engine.extract_text(IMAGE, SEARCHED, x, 0.5) for x in ("en", "fr", "en")]

    assert [[(r.text, r.region) for r in found] for found in results] == [
        [("text-en", FOUND)],
        [("text-fr", FOUND)],
        [("text-en", FOUND)],
    ]
    assert loaded == [["en"], ["fr"]]


def test_paddleocr_uses_the_version_3_api(monkeypatch):
    loaded = []

    class PaddleOCR:
        # Version 3 refuses use_gpu and any other name it does not know.
        def __init__(
            self, *, lang, device, use_doc_orientation_classify, use_doc_unwarping
        ):
            assert not use_doc_orientation_classify and not use_doc_unwarping
            loaded.append((lang, device))

        def predict(self, image):
            assert image.shape == (100, 300, 3)
            return [
                {
                    "rec_texts": ["Save", "blur"],
                    "rec_scores": [0.9, 0.1],
                    "rec_polys": [np.array(BOX), np.array(BOX)],
                }
            ]

    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=PaddleOCR))
    engine = PaddleOCREngine()

    for _ in range(2):
        (result,) = engine.extract_text(IMAGE, SEARCHED, "en", 0.5)
        assert (result.text, result.region) == ("Save", FOUND)
    assert loaded == [("en", "cpu")]


@pytest.mark.parametrize("engine", [TesseractEngine, EasyOCREngine, PaddleOCREngine])
def test_engine_without_its_package_finds_nothing(monkeypatch, engine):
    for package in ("pytesseract", "easyocr", "paddleocr"):
        monkeypatch.setitem(sys.modules, package, None)
    assert not engine().is_available()
    assert engine().extract_text(IMAGE, SEARCHED, "en", 0.5) == []


@pytest.mark.parametrize(
    "matcher, wanted, other",
    [
        (ExactMatcher(), "save as", "save"),
        (ContainsMatcher(), "VE A", "open"),
        (StartsWithMatcher(), "save", "as"),
        (EndsWithMatcher(), "as", "save"),
        (RegexMatcher(), r"^S\w+ as$", r"\d"),
        (ContainsMatcher(ignore_whitespace=True), "saveas", "open"),
    ],
)
def test_matchers(matcher, wanted, other):
    assert matcher.match(wanted, "Save as") == 1.0
    assert matcher.match(other, "Save as") == 0.0


def test_case_sensitive_and_fuzzy_matching():
    assert ContainsMatcher(case_sensitive=True).match("save", "Save as") == 0.0
    assert 0.7 < FuzzyMatcher().match("Save as", "Sove as") < 1.0


def test_preprocessor_takes_the_find_options():
    options = TextFindOptions(
        search_text="x",
        scale_factor=2.0,
        preprocessing=[
            TextPreprocessing.GRAYSCALE,
            TextPreprocessing.DENOISE,
            TextPreprocessing.ENHANCE,
            TextPreprocessing.BINARIZE,
        ],
    )
    image = np.random.default_rng(0).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    result = ImagePreprocessor(options.preprocessing, options.scale_factor).preprocess(
        image
    )
    assert result.shape == (40, 60)
