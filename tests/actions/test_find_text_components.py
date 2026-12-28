"""The OCR engines, text matchers and preprocessor work with the OCR packages' APIs.

The OCR packages are optional, so each is replaced by a stand-in with the same calls.
"""

import shlex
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
from qontinui.exceptions import OCRError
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
            "block_num": [1, 1, 1, 1],
            "par_num": [1, 1, 1, 1],
            "line_num": [1, 1, 1, 2],
        }

    fake = SimpleNamespace(
        image_to_data=image_to_data,
        Output=SimpleNamespace(DICT="dict"),
        TesseractNotFoundError=type("TesseractNotFoundError", (OSError,), {}),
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


def test_tesseract_returns_lines(tesseract):
    engine = TesseractEngine(return_lines=True)
    (line,) = engine.extract_text(IMAGE, SEARCHED, "eng", 0.5)
    assert (line.text, line.region) == ("Save as", Region(1010, 520, 80, 15))
    assert line.confidence == pytest.approx(0.85)
    assert line.word_boxes == [("Save", FOUND), ("as", Region(1070, 520, 20, 15))]


def test_a_weak_word_stays_in_its_line(tesseract):
    # 80 is below the threshold, but the line is at 85
    (line,) = TesseractEngine(return_lines=True).extract_text(
        IMAGE, SEARCHED, "eng", 0.82
    )
    assert line.text == "Save as"
    (word,) = TesseractEngine(return_word_boxes=True).extract_text(
        IMAGE, SEARCHED, "eng", 0.82
    )
    assert word.text == "Save"


def test_tesseract_returns_words_or_lines():
    with pytest.raises(ValueError, match="not both"):
        TesseractEngine(return_word_boxes=True, return_lines=True)


AWKWARD = "a \"'\\$#"


@pytest.mark.parametrize(
    "given, option",
    [
        ({"whitelist_chars": AWKWARD}, f"tessedit_char_whitelist={AWKWARD}"),
        ({"blacklist_chars": AWKWARD}, f"tessedit_char_blacklist={AWKWARD}"),
        (
            {"whitelist_chars": "abc", "blacklist_chars": "bd"},
            "tessedit_char_whitelist=ac",
        ),
    ],
)
def test_tesseract_receives_the_character_lists(tesseract, monkeypatch, given, option):
    monkeypatch.setattr(sys, "platform", "linux")
    TesseractEngine(**given).extract_text(IMAGE, SEARCHED, "eng", 0.5)
    [(_, config)] = tesseract
    # pytesseract splits the configuration like this
    assert shlex.split(config)[4:] == ["-c", option]


def test_tesseract_receives_the_character_lists_on_windows(tesseract, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    TesseractEngine(whitelist_chars="a\"'\\$#").extract_text(
        IMAGE, SEARCHED, "eng", 0.5
    )
    [(_, config)] = tesseract
    assert shlex.split(config, posix=False)[4:] == [
        "-c",
        "tessedit_char_whitelist=a\"'\\$#",
    ]
    with pytest.raises(ValueError, match="space on Windows"):
        TesseractEngine(whitelist_chars="a b")


def test_easyocr_loads_one_reader_per_language(monkeypatch):
    loaded = []

    class Reader:
        model_lang = "english"

        def __init__(self, languages, verbose):
            loaded.append(languages)
            self.text = f"text-{languages[0]}"

        def readtext(self, image, allowlist, blocklist):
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


@pytest.mark.parametrize(
    "whitelist, blacklist, passed",
    [
        ("", "", (None, None)),
        ("abc", "", ("abc", None)),
        ("", "xy", (None, "xy")),
        ("abc", "bx", ("ac", None)),
    ],
)
def test_easyocr_receives_the_character_lists(
    monkeypatch, whitelist, blacklist, passed
):
    lists = []

    class Reader:
        model_lang = "english"

        def __init__(self, languages, verbose):
            pass

        def readtext(self, image, allowlist, blocklist):
            lists.append((allowlist, blocklist))
            return []

    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=Reader))
    engine = EasyOCREngine(whitelist, blacklist)
    assert engine.extract_text(IMAGE, SEARCHED, "en", 0.5) == []
    assert lists == [passed]


@pytest.mark.parametrize("engine", [TesseractEngine, EasyOCREngine])
def test_a_blacklist_must_leave_something_of_the_whitelist(engine):
    with pytest.raises(ValueError, match="forbids every character"):
        engine(whitelist_chars="ab", blacklist_chars="abc")


@pytest.mark.parametrize(
    "engine, name, install",
    [
        (TesseractEngine, "Tesseract", "pip install qontinui[tesseract]"),
        (EasyOCREngine, "EasyOCR", "pip install qontinui[ml]"),
        (PaddleOCREngine, "PaddleOCR", "pip install qontinui[omniparser]"),
    ],
)
def test_engine_without_its_package_raises(monkeypatch, engine, name, install):
    for package in ("pytesseract", "easyocr", "paddleocr"):
        monkeypatch.setitem(sys.modules, package, None)
    assert not engine.is_installed()
    with pytest.raises(OCRError) as error:
        engine().extract_text(IMAGE, SEARCHED, "en", 0.5)
    assert name in str(error.value) and install in str(error.value)


@pytest.mark.parametrize("engine", [TesseractEngine, EasyOCREngine, PaddleOCREngine])
def test_engine_whose_package_does_not_load_raises(monkeypatch, tmp_path, engine):
    (tmp_path / f"{engine.package}.py").write_text("raise OSError('c10.dll is missing')")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, engine.package, raising=False)

    assert engine.is_installed()
    with pytest.raises(OCRError, match="c10.dll is missing"):
        engine().extract_text(IMAGE, SEARCHED, "en", 0.5)


@pytest.mark.parametrize(
    "engine, name",
    [
        (TesseractEngine, "Tesseract"),
        (EasyOCREngine, "EasyOCR"),
        (PaddleOCREngine, "PaddleOCR"),
    ],
)
def test_engine_that_fails_raises(monkeypatch, engine, name):
    def fail(*_args, **_kwargs):
        raise RuntimeError("no such language")

    fake = SimpleNamespace(
        image_to_data=fail,
        TesseractNotFoundError=type("TesseractNotFoundError", (OSError,), {}),
        Output=SimpleNamespace(DICT="dict"),
        Reader=fail,
        PaddleOCR=fail,
    )
    for package in ("pytesseract", "easyocr", "paddleocr"):
        monkeypatch.setitem(sys.modules, package, fake)
    with pytest.raises(OCRError, match=f"{name} failed with language 'xx': no such"):
        engine().extract_text(IMAGE, SEARCHED, "xx", 0.5)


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


def spans(matcher, wanted, line):
    """The parts of the recognised line that match."""
    return [line[o.start : o.end] for o in matcher.find(wanted, line)]


DECOMPOSED = "Cafe\u0301"  # e and its accent are two characters


@pytest.mark.parametrize(
    "matcher, wanted, line, parts",
    [
        (ContainsMatcher(), "a", "a banana", ["a", "a", "a", "a"]),
        (ContainsMatcher(), "aa", "aaa", ["aa"]),
        (ExactMatcher(), "save", "SAVE", ["SAVE"]),
        (StartsWithMatcher(), "save", "Save save", ["Save"]),
        (EndsWithMatcher(), "save", "Save save", ["save"]),
        # The ligature is one character on the screen and two in the text
        (ContainsMatcher(), "file", "Offline \ufb01le x", ["\ufb01le"]),
        (ContainsMatcher(), "le x", "\ufb01le x", ["le x"]),
        (ContainsMatcher(), "f", "o\ufb00", ["\ufb00"]),
        (ContainsMatcher(normalize_unicode=False), "ok", "\uff2f\uff2b", []),
        (ContainsMatcher(), "caf\u00e9 x", f"a {DECOMPOSED} x", [f"{DECOMPOSED} x"]),
        (ContainsMatcher(), DECOMPOSED, "a caf\u00e9 x", ["caf\u00e9"]),
        (ContainsMatcher(), "e", "caf\u00e9", []),
        (ContainsMatcher(), "\uac00 b", "\u1100\u1161 b", ["\u1100\u1161 b"]),
        (ContainsMatcher(), "strasse", "Die Stra\u00dfe", ["Stra\u00dfe"]),
        (
            ContainsMatcher(ignore_whitespace=True),
            "sign in",
            "a S ign In b",
            ["S ign In"],
        ),
        (FuzzyMatcher(), "save as", "Sove as", ["Sove as"]),
        (RegexMatcher(), r"\d+", "a 12 b 345", ["12", "345"]),
        (RegexMatcher(), r"\d*(?=x)|\d+", "7 x", ["7"]),  # not the empty place at x
        (RegexMatcher(), r"SAVE\S", "saved", ["saved"]),
        (RegexMatcher(case_sensitive=True), "SAVE", "saved", []),
        # Full-width characters stand for themselves, not for operators
        (RegexMatcher(), "a\uff0bb", "xa+b", ["a+b"]),
        (RegexMatcher(), "a\uff0bb", "aab", []),
        (RegexMatcher(), "a\\\uff0bb", "xa\uff0bb", ["a\uff0bb"]),
        (RegexMatcher(), "[\uff10-\uff19]+", "a42", ["42"]),
        (RegexMatcher(), DECOMPOSED, "caf\u00e9", ["caf\u00e9"]),
        (RegexMatcher(), r"a\\b", "a\\b", ["a\\b"]),
        (RegexMatcher(normalize_unicode=False), "\uff0b", "+", []),
    ],
)
def test_matches_are_positions_in_the_recognised_line(matcher, wanted, line, parts):
    assert spans(matcher, wanted, line) == parts


@pytest.mark.parametrize(
    "limits, found",
    [
        ({"threshold": 0.8}, True),
        ({"threshold": 0.9}, False),
        ({"threshold": 0.5, "max_edit_distance": 1}, True),
        ({"threshold": 0.5, "max_edit_distance": 0}, False),
    ],
)
def test_fuzzy_limits(limits, found):
    # One letter of seven differs, which is a similarity of 0.86
    assert (FuzzyMatcher(**limits).match("Save as", "Sove as") > 0) is found


@pytest.mark.parametrize(
    "wanted, line, distance",
    [("kitten", "sitting", 3), ("abc", "ac", 1), ("abc", "xabc", 1), ("ab", "ba", 2)],
)
def test_edit_distance(wanted, line, distance):
    def found(limit):
        matcher = FuzzyMatcher(threshold=0.0, max_edit_distance=limit)
        return bool(matcher.find(wanted, line))

    assert found(distance) and not found(distance - 1)


@pytest.mark.parametrize(
    "matcher, wanted, reason",
    [
        (ContainsMatcher(), "", "empty"),
        (ExactMatcher(ignore_whitespace=True), " \t", "empty"),
        (RegexMatcher(), "", "empty"),
        (RegexMatcher(), "a*", "empty"),
        (RegexMatcher(), "(", "Invalid"),
    ],
)
def test_a_text_that_cannot_be_searched_for_raises(matcher, wanted, reason):
    with pytest.raises(ValueError, match=reason):
        matcher.find(wanted, "line")


@pytest.mark.parametrize("scale", [0, -1.0, float("nan")])
def test_the_scale_must_be_above_zero(scale):
    with pytest.raises(ValueError, match="scale_factor"):
        ImagePreprocessor([], scale)


def test_deskew_is_not_implemented():
    with pytest.raises(ValueError, match="DESKEW"):
        ImagePreprocessor([TextPreprocessing.DESKEW])


def test_positions_are_scaled_back():
    preprocessor = ImagePreprocessor([], 2.0)
    assert preprocessor.preprocess(IMAGE).shape == (200, 600)
    assert preprocessor.to_source(Region(20, 40, 100, 30)) == Region(10, 20, 50, 15)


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


@pytest.mark.parametrize("step", ["DENOISE", "ENHANCE"])
def test_a_step_works_on_a_colour_image(step):
    noise = np.random.default_rng(0).integers(100, 130, (40, 60, 3), dtype=np.uint8)
    result = ImagePreprocessor([TextPreprocessing[step]]).preprocess(noise)
    assert result.shape == noise.shape
    # Denoising evens the image out, enhancing gives it more contrast
    assert (result.std() < noise.std()) == (step == "DENOISE")
    assert abs(result.std() - noise.std()) > 1
