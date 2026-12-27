"""EasyOCREngine never reports a failed read as an image without text."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from qontinui.exceptions import OCRError
from qontinui.hal.implementations.easyocr_engine import EasyOCREngine
from qontinui.hal.services import PairedCaptureService

IMAGE = Image.new("RGB", (200, 100))
BOX = [[10, 20], [60, 20], [60, 40], [10, 40]]

# all_lang_list in easyocr/config.py, version 1.7.2
EASYOCR_LANGUAGES = set(
    "af az bs cs cy da de en es et fr ga hr hu id is it ku la lt lv mi ms mt nl no "
    "oc pi pl pt ro rs_latin sk sl sq sv sw tl tr uz vi ar fa ug ur bn as mni ru "
    "rs_cyrillic be bg uk mn abq ady kbd ava dar inh che lbe lez tab tjk hi mr ne bh "
    "mai ang bho mah sck new gom sa bgc th ch_sim ch_tra ja ko ta te kn".split()
)

READS = {
    "extract_text": lambda engine: engine.extract_text(IMAGE),
    "get_text_regions": lambda engine: engine.get_text_regions(IMAGE),
    "find_text": lambda engine: engine.find_text(IMAGE, "Save"),
    "find_all_text": lambda engine: engine.find_all_text(IMAGE, "Save"),
    "extract_text_from_region": lambda engine: engine.extract_text_from_region(
        IMAGE, (0, 0, 50, 50)
    ),
}
every_read = pytest.mark.parametrize("read", READS.values(), ids=READS.keys())


class FakeReader:
    """Stands in for easyocr.Reader; tests change what it does."""

    loaded: list[list[str]]
    results: list
    load_error: Exception | None
    read_error: Exception | None

    def __init__(self, languages, gpu, verbose):
        self.loaded.append(languages)
        if self.load_error and languages != ["en"]:
            raise self.load_error

    def readtext(self, image, detail):
        if self.read_error:
            raise self.read_error
        return self.results if detail else [text for _, text, _ in self.results]


@pytest.fixture(autouse=True)
def reader(monkeypatch):
    """Install a fake easyocr, so that no test loads the real one."""
    fake = type(
        "Reader",
        (FakeReader,),
        {"loaded": [], "results": [], "load_error": None, "read_error": None},
    )
    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=fake))
    return fake


@every_read
def test_a_failed_read_raises(reader, read):
    reader.read_error = RuntimeError("out of memory")

    with pytest.raises(OCRError, match="out of memory"):
        read(EasyOCREngine())


@every_read
def test_a_missing_package_raises_and_says_what_to_install(monkeypatch, read):
    monkeypatch.setitem(sys.modules, "easyocr", None)

    with pytest.raises(OCRError, match=r"pip install .*qontinui\[ml\]"):
        read(EasyOCREngine())


@every_read
def test_an_image_without_text_is_not_an_error(read):
    assert not read(EasyOCREngine())


@pytest.mark.parametrize(
    "read",
    [
        lambda engine: engine.extract_text(IMAGE, ["xx", "en"]),
        lambda engine: engine.get_text_regions(IMAGE, ["xx", "en"]),
        lambda engine: engine.extract_text_from_region(
            IMAGE, (0, 0, 50, 50), ["xx", "en"]
        ),
    ],
    ids=["extract_text", "get_text_regions", "extract_text_from_region"],
)
def test_a_language_that_cannot_be_loaded_is_named_and_not_replaced(reader, read):
    reader.load_error = ValueError("not supported")
    reader.results = [(BOX, "read as English", 0.9)]

    with pytest.raises(OCRError, match=r"\['xx', 'en'\].*not supported"):
        read(EasyOCREngine())

    assert reader.loaded == [["xx", "en"]]


def test_text_that_was_read_is_returned(reader):
    reader.results = [(BOX, "Save", 0.9)]
    engine = EasyOCREngine()

    assert engine.extract_text(IMAGE) == "Save"
    assert engine.extract_text_from_region(IMAGE, (0, 0, 50, 50)) == "Save"
    (region,) = engine.get_text_regions(IMAGE)
    assert region.bounds == (10, 20, 50, 20)
    assert engine.find_text(IMAGE, "save").region == region
    (match,) = engine.find_all_text(IMAGE, "save")
    assert match.region == region
    assert reader.loaded == [["en"]]


def test_an_exact_match_goes_before_a_similar_one(reader):
    reader.results = [(BOX, "Saved", 0.9), (BOX, "Save", 0.9)]

    match = EasyOCREngine().find_text(IMAGE, "Save")

    assert (match.text, match.similarity) == ("Save", 1.0)


def test_every_listed_language_is_one_easyocr_has():
    languages = EasyOCREngine().get_supported_languages()

    assert set(languages) <= EASYOCR_LANGUAGES
    assert {"en", "ch_sim"} <= set(languages)


def test_a_capture_says_that_its_text_could_not_be_read(reader):
    reader.read_error = RuntimeError("out of memory")
    screen = MagicMock()
    screen.capture_screen.return_value = IMAGE
    hal = SimpleNamespace(
        screen_capture=screen, accessibility_capture=None, ocr_engine=EasyOCREngine()
    )

    capture = asyncio.run(PairedCaptureService(hal).capture())

    assert "out of memory" in capture.metadata["ocr_error"]
