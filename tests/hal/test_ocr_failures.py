"""Text that could not be read is not reported as text that is not there."""

import io
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from qontinui_schemas.testing.assertions import AssertionStatus, BoundingBox

from qontinui import text_reading
from qontinui.discovery.element_detection.omniparser_detector import OmniParserDetector
from qontinui.discovery.region_analysis.base import RegionAnalysisInput
from qontinui.discovery.region_analysis.ocr_text_detector import OCRTextDetector
from qontinui.discovery.region_analysis.window_title_bar_detector import WindowTitleBarDetector
from qontinui.exceptions import OCRError, OCRUnavailableError
from qontinui.extraction.abstract_extractor import ExtractedElement, ExtractionContext
from qontinui.extraction.extractor_config import ElementFilter, ExtractorConfig, SizeThreshold
from qontinui.extraction.vision.models import OCRConfig
from qontinui.extraction.vision.ocr import OCRDetector
from qontinui.extraction.vision.vision_extractor import VisionExtractor
from qontinui.find.backends.omniparser_backend import OmniParserBackend
from qontinui.hal.implementations.easyocr_engine import EasyOCREngine
from qontinui.locators.multi_strategy import MultiStrategyLocator
from qontinui.locators.strategies import ScreenContext, SemanticTextStrategy
from qontinui.rag import segment_vectorizer
from qontinui.rag.runtime import FindOptions, OCRFilter, ProjectDefaults, RuntimeElementFinder
from qontinui.rag.segment_vectorizer import SegmentVectorizer
from qontinui.semantic.processors import ProcessorManager, ocr_processor
from qontinui.semantic.processors.sam3_processor import SAM3Processor
from qontinui.text_reading import is_installed, read_text, read_text_in
from qontinui.vision.environment.discovery import GUIEnvironmentDiscovery
from qontinui.vision.verification.assertions.count import CountAssertion
from qontinui.vision.verification.assertions.text import TextAssertion
from qontinui.vision.verification.assertions.unsearchable import report_unsearchable
from qontinui.vision.verification.assertions.visibility import VisibilityAssertion
from qontinui.vision.verification.config import VisionConfig
from qontinui.vision.verification.detection.ocr import OCREngine
from qontinui.vision.verification.dsl import ElementsVerifier
from qontinui.vision.verification.expect import VisionExpect
from qontinui.vision.verification.locators.region import RegionLocator
from qontinui.vision.verification.locators.text import TextLocator
from tests.sam3_stand_in import Sam3, rectangle

PICTURE = Image.new("RGB", (60, 40))
PIXELS = np.zeros((40, 60, 3), dtype=np.uint8)
NEITHER = "Neither easyocr nor pytesseract is installed"
BOX = [[1, 2], [11, 2], [11, 8], [1, 8]]


class Reader:
    """EasyOCR reader that knows English only; `broken` ones cannot read."""

    broken = False

    def __init__(self, languages, **_kwargs):
        if languages != ["en"]:
            raise ValueError(f"no model for {languages}")

    def readtext(self, _image, detail=1):
        if self.broken:
            raise RuntimeError("out of memory")
        return [(BOX, "Save", 0.9)] if detail else ["Save"]


@pytest.fixture(autouse=True)
def easyocr(monkeypatch):
    text_reading._easyocr.cache_clear()
    monkeypatch.setattr(Reader, "broken", False)
    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=Reader))


@pytest.fixture
def broken(monkeypatch):
    monkeypatch.setattr(Reader, "broken", True)


@pytest.fixture
def does_not_load(monkeypatch, tmp_path):
    """Installs a package whose import fails like one with a missing library."""

    def install(package):
        (tmp_path / f"{package}.py").write_text("raise OSError('c10.dll is missing')")
        monkeypatch.syspath_prepend(tmp_path)
        monkeypatch.delitem(sys.modules, package, raising=False)

    return install


def test_the_engine_does_not_guess_the_orientation(broken):
    with pytest.raises(OCRError, match="out of memory"):
        EasyOCREngine().detect_text_orientation(PICTURE)


class TestReadText:
    def test_auto_reads_with_what_is_installed(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "pytesseract", tesseract("Word"))
        assert [found.text for found in read_text(PIXELS)] == ["Save"]

        monkeypatch.setitem(sys.modules, "easyocr", None)
        assert [found.text for found in read_text(PIXELS)] == ["Word"]

        monkeypatch.setitem(sys.modules, "pytesseract", None)
        with pytest.raises(OCRError, match=NEITHER):
            read_text(PIXELS)

    def test_auto_does_not_hide_an_easyocr_that_is_broken(self, monkeypatch, broken):
        monkeypatch.setitem(sys.modules, "pytesseract", tesseract("Word"))
        with pytest.raises(OCRError, match="out of memory"):
            read_text(PIXELS)

    @pytest.mark.parametrize("engine", ["easyocr", "auto"])
    def test_an_easyocr_that_does_not_load(self, monkeypatch, does_not_load, engine):
        monkeypatch.setitem(sys.modules, "pytesseract", tesseract("Word"))
        does_not_load("easyocr")

        assert is_installed("easyocr")
        assert OCRDetector(OCRConfig()).is_available
        with pytest.raises(OCRError, match="c10.dll is missing") as error:
            read_text(PIXELS, engine)
        assert isinstance(error.value.__cause__, OSError)
        # A library that did not load can load later, so it is still waited for
        assert not isinstance(error.value, OCRUnavailableError)

    def test_easyocr_uses_the_cpu_if_torch_does_not_load(self, does_not_load):
        does_not_load("torch")
        assert EasyOCREngine().use_gpu is False
        assert [found.text for found in read_text(PIXELS)] == ["Save"]

    @pytest.mark.parametrize(
        "bbox, seen",
        [((10, 5, 20, 8), (8, 20)), ((-5, 30, 15, 30), (10, 10)), ((60, 0, 5, 5), None)],
    )
    def test_a_part_is_read_without_the_rest(self, monkeypatch, bbox, seen):
        pixels = PIXELS.copy()
        x, y, w, h = bbox
        pixels[max(y, 0) : y + h, max(x, 0) : x + w] = 255
        images = []
        module = tesseract("Save")
        read = module.image_to_data
        module.image_to_data = lambda image, **options: (
            images.append(image) or read(image, **options)
        )
        monkeypatch.setitem(sys.modules, "pytesseract", module)

        assert read_text_in(pixels, bbox) == ("Save" if seen else None)
        assert [image.shape[:2] for image in images] == ([seen] if seen else [])
        assert all((image == 255).all() for image in images)

    def test_each_language_and_device_has_its_reader(self, monkeypatch):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        monkeypatch.setitem(sys.modules, "torch", torch)
        created = []

        class Any(Reader):
            def __init__(self, languages, gpu, **_kwargs):
                created.append((languages, gpu))

        monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=Any))
        wanted = [(["en"], False), (["de"], False), (["en"], True)]
        for languages, gpu in wanted * 2:
            read_text(PIXELS, "easyocr", languages, use_gpu=gpu)

        assert created == wanted

    @pytest.mark.parametrize("code", ["de", "deu"])
    def test_each_engine_gets_its_own_code_of_a_language(self, monkeypatch, code):
        with pytest.raises(OCRError, match=r"\['de'\]"):
            read_text(PIXELS, "easyocr", [code])

        module = tesseract("Datei")
        monkeypatch.setitem(sys.modules, "pytesseract", module)
        read_text(PIXELS, "tesseract", ["en", code])
        assert module.languages == ["eng+deu"]


def test_the_vision_detector_gives_the_reason(monkeypatch, broken):
    with pytest.raises(OCRError, match="out of memory"):
        OCRDetector(OCRConfig()).detect(PIXELS, "shot")

    text_reading._easyocr.cache_clear()
    monkeypatch.setitem(sys.modules, "easyocr", None)
    with pytest.raises(OCRError, match="EasyOCR cannot be imported"):
        OCRDetector(OCRConfig()).detect(PIXELS, "shot")


class TestVerification:
    @staticmethod
    def _expect(locator, screen=PIXELS):
        async def capture(force=False):
            return screen

        config = VisionConfig()
        config.wait.default_timeout = 0
        config.screenshot.capture_on_failure = False
        return VisionExpect(
            locator, config, screenshot_manager=SimpleNamespace(capture=capture)
        )

    async def test_the_engines_say_what_is_missing(self, monkeypatch):
        config = VisionConfig()
        for engine, package, name in [
            ("easyocr", "easyocr", "EasyOCR"),
            ("tesseract", "pytesseract", "Tesseract"),
        ]:
            monkeypatch.setitem(sys.modules, package, None)
            config.detection.ocr_engine = engine
            with pytest.raises(OCRError, match=name):
                await OCREngine(config).detect_text(PIXELS)
            with pytest.raises(OCRError, match=name):
                await TextLocator("Save", ocr_engine=engine).find_all(PIXELS)

    @pytest.mark.parametrize(
        "check",
        [
            lambda locator, config: TextAssertion(locator, config).to_have_text(
                "Save", PIXELS
            ),
            lambda locator, config: VisibilityAssertion(locator, config).to_be_visible(PIXELS),
            lambda locator, config: VisibilityAssertion(locator, config).to_be_hidden(PIXELS),
            lambda locator, config: CountAssertion(locator, config).to_have_count(1, PIXELS),
            lambda locator, config: CountAssertion(locator, config).to_have_count_at_least(
                1, PIXELS
            ),
            lambda locator, config: CountAssertion(locator, config).to_have_count_at_most(
                1, PIXELS
            ),
            lambda locator, config: CountAssertion(locator, config).to_have_count_between(
                1, 2, PIXELS
            ),
        ],
    )
    async def test_a_missing_engine_is_not_waited_for(self, monkeypatch, check):
        text_reading._easyocr.cache_clear()
        monkeypatch.setitem(sys.modules, "easyocr", None)
        config = VisionConfig()
        config.wait.default_timeout = 2000
        config.detection.ocr_engine = "easyocr"
        locator = TextLocator("Save", ocr_engine="easyocr")

        result = await check(locator, config)

        assert result.status == AssertionStatus.ERROR
        assert "EasyOCR cannot be imported" in result.error_message
        assert result.retry_count == 0

    @pytest.mark.parametrize("soft", [False, True])
    async def test_an_expectation_does_not_wait_for_a_missing_engine(self, soft):
        looks = []

        class Locator(RegionLocator):
            async def find_all(self, screenshot):
                looks.append(screenshot)
                raise OCRUnavailableError("no engine")

        expect = self._expect(Locator(0, 0, 60, 40))
        expect._config.wait.default_timeout = 2000

        if soft:
            result = await expect.soft().to_be_visible()
            assert result.status == AssertionStatus.ERROR
        else:
            with pytest.raises(OCRUnavailableError):
                await expect.to_be_visible()
        assert len(looks) == 1

    async def test_no_installed_engine_is_unavailable(self, monkeypatch):
        monkeypatch.setattr(text_reading, "is_installed", lambda _engine: False)

        with pytest.raises(OCRUnavailableError, match=NEITHER):
            await TextLocator("Save", ocr_engine="auto").find_all(PIXELS)

    async def test_an_unknown_engine(self):
        config = VisionConfig()
        config.detection.ocr_engine = "paper"
        with pytest.raises(OCRError, match="'paper' is not supported"):
            await OCREngine(config).detect_text(PIXELS)

    async def test_the_engines_say_what_broke(self, broken):
        with pytest.raises(OCRError, match="out of memory"):
            await OCREngine().detect_text(PIXELS)
        for engine in ("easyocr", "auto"):
            with pytest.raises(OCRError, match="out of memory"):
                await TextLocator("Save", ocr_engine=engine).find_all(PIXELS)

    async def test_a_match_in_a_region_has_its_place_on_the_screen(self):
        region = BoundingBox(x=20, y=10, width=30, height=20)
        locator = TextLocator("Save", ocr_engine="easyocr").with_region(region)
        [match] = await locator.find_all(PIXELS)
        assert match.bounds == BoundingBox(x=21, y=12, width=10, height=6)

    async def test_auto_takes_tesseract_when_easyocr_is_missing(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "easyocr", None)
        monkeypatch.setitem(sys.modules, "pytesseract", tesseract("Save"))

        [match] = await TextLocator("Save", ocr_engine="auto").find_all(PIXELS)

        assert match.text == "Save"

        config = VisionConfig()
        config.detection.ocr_engine = "auto"
        [found] = await OCREngine(config).detect_text(PIXELS)
        assert found.metadata == {"engine": "tesseract"}

    @pytest.mark.parametrize(
        "check",
        [
            lambda e: e.to_have_text("Save"),
            lambda e: e.not_().to_have_text("Save"),
            lambda e: e.to_contain_text("Save"),
        ],
    )
    async def test_a_text_assertion_that_could_not_read(self, broken, check):
        locator = RegionLocator(0, 0, 60, 40)

        result = await check(self._expect(locator).soft())
        assert result.status == AssertionStatus.ERROR
        assert "out of memory" in result.error_message

        with pytest.raises(OCRError, match="out of memory"):
            await check(self._expect(locator))

    async def test_an_assertion_whose_engine_does_not_load(self, does_not_load):
        does_not_load("easyocr")
        locator = TextLocator("Save", ocr_engine="easyocr")
        result = await self._expect(locator).soft().to_be_visible()
        assert result.status == AssertionStatus.ERROR
        assert "c10.dll is missing" in result.error_message

    @pytest.mark.parametrize("negate", [False, True])
    async def test_a_search_for_text_that_could_not_read(self, broken, negate):
        def expect():
            e = self._expect(TextLocator("Save", ocr_engine="easyocr"))
            return e.not_() if negate else e

        result = await expect().soft().to_be_visible()
        assert result.status == AssertionStatus.ERROR
        assert "out of memory" in result.error_message

        with pytest.raises(OCRError, match="out of memory"):
            await expect().to_be_visible()

    async def test_elements_that_could_not_be_read(self, broken):
        class Verifier:
            _resolve_target = staticmethod(
                lambda text: TextLocator(text, ocr_engine="easyocr")
            )

            async def _get_screenshot(self):
                return PIXELS

        elements = ElementsVerifier(Verifier(), ["Save"])
        result = await elements.soft().not_().have_count(1)

        assert not result.passed
        assert "out of memory" in result.message

        @report_unsearchable
        async def assertion():
            raise OCRError("out of memory")

        assert (await assertion()).status == AssertionStatus.ERROR


def tesseract(text="", error=None):
    """A pytesseract that reads `text` everywhere, or raises `error`."""

    def data(*_args, **_kwargs):
        if error:
            raise error
        module.languages.append(_kwargs["lang"])
        numbers = ("left", "top", "width", "height", "block_num", "par_num", "line_num")
        return {"text": [text], "conf": [90]} | {n: [5] for n in numbers}

    module = SimpleNamespace(
        image_to_data=data,
        Output=SimpleNamespace(DICT="dict"),
        TesseractNotFoundError=type("TesseractNotFoundError", (OSError,), {}),
        languages=[],
    )
    return module


@pytest.fixture(params=["missing", "broken"])
def no_tesseract(request, monkeypatch):
    """Tesseract that cannot read; the value is the reason."""
    if request.param == "missing":
        monkeypatch.setitem(sys.modules, "pytesseract", None)
        return "Tesseract is not available"
    monkeypatch.setitem(
        sys.modules, "pytesseract", tesseract(error=RuntimeError("no language data"))
    )
    return "no language data"


class TestSegments:
    @pytest.fixture
    def sam(self, monkeypatch):
        """SAM3 that finds one segment."""
        logits = rectangle(5, 5, 40, 20)
        package = Sam3()
        package.by_text = [(logits > 0, (5, 5, 45, 25), 0.9)]
        package.at_point = lambda _x, _y: [(logits, 0.9)]
        for name, module in package.modules.items():
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr(segment_vectorizer, "find_checkpoint", lambda: "sam3.pt")
        return package

    @staticmethod
    def _vectorizer(enable_ocr=True):
        clip = SimpleNamespace(
            encode_image=lambda _image: [1.0], encode_text=lambda _text: [1.0]
        )
        vectorizer = SegmentVectorizer(enable_ocr=enable_ocr)
        vectorizer._clip_embedder = clip
        return vectorizer

    def test_sam3_reads_its_segments(self, monkeypatch, sam):
        monkeypatch.setitem(sys.modules, "pytesseract", tesseract("Save"))
        assert [o.ocr_text for o in SAM3Processor().process(PIXELS).objects] == ["Save"]

        monkeypatch.setitem(sys.modules, "pytesseract", tesseract(""))
        assert [o.ocr_text for o in SAM3Processor().process(PIXELS).objects] == [None]
        assert "ocr_error" not in SAM3Processor().process(PIXELS).objects[0].attributes

    def test_sam3_keeps_the_segments_it_could_not_read(self, sam, no_tesseract, caplog):
        for prompt in (None, "a button"):
            caplog.clear()
            [segment] = SAM3Processor().process(PIXELS, prompt).objects
            assert segment.ocr_text is None
            assert no_tesseract in segment.attributes["ocr_error"]
            assert "Could not read the text of 1 of 1 segments" in caplog.text

    def test_the_vectorizer_gives_the_reason(self, monkeypatch, no_tesseract):
        monkeypatch.setitem(sys.modules, "torch", None)
        framed = PIXELS.copy()
        framed[5:35, 5:55] = 255
        for picture in (PIXELS, framed):
            with pytest.raises(OCRError, match=no_tesseract):
                self._vectorizer().vectorize_screenshot(picture)
            assert self._vectorizer(enable_ocr=False).vectorize_screenshot(picture)

    def test_the_vectorizer_gives_the_reason_for_a_sam3_segment(
        self, monkeypatch, sam, no_tesseract
    ):

        with pytest.raises(OCRError, match=no_tesseract):
            self._vectorizer().vectorize_screenshot(PIXELS)
        [segment] = self._vectorizer(enable_ocr=False).vectorize_screenshot(PIXELS)
        assert segment.ocr_text is None
        assert segment.bbox == (5, 5, 40, 20)
        mask = np.zeros((40, 60), dtype=bool)
        mask[5:25, 5:45] = True
        assert (segment.mask == mask).all()

    def test_an_empty_mask_is_not_a_segment(self, monkeypatch, sam):
        sam.at_point = lambda _x, _y: [(np.full((40, 60), -5.0), 0.9)]

        assert self._vectorizer(enable_ocr=False).vectorize_screenshot(PIXELS) == []

    def test_the_vectorizer_lets_sam3_read_nothing(self, monkeypatch, sam):
        # The vectorizer reads each segment itself, and only if it is asked to
        monkeypatch.setitem(sys.modules, "pytesseract", None)

        assert SegmentVectorizer().sam3_processor.process(PIXELS).objects

    @pytest.mark.parametrize("enable_ocr", [True, False])
    async def test_a_finder_without_ocr_does_not_filter_by_text(
        self, monkeypatch, enable_ocr
    ):
        monkeypatch.setitem(sys.modules, "torch", None)
        element = SimpleNamespace(
            id="e",
            image_embedding=[1.0],
            similarity_threshold=None,
            ocr_text="Save",
            state_id=None,
            source_app=None,
            element_type=None,
            text_description="",
            name="",
            metadata={},
        )

        async def search(**_kwargs):
            return [SimpleNamespace(element=element, score=0.9)]

        finder = RuntimeElementFinder.__new__(RuntimeElementFinder)
        finder.project_defaults = ProjectDefaults()
        finder.embedder = SimpleNamespace(encode_query=lambda _query: [1.0])
        finder.index = SimpleNamespace(search_by_text=search)
        finder.session = None
        finder._enable_ocr = enable_ocr
        finder._segment_vectorizer = self._vectorizer(enable_ocr=False)

        found = await finder.find_element("save", PICTURE)
        assert bool(found) is not enable_ocr

        if not enable_ocr:
            options = FindOptions(ocr_filter=OCRFilter(text="Save"))
            with pytest.raises(OCRError, match="enable_ocr=True"):
                await finder.find_element("save", PICTURE, find_options=options)


def test_the_text_strategy_gives_the_reason(monkeypatch, no_tesseract):
    strategy = SemanticTextStrategy()
    context = ScreenContext(screenshot=PIXELS)
    target = {"text": "Save"}

    with pytest.raises(OCRError, match=no_tesseract):
        strategy.find(target, context)
    [attempt] = MultiStrategyLocator([strategy]).find(target, context).attempts
    assert no_tesseract in attempt.error

    monkeypatch.setitem(sys.modules, "pytesseract", tesseract("Save as"))
    match = strategy.find(target, context)
    assert (match.region.x, match.metadata["text"]) == (5, "Save as")
    assert strategy.find({"text": "Open"}, context) is None


async def test_the_vision_extractor_warns_and_keeps_what_it_found(
    monkeypatch, tmp_path, does_not_load
):
    shot = PIXELS.copy()
    shot[5:35, 5:55] = 255
    Image.fromarray(shot).save(tmp_path / "shot.png")
    context = ExtractionContext(screenshot_path=tmp_path / "shot.png")
    config = ExtractorConfig(
        element_filter=ElementFilter.ALL_VISIBLE, size_threshold=SizeThreshold(1, 1)
    )

    async def box(*_args):
        return [
            ExtractedElement(
                id="cv", element_type="button", bbox=(0, 30, 9, 9), confidence=1.0
            )
        ]

    monkeypatch.setattr(VisionExtractor, "_detect_with_classical_cv", box)

    async def extract():
        result = await VisionExtractor().extract(context, config)
        assert result.is_successful
        return [e.id for e in result.elements], result.warnings

    assert await extract() == (["cv", "ocr_element_0001"], [])

    monkeypatch.setattr(Reader, "broken", True)
    elements, [warning] = await extract()
    assert elements == ["cv"]
    assert "out of memory" in warning
    with pytest.raises(OCRError, match="out of memory"):
        await VisionExtractor().extract_elements(context, config)

    text_reading._easyocr.cache_clear()
    monkeypatch.setitem(sys.modules, "easyocr", None)
    _, [warning] = await extract()
    assert "EasyOCR cannot be imported" in warning

    does_not_load("easyocr")
    elements, [warning] = await extract()
    assert elements == ["cv"]
    assert "c10.dll is missing" in warning

    config.vision.ocr_engine = "paper"
    _, [warning] = await extract()
    assert "'paper' is not supported" in warning


def test_the_semantic_processor_gives_the_reason(monkeypatch):
    for package in ("easyocr", "pytesseract"):
        monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(OCRError, match=NEITHER):
        ocr_processor.OCRProcessor().process(PIXELS)

    monkeypatch.setitem(sys.modules, "pytesseract", tesseract("Save"))
    assert [o.ocr_text for o in ocr_processor.OCRProcessor().process(PIXELS).objects] == ["Save"]

    failing = tesseract(error=RuntimeError("no language data"))
    monkeypatch.setitem(sys.modules, "pytesseract", failing)
    with pytest.raises(OCRError, match="no language data"):
        ocr_processor.OCRProcessor().process(PIXELS)

    manager = ProcessorManager()
    manager.register_processor("ocr", ocr_processor.OCRProcessor())
    for process in (manager.process_with_all, manager.process_parallel):
        with pytest.raises(OCRError, match="no language data"):
            process(PIXELS)


class TestTypography:
    @staticmethod
    async def _discover():
        messages = []
        discovery = GUIEnvironmentDiscovery()
        discovery.set_progress_callback(lambda p: messages.append(p.message))
        environment = await discovery.discover_passive(
            [np.zeros((200, 300, 3), dtype=np.uint8)],
            include_layout=False,
            include_dynamic=False,
            include_elements=False,
        )
        assert environment.colors.screenshots_analyzed == 1
        return environment.typography, discovery.failures, messages

    async def test_a_discovery_tells_that_it_could_not_read(self, monkeypatch):
        typography, failures, messages = await self._discover()
        assert (typography.screenshots_analyzed, failures) == (1, {})
        assert "Completed typography" in messages

        monkeypatch.setattr(Reader, "broken", True)
        typography, failures, messages = await self._discover()
        assert typography.screenshots_analyzed == 0
        assert "out of memory" in failures["typography"]
        assert f"Failed typography: {failures['typography']}" in messages
        assert "Completed typography" not in messages

    async def test_it_falls_back_to_tesseract(self, monkeypatch, no_tesseract):
        monkeypatch.setitem(sys.modules, "easyocr", None)
        _, failures, _ = await self._discover()
        reason = failures["typography"]
        assert no_tesseract in reason or NEITHER in reason

        monkeypatch.setitem(sys.modules, "pytesseract", tesseract("Save"))
        typography, failures, _ = await self._discover()
        assert (typography.screenshots_analyzed, failures) == (1, {})


def test_omniparser_keeps_an_element_it_could_not_read(monkeypatch):
    detector = OmniParserDetector()
    monkeypatch.setattr(detector, "_ensure_loaded", lambda: None)
    boxes = [(0, 0, 20, 10, 0.9, 0), (30, 0, 50, 10, 0.9, 0)]
    monkeypatch.setattr(detector, "_run_yolo", lambda *_args: boxes)
    monkeypatch.setattr(detector, "_run_captioning", lambda *_args: ({1: "gear icon"}, {}))
    detector._ocr_engine = EasyOCREngine()
    backend = OmniParserBackend()
    backend._detector = detector

    def find(text):
        return backend.find(text, PIXELS, {"needle_type": "text"})

    assert find("Save")
    assert find("Open file") == []

    monkeypatch.setattr(Reader, "broken", True)
    elements = detector.detect_from_numpy(PIXELS)
    assert [e.label for e in elements] == [None, "gear icon"]
    assert all("out of memory" in e.metadata["label_error"] for e in elements)
    assert find("gear icon")
    with pytest.raises(RuntimeError, match="2 of 2 elements .*out of memory"):
        find("Save")


async def test_a_title_bar_says_why_it_has_no_title(monkeypatch, no_tesseract, caplog):
    window = np.random.default_rng(0).integers(0, 256, (200, 400, 3), dtype=np.uint8)
    window[:60] = 255
    window[10:45, 10:390] = 90
    encoded = io.BytesIO()
    Image.fromarray(window).save(encoded, "PNG")

    async def title_bar():
        # The bar itself, as finding it is not what is tested
        detector = WindowTitleBarDetector()
        monkeypatch.setattr(
            detector, "_find_horizontal_bars", lambda _gray: [(10, 10, 380, 35)]
        )
        result = await detector.analyze(
            RegionAnalysisInput(
                annotation_set_id=None, screenshots=[{}], screenshot_data=[encoded.getvalue()]
            )
        )
        return next(r for r in result.regions if r.region_type.value == "title_bar")

    bar = await title_bar()
    assert no_tesseract in bar.metadata["ocr_error"]
    assert no_tesseract in caplog.text

    monkeypatch.setitem(sys.modules, "pytesseract", tesseract("Settings"))
    bar = await title_bar()
    assert bar.label == bar.metadata["title_text"] == "Settings"
    assert "ocr_error" not in bar.metadata


async def test_the_text_region_detector_gives_the_reason(no_tesseract):
    encoded = io.BytesIO()
    PICTURE.save(encoded, "PNG")
    shot = RegionAnalysisInput(
        annotation_set_id=None, screenshots=[{}], screenshot_data=[encoded.getvalue()]
    )
    with pytest.raises(OCRError, match=no_tesseract):
        await OCRTextDetector().analyze(shot)


@pytest.mark.parametrize("level, texts", [("word", ["Save", "as"]), ("line", ["Save as"])])
async def test_the_text_region_detector_reads_words_or_lines(monkeypatch, level, texts):
    module = tesseract("Save as")
    monkeypatch.setitem(sys.modules, "pytesseract", module)
    data = module.image_to_data

    def two_words(*args, **kwargs):
        return {k: v * 2 for k, v in data(*args, **kwargs).items()} | {"text": ["Save", "as"]}

    module.image_to_data = two_words
    encoded = io.BytesIO()
    PICTURE.save(encoded, "PNG")
    shot = RegionAnalysisInput(
        annotation_set_id=None, screenshots=[{}], screenshot_data=[encoded.getvalue()]
    )
    config = {"level": level, "merge_nearby": False}

    result = await OCRTextDetector(config).analyze(shot)

    assert [region.metadata["text"] for region in result.regions] == texts
    with pytest.raises(ValueError, match="'block'"):
        OCRTextDetector({"level": "block"})
