"""Comprehensive tests for OCRNameGenerator with mocked OCR engines.

This test suite puts stand-ins in the place of tesseract and easyocr,
while thoroughly testing the OCR name generator functionality.

Key test areas:
- OCR engine selection and initialization
- Text extraction with both engines (mocked)
- Text sanitization and validation
- Fallback naming strategies
- State name generation
- Empty/corrupt image handling
- Integration with mocked OCR
"""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from qontinui import text_reading
from qontinui.discovery.state_construction.ocr_name_generator import (
    NameValidator,
    OCRNameGenerator,
    generate_element_name,
    generate_state_name_from_screenshot,
)
from qontinui.exceptions import OCRError
from tests.fixtures.screenshot_fixtures import (
    ElementSpec,
    SyntheticScreenshotGenerator,
    create_button_screenshot,
)

IMAGE = np.zeros((200, 300, 3), dtype=np.uint8)


class Engines:
    """Stands in for both OCR packages, and reads `texts` with them.

    A text is given as (text, width, height, confidence).
    """

    def __init__(self):
        self.texts = []
        self.error = None
        self.seen = []

    def _look(self, image):
        self.seen.append(np.asarray(image))
        if self.error:
            raise self.error

    def easyocr(self):
        def reader(languages, gpu, **_kwargs):
            assert (languages, gpu) == (["en"], False)
            return SimpleNamespace(readtext=lines)

        def lines(image, detail=1):
            self._look(image)
            return [
                ([[0, 0], [w, 0], [w, h], [0, h]], text, confidence)
                for text, w, h, confidence in self.texts
            ]

        return SimpleNamespace(Reader=reader)

    def pytesseract(self):
        def image_to_data(image, **_kwargs):
            self._look(image)
            texts, widths, heights, confidences = zip(
                *self.texts, ("", 300, 200, -0.01), strict=True
            )
            places = [0] * len(texts)
            return {
                "text": texts,
                "width": widths,
                "height": heights,
                "conf": [confidence * 100 for confidence in confidences],
            } | dict.fromkeys(("left", "top", "block_num", "par_num", "line_num"), places)

        return SimpleNamespace(
            image_to_data=image_to_data,
            Output=SimpleNamespace(DICT="dict"),
            TesseractNotFoundError=type("TesseractNotFoundError", (OSError,), {}),
        )


@pytest.fixture(autouse=True)
def engines(monkeypatch):
    text_reading._easyocr.cache_clear()
    found = Engines()
    monkeypatch.setitem(sys.modules, "easyocr", found.easyocr())
    monkeypatch.setitem(sys.modules, "pytesseract", found.pytesseract())
    yield found
    text_reading._easyocr.cache_clear()


class TestOCREngineSelection:
    """Test OCR engine selection."""

    def test_auto_takes_the_first_installed_engine(self, monkeypatch):
        assert OCRNameGenerator(engine="auto").engine == "easyocr"

        monkeypatch.setitem(sys.modules, "easyocr", None)
        assert OCRNameGenerator(engine="auto").engine == "tesseract"

        monkeypatch.setitem(sys.modules, "pytesseract", None)
        with pytest.raises(OCRError, match="Neither easyocr nor pytesseract"):
            OCRNameGenerator(engine="auto")

    @pytest.mark.parametrize(
        "engine, package", [("easyocr", "easyocr"), ("tesseract", "pytesseract")]
    )
    def test_an_engine_that_is_not_installed(self, monkeypatch, engine, package):
        monkeypatch.setitem(sys.modules, package, None)
        with pytest.raises(OCRError, match=f"'{engine}' is not installed"):
            OCRNameGenerator(engine=engine)


@pytest.mark.parametrize("engine", ["easyocr", "tesseract"])
class TestTextExtraction:
    """Test reading with both engines."""

    def test_the_texts_are_joined(self, engines, engine):
        engines.texts = [("Save", 9, 9, 0.9), ("File", 9, 9, 0.9), ("As", 9, 9, 0.2)]
        assert OCRNameGenerator(engine)._extract_text(IMAGE) == "Save File As"

    def test_no_text(self, engine):
        assert OCRNameGenerator(engine)._extract_text(IMAGE) == ""
        assert OCRNameGenerator(engine)._extract_prominent_text(IMAGE) == ""

    @pytest.mark.parametrize("image", [None, np.array([])])
    def test_no_image(self, engines, engine, image):
        engines.texts = [("Save", 9, 9, 0.9)]
        assert OCRNameGenerator(engine)._extract_text(image) == ""
        assert OCRNameGenerator(engine)._extract_prominent_text(image) == ""

    def test_the_engine_gets_rgb(self, engines, engine):
        blue = IMAGE.copy()
        blue[:, :, 0] = 255
        OCRNameGenerator(engine)._extract_text(blue)
        [seen] = engines.seen
        assert seen[0, 0].tolist() == [0, 0, 255]

    def test_a_failed_reading_gives_a_fallback_name_and_the_reason(
        self, engines, engine, caplog
    ):
        engines.error = RuntimeError("out of memory")
        generator = OCRNameGenerator(engine)

        name = generator.generate_name_from_image(IMAGE, "button")
        assert name.startswith("button_300x200_")
        assert "out of memory" in caplog.text

        caplog.clear()
        assert generator._extract_prominent_text(IMAGE) == ""
        assert "out of memory" in caplog.text
        assert generator.generate_state_name(IMAGE).startswith("state_300x200_")


class TestProminentTextExtraction:
    """Test extraction of prominent text (headings, titles)."""

    def test_easyocr_takes_the_largest_line(self, engines):
        engines.texts = [
            ("Tall", 20, 50, 0.9),
            ("Large Heading", 190, 40, 0.3),
            ("Medium", 70, 20, 0.85),
        ]
        prominent = OCRNameGenerator("easyocr")._extract_prominent_text(IMAGE)
        assert prominent == "Large Heading"

    def test_tesseract_takes_the_tallest_word_it_is_sure_of(self, engines):
        engines.texts = [
            ("Doubtful", 100, 50, 0.4),
            ("Wide", 200, 12, 0.85),
            ("Tall", 20, 36, 0.92),
        ]
        prominent = OCRNameGenerator("tesseract")._extract_prominent_text(IMAGE)
        assert prominent == "Tall"


class TestGenerateNameFromImage:
    """Test generate_name_from_image with mocked OCR."""

    @pytest.fixture
    def mock_generator(self):
        """Create generator with mocked extraction."""
        return OCRNameGenerator(engine="easyocr")

    def test_generate_with_extracted_text(self, mock_generator):
        """Test name generation when text is extracted.

        Verifies:
            - Extracted text is sanitized and used
            - Context suffix is added
        """
        image = np.zeros((40, 120, 3), dtype=np.uint8)

        # Mock text extraction
        with patch.object(mock_generator, "_extract_text", return_value="Save File"):
            name = mock_generator.generate_name_from_image(image, context="button")

        assert name == "save_file_button"

    def test_generate_short_text_adds_context(self, mock_generator):
        """Test that short text gets context prefix.

        Verifies:
            - Very short text gets context added
        """
        image = np.zeros((40, 120, 3), dtype=np.uint8)

        with patch.object(mock_generator, "_extract_text", return_value="OK"):
            name = mock_generator.generate_name_from_image(image, context="button")

        # Short text should get context
        assert "button" in name
        assert "ok" in name

    def test_generate_no_text_fallback(self, mock_generator):
        """Test fallback when no text extracted.

        Verifies:
            - Uses fallback naming strategy
            - Includes context and dimensions
        """
        image = np.zeros((100, 200, 3), dtype=np.uint8)

        with patch.object(mock_generator, "_extract_text", return_value=""):
            name = mock_generator.generate_name_from_image(image, context="icon")

        assert "icon" in name
        # Should include dimensions or hash
        assert name.replace("_", "").replace("x", "").replace("icon", "").isalnum()

    def test_generate_with_generic_context(self, mock_generator):
        """Test with generic context.

        Verifies:
            - Generic context is handled correctly
        """
        image = np.zeros((50, 100, 3), dtype=np.uint8)

        with patch.object(mock_generator, "_extract_text", return_value="Label"):
            name = mock_generator.generate_name_from_image(image, context="generic")

        assert name == "label"


class TestGenerateStateName:
    """Test state name generation with mocked OCR."""

    @pytest.fixture
    def mock_generator(self):
        """Create generator with mocked extraction."""
        return OCRNameGenerator(engine="easyocr")

    def test_generate_from_title_bar(self, mock_generator):
        """Test name generation from title bar text.

        Verifies:
            - Title bar region is checked first
            - Text is sanitized
        """
        screenshot = np.zeros((600, 800, 3), dtype=np.uint8)

        with patch.object(mock_generator, "_extract_text") as mock_extract:
            # First call: title bar has text
            mock_extract.return_value = "Settings Menu"

            name = mock_generator.generate_state_name(screenshot)

        assert name == "settings_menu"

    def test_generate_from_prominent_text(self, mock_generator):
        """Test fallback to prominent text when no title bar.

        Verifies:
            - Prominent text is used when title bar empty
        """
        screenshot = np.zeros((600, 800, 3), dtype=np.uint8)

        with patch.object(mock_generator, "_extract_text", return_value=""):
            with patch.object(
                mock_generator, "_extract_prominent_text", return_value="Main Dashboard"
            ):
                name = mock_generator.generate_state_name(screenshot)

        assert name == "main_dashboard"

    def test_generate_from_detected_regions(self, mock_generator):
        """Test using pre-detected text regions.

        Verifies:
            - Largest region in upper half is used
        """
        screenshot = np.zeros((600, 800, 3), dtype=np.uint8)

        regions = [
            {
                "text": "Footer Text",
                "x": 100,
                "y": 500,
                "width": 200,
                "height": 30,
                "area": 6000,
            },
            {
                "text": "Inventory",
                "x": 100,
                "y": 50,
                "width": 300,
                "height": 40,
                "area": 12000,
            },
            {
                "text": "Small",
                "x": 400,
                "y": 100,
                "width": 50,
                "height": 20,
                "area": 1000,
            },
        ]

        with patch.object(mock_generator, "_extract_text", return_value=""):
            with patch.object(
                mock_generator, "_extract_prominent_text", return_value=""
            ):
                name = mock_generator.generate_state_name(
                    screenshot, detected_text_regions=regions
                )

        assert name == "inventory"

    def test_generate_empty_screenshot(self, mock_generator):
        """Test with empty screenshot.

        Verifies:
            - Returns 'empty_state' for None/empty array
        """
        assert mock_generator.generate_state_name(None) == "empty_state"
        assert mock_generator.generate_state_name(np.array([])) == "empty_state"

    def test_generate_fallback_to_hash(self, mock_generator):
        """Test fallback to hash-based name.

        Verifies:
            - Uses hash when all text extraction fails
        """
        screenshot = np.zeros((600, 800, 3), dtype=np.uint8)

        with patch.object(mock_generator, "_extract_text", return_value=""):
            with patch.object(
                mock_generator, "_extract_prominent_text", return_value=""
            ):
                name = mock_generator.generate_state_name(screenshot)

        assert name.startswith("state_")
        assert "800x600" in name or "600x800" in name


class TestTextSanitizationComprehensive:
    """Comprehensive tests for text sanitization."""

    @pytest.fixture
    def generator(self):
        """Create generator (engine doesn't matter for sanitization)."""
        return OCRNameGenerator(engine="easyocr")

    def test_sanitize_special_chars_comprehensive(self, generator):
        """Test sanitization of various special characters.

        Verifies:
            - All special chars are removed or replaced
        """
        test_cases = [
            ("Hello@World", "hello_world"),
            ("Test#123", "test_123"),
            ("Price$99", "price_99"),
            # Leading digit gets the "n_" identifier-safety prefix, consistent
            # with test_sanitize_text_numeric_start ("123 Main" -> "n_123_main").
            # Generated names must satisfy str.isidentifier() (asserted ~17x
            # across this suite); "50_off" would be an invalid identifier.
            ("50%Off", "n_50_off"),
            ("C++Code", "c_code"),
            ("Email: test@example.com", "email_test_example_com"),
        ]

        for input_text, expected in test_cases:
            result = generator._sanitize_text(input_text)
            assert result == expected, f"Failed for: {input_text}"

    def test_sanitize_unicode_characters(self, generator):
        """Test handling of unicode characters.

        Verifies:
            - Unicode chars are removed (not ASCII)
        """
        result = generator._sanitize_text("Café Menu")
        # Non-ASCII chars should be removed
        assert result.isascii()
        assert result.isidentifier()

    def test_sanitize_path_separators(self, generator):
        """Test handling of path-like strings.

        Verifies:
            - Path separators become underscores
        """
        assert generator._sanitize_text("File/Path/Here") == "file_path_here"
        assert generator._sanitize_text("C:\\Windows\\System") == "c_windows_system"

    def test_sanitize_multiple_spaces(self, generator):
        """Test collapsing multiple spaces.

        Verifies:
            - Multiple spaces become single underscore
        """
        assert generator._sanitize_text("Too    Many     Spaces") == "too_many_spaces"

    def test_sanitize_mixed_separators(self, generator):
        """Test mixed separator characters.

        Verifies:
            - All separators normalized to underscore
        """
        result = generator._sanitize_text("Mixed-Text_With.Separators/Here")
        assert result == "mixed_text_with_separators_here"

    def test_sanitize_leading_trailing(self, generator):
        """Test removal of leading/trailing special chars.

        Verifies:
            - Leading/trailing underscores removed
        """
        assert generator._sanitize_text("_Leading") == "leading"
        assert generator._sanitize_text("Trailing_") == "trailing"
        assert generator._sanitize_text("__Both__") == "both"

    def test_sanitize_numeric_start_prefix(self, generator):
        """Test prefixing numbers at start.

        Verifies:
            - Numbers at start get 'n_' prefix
        """
        result = generator._sanitize_text("123Test")
        assert result == "n_123test"
        assert result.isidentifier()

    def test_sanitize_truncation_at_underscore(self, generator):
        """Test that truncation respects word boundaries.

        Verifies:
            - Long text truncated at underscore
        """
        long_text = "this_is_a_very_long_text_that_needs_to_be_truncated_properly"
        result = generator._sanitize_text(long_text)

        assert len(result) <= 50
        # Should end at underscore boundary
        assert not result.endswith("_")

    def test_sanitize_all_special_chars_becomes_unnamed(self, generator):
        """Test that pure special chars become 'unnamed'.

        Verifies:
            - Returns 'unnamed' when no valid chars remain
        """
        assert generator._sanitize_text("!@#$%^&*()") == "unnamed"
        assert generator._sanitize_text("     ") == "unnamed"
        assert generator._sanitize_text("___") == "unnamed"


class TestNameValidatorComprehensive:
    """Comprehensive tests for NameValidator."""

    def test_is_valid_identifier_edge_cases(self):
        """Test edge cases for identifier validation.

        Verifies:
            - Various edge cases are handled correctly
        """
        # Valid cases
        assert NameValidator.is_valid_identifier("_private")
        assert NameValidator.is_valid_identifier("__dunder__")
        assert NameValidator.is_valid_identifier("name123")
        assert NameValidator.is_valid_identifier("CamelCase")
        assert NameValidator.is_valid_identifier("snake_case")

        # Invalid cases
        assert not NameValidator.is_valid_identifier("123start")
        assert not NameValidator.is_valid_identifier("has-hyphen")
        assert not NameValidator.is_valid_identifier("has space")
        assert not NameValidator.is_valid_identifier("has.dot")
        assert not NameValidator.is_valid_identifier("class")  # keyword
        assert not NameValidator.is_valid_identifier("")

    def test_is_meaningful_comprehensive(self):
        """Test comprehensive meaningful name detection.

        Verifies:
            - Various patterns are correctly classified
        """
        # Meaningful names
        meaningful = [
            "save_button",
            "main_menu",
            "inventory_screen",
            "player_health",
            "settings_dialog",
        ]
        for name in meaningful:
            assert NameValidator.is_meaningful(name), f"Should be meaningful: {name}"

        # Not meaningful (fallback patterns)
        not_meaningful = [
            "element_12345",
            "state_789",
            "unnamed",
            "600x800",
            "element_456",
            "ab",  # Too short
            "123456789",  # Mostly numeric
        ]
        for name in not_meaningful:
            assert not NameValidator.is_meaningful(
                name
            ), f"Should not be meaningful: {name}"

    def test_suggest_alternative_sequential(self):
        """Test sequential alternative suggestions.

        Verifies:
            - Correctly handles multiple conflicts
        """
        existing = {"button", "button_2", "button_3", "button_4"}

        result = NameValidator.suggest_alternative("button", existing)
        assert result == "button_5"

    def test_suggest_alternative_gaps(self):
        """Test alternative with gaps in numbering.

        Verifies:
            - Fills gaps in numbering sequence
        """
        existing = {"button", "button_2", "button_4"}  # button_3 missing

        result = NameValidator.suggest_alternative("button", existing)
        # Should be button_3 (fills gap) or button_5 (next available)
        # Actually just increments from base, so button_3
        assert result == "button_3"


class TestEmptyAndCorruptImages:
    """Test handling of empty and corrupt images."""

    @pytest.fixture
    def mock_generator(self):
        """Create generator with mocked extraction."""
        return OCRNameGenerator(engine="easyocr")

    def test_single_pixel(self, mock_generator):
        """Test with single pixel image.

        Verifies:
            - Handles minimal image
        """
        with patch.object(mock_generator, "_extract_text", return_value=""):
            tiny = np.zeros((1, 1, 3), dtype=np.uint8)
            name = mock_generator.generate_name_from_image(tiny, "element")

        assert name.isidentifier()

    def test_wrong_dtype(self, mock_generator):
        """Test with unexpected dtype.

        Verifies:
            - Handles different dtypes gracefully
        """
        with patch.object(mock_generator, "_extract_text", return_value=""):
            float_img = np.random.random((100, 100, 3)).astype(np.float64)
            # Should handle without crashing
            name = mock_generator.generate_name_from_image(float_img, "element")

        assert isinstance(name, str)

    def test_wrong_dimensions(self, mock_generator):
        """Test with 1D or 4D array.

        Verifies:
            - Handles unusual dimensions
        """
        with patch.object(mock_generator, "_extract_text", return_value=""):
            # 1D array
            arr_1d = np.zeros(100, dtype=np.uint8)
            name = mock_generator.generate_name_from_image(arr_1d, "element")
            assert isinstance(name, str)


class TestConvenienceFunctionsWithMocking:
    """Test convenience functions with mocked OCR."""

    def test_generate_element_name_convenience(self):
        """Test convenience function for element names.

        Verifies:
            - Function creates generator and generates name
        """
        image = np.zeros((50, 100, 3), dtype=np.uint8)
        name = generate_element_name(image, "button")

        assert isinstance(name, str)
        assert name.isidentifier()

    def test_generate_state_name_convenience(self):
        """Test convenience function for state names.

        Verifies:
            - Function creates generator and generates name
        """
        screenshot = np.zeros((600, 800, 3), dtype=np.uint8)
        name = generate_state_name_from_screenshot(screenshot)

        assert isinstance(name, str)
        assert name.isidentifier()


class TestIntegrationWithSyntheticScreenshots:
    """Integration tests using synthetic screenshots."""

    @pytest.fixture
    def mock_generator(self):
        """Create generator with mocked extraction."""
        return OCRNameGenerator(engine="easyocr")

    def test_button_screenshot_naming(self, mock_generator):
        """Test naming from synthetic button screenshot.

        Verifies:
            - Generates valid names for button images
        """
        screenshot, buttons = create_button_screenshot(num_buttons=3)

        with patch.object(mock_generator, "_extract_text", return_value="Main Menu"):
            name = mock_generator.generate_state_name(screenshot)

        assert name == "main_menu"

    def test_multiple_elements_consistent_naming(self, mock_generator):
        """Test that same screenshot produces same name.

        Verifies:
            - Naming is deterministic
        """
        generator = SyntheticScreenshotGenerator()
        elements = [
            ElementSpec("button", x=100, y=100, width=120, height=40, text="Submit")
        ]
        screenshot = generator.generate(width=600, height=400, elements=elements)

        with patch.object(mock_generator, "_extract_text", return_value=""):
            name1 = mock_generator.generate_state_name(screenshot)
            name2 = mock_generator.generate_state_name(screenshot)

        assert name1 == name2


class TestErrorRecovery:
    """Test error recovery and robustness."""

    @pytest.fixture
    def mock_generator(self):
        """Create generator with mocked extraction."""
        return OCRNameGenerator(engine="easyocr")

    def test_cv2_exception_recovery(self, mock_generator):
        """Test recovery from cv2 exceptions.

        Verifies:
            - Handles image processing errors
        """
        # Corrupt image data
        corrupt = np.array(
            [[1, 2], [3, 4]], dtype=np.uint8
        )  # Too small for most operations

        with patch.object(mock_generator, "_extract_text", return_value=""):
            # Should not crash
            name = mock_generator.generate_name_from_image(corrupt, "element")

        assert isinstance(name, str)
        assert name.isidentifier()
