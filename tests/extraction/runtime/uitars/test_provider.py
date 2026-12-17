"""Tests for UI-TARS inference providers."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Add src to path for direct import
src_path = Path(__file__).parent.parent.parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

from qontinui.extraction.runtime.uitars.config import UITARSSettings  # noqa: E402
from qontinui.extraction.runtime.uitars.models import (  # noqa: E402
    UITARSActionType,
    UITARSInferenceRequest,
)
from qontinui.extraction.runtime.uitars.provider import (  # noqa: E402
    HuggingFaceEndpointProvider,
    LocalTransformersProvider,
    VLLMProvider,
    create_provider,
)


class TestParseOutput:
    """Test output parsing for all providers."""

    def setup_method(self):
        """Set up test fixtures."""
        self.settings = UITARSSettings()
        self.provider = LocalTransformersProvider(self.settings)

    def test_parse_click_action(self):
        """Test parsing click action."""
        raw_output = """Thought: I see a submit button in the lower right corner.
Action: click(500, 300)"""

        thought, action = self.provider.parse_output(raw_output)

        assert "submit button" in thought.reasoning.lower()
        assert action.action_type == UITARSActionType.CLICK
        assert action.x == 500
        assert action.y == 300

    def test_parse_double_click_action(self):
        """Test parsing double click action."""
        raw_output = """Thought: Need to double click to open the file.
Action: double_click(250, 150)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.DOUBLE_CLICK
        assert action.x == 250
        assert action.y == 150

    def test_parse_right_click_action(self):
        """Test parsing right click action."""
        raw_output = """Thought: Opening context menu.
Action: right_click(400, 200)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.RIGHT_CLICK
        assert action.x == 400
        assert action.y == 200

    def test_parse_type_action_with_coords(self):
        """Test parsing type action with coordinates."""
        raw_output = """Thought: Typing in the search box.
Action: type(300, 100, 'hello world')"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.TYPE
        assert action.x == 300
        assert action.y == 100
        assert action.text == "hello world"

    def test_parse_type_action_text_only(self):
        """Test parsing type action with text only."""
        raw_output = """Thought: Typing text.
Action: type('test input')"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.TYPE
        assert action.text == "test input"

    def test_parse_scroll_with_direction_only(self):
        """Test parsing scroll action with direction only."""
        raw_output = """Thought: Scrolling down to see more content.
Action: scroll(down)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.SCROLL
        assert action.scroll_direction == "down"
        assert action.scroll_amount == 100  # Default

    def test_parse_scroll_with_coords_and_amount(self):
        """Test parsing scroll action with coordinates and amount."""
        raw_output = """Thought: Scrolling in the list area.
Action: scroll(400, 300, up, 200)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.SCROLL
        assert action.x == 400
        assert action.y == 300
        assert action.scroll_direction == "up"
        assert action.scroll_amount == 200

    def test_parse_hover_action(self):
        """Test parsing hover action."""
        raw_output = """Thought: Hovering over the menu item.
Action: hover(350, 175)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.HOVER
        assert action.x == 350
        assert action.y == 175

    def test_parse_drag_action(self):
        """Test parsing drag action."""
        raw_output = """Thought: Dragging the slider.
Action: drag(100, 200, 300, 200)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.DRAG
        assert action.x == 100
        assert action.y == 200
        assert action.end_x == 300
        assert action.end_y == 200

    def test_parse_hotkey_action(self):
        """Test parsing hotkey action."""
        raw_output = """Thought: Saving the file.
Action: hotkey(ctrl, s)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.HOTKEY
        assert action.keys == ["ctrl", "s"]

    def test_parse_wait_action(self):
        """Test parsing wait action."""
        raw_output = """Thought: Waiting for page to load.
Action: wait(2.5)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.WAIT
        assert action.duration == 2.5

    def test_parse_done_action(self):
        """Test parsing done action."""
        raw_output = """Thought: Task is complete.
Action: done()"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.DONE

    def test_parse_click_with_float_coords(self):
        """Test parsing click with float coordinates."""
        raw_output = """Thought: Clicking button.
Action: click(123.5, 456.7)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.CLICK
        assert action.x == 123
        assert action.y == 456

    def test_parse_empty_thought(self):
        """Test parsing output with empty thought."""
        raw_output = """Action: click(100, 200)"""

        thought, action = self.provider.parse_output(raw_output)

        assert thought.reasoning == ""
        assert action.action_type == UITARSActionType.CLICK

    def test_parse_multiline_thought(self):
        """Test parsing multi-line thought."""
        raw_output = """Thought: First, I observe the screen.
Then I see a button.
Finally, I will click it.
Action: click(100, 200)"""

        thought, action = self.provider.parse_output(raw_output)

        assert "First" in thought.reasoning
        assert "button" in thought.reasoning
        assert action.action_type == UITARSActionType.CLICK

    def test_parse_case_insensitive(self):
        """Test case-insensitive parsing."""
        raw_output = """THOUGHT: Testing case.
ACTION: CLICK(100, 200)"""

        thought, action = self.provider.parse_output(raw_output)

        assert thought.reasoning == "Testing case."
        assert action.action_type == UITARSActionType.CLICK

    def test_parse_unknown_action_defaults_to_wait(self):
        """Test unknown action type defaults to WAIT."""
        raw_output = """Thought: Unknown action.
Action: unknown_action(100, 200)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.WAIT

    def test_parse_missing_action_defaults_to_wait(self):
        """Test missing action defaults to WAIT."""
        raw_output = """Thought: No action specified."""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.WAIT

    def test_parse_invalid_coordinates_handled(self):
        """Test invalid coordinates are handled gracefully."""
        raw_output = """Thought: Bad coords.
Action: click(abc, def)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.CLICK
        assert action.x is None
        assert action.y is None

    def test_raw_output_stored(self):
        """Test raw output is stored in action."""
        raw_output = """Thought: Test.
Action: click(100, 200)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.raw_output == raw_output


class TestImageToBase64:
    """Test image to base64 conversion."""

    def setup_method(self):
        """Set up test fixtures."""
        self.settings = UITARSSettings()
        self.provider = LocalTransformersProvider(self.settings)

    def test_convert_rgb_image(self):
        """Test converting RGB numpy array to base64."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[50, 50] = [255, 0, 0]  # Red pixel

        base64_str = self.provider._image_to_base64(image)

        assert isinstance(base64_str, str)
        assert len(base64_str) > 0

    def test_convert_larger_image(self):
        """Test converting larger image."""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        base64_str = self.provider._image_to_base64(image)

        assert isinstance(base64_str, str)


class TestCreateProvider:
    """Test provider factory function."""

    def test_create_cloud_provider(self):
        """Test creating cloud provider."""
        settings = UITARSSettings(
            provider="cloud",
            huggingface_endpoint="https://test.endpoint.com",
        )

        provider = create_provider(settings)

        assert isinstance(provider, HuggingFaceEndpointProvider)
        assert provider.settings == settings

    def test_create_local_transformers_provider(self):
        """Test creating local transformers provider."""
        settings = UITARSSettings(provider="local_transformers")

        provider = create_provider(settings)

        assert isinstance(provider, LocalTransformersProvider)

    def test_create_vllm_provider(self):
        """Test creating vLLM provider."""
        settings = UITARSSettings(provider="local_vllm")

        provider = create_provider(settings)

        assert isinstance(provider, VLLMProvider)

    def test_create_invalid_provider_raises_error(self):
        """Test that invalid provider raises ValueError."""
        settings = UITARSSettings()
        settings.provider = "invalid_provider"  # type: ignore[assignment]

        try:
            create_provider(settings)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Unknown provider" in str(e)


class TestHuggingFaceEndpointProvider:
    """Test HuggingFace endpoint provider."""

    def setup_method(self):
        """Set up test fixtures."""
        self.settings = UITARSSettings(
            provider="cloud",
            huggingface_endpoint="https://test.endpoint.com",
            huggingface_api_token="hf_test_token",
        )
        self.provider = HuggingFaceEndpointProvider(self.settings)

    def test_not_available_without_endpoint(self):
        """Test provider not available without endpoint configured."""
        settings = UITARSSettings(provider="cloud")
        provider = HuggingFaceEndpointProvider(settings)

        assert provider.is_available() is False

    def test_not_available_without_initialization(self):
        """Test provider not available before initialization."""
        assert self.provider._initialized is False
        assert self.provider.is_available() is False

    def test_initialize_creates_client(self):
        """Test initialize creates HTTP client."""
        mock_httpx = MagicMock()
        mock_client_instance = MagicMock()
        mock_httpx.Client.return_value = mock_client_instance
        mock_httpx.Timeout = MagicMock()

        with patch.dict(sys.modules, {"httpx": mock_httpx}):
            # Need fresh provider to use mock
            provider = HuggingFaceEndpointProvider(self.settings)
            provider.initialize()

            assert provider._initialized is True
            mock_httpx.Client.assert_called_once()

    def test_infer_returns_result(self):
        """Test inference returns parsed result."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "generated_text": "Thought: Test\nAction: click(100, 200)"
        }
        mock_client = MagicMock()
        mock_client.post.return_value = mock_response

        mock_httpx = MagicMock()
        mock_httpx.Client.return_value = mock_client
        mock_httpx.Timeout = MagicMock()

        with patch.dict(sys.modules, {"httpx": mock_httpx}):
            # Need fresh provider to use mock
            provider = HuggingFaceEndpointProvider(self.settings)
            provider.initialize()

            image = np.zeros((100, 100, 3), dtype=np.uint8)
            request = UITARSInferenceRequest(image=image, prompt="Click button")

            result = provider.infer(request)

            assert result.success is True
            assert result.provider == "huggingface_endpoint"


class TestLocalTransformersProvider:
    """Test local transformers provider."""

    def setup_method(self):
        """Set up test fixtures."""
        self.settings = UITARSSettings(
            provider="local_transformers",
            model_size="2B",
            quantization="int4",
        )
        self.provider = LocalTransformersProvider(self.settings)

    def test_not_available_before_init(self):
        """Test provider not available before initialization."""
        assert self.provider.is_available() is False

    def test_available_after_model_loaded(self):
        """Test provider available after model loaded."""
        self.provider._initialized = True
        self.provider._model = MagicMock()

        assert self.provider.is_available() is True


class TestVLLMProvider:
    """Test vLLM provider."""

    def setup_method(self):
        """Set up test fixtures."""
        self.settings = UITARSSettings(
            provider="local_vllm",
            vllm_server_url="http://localhost:8000",
        )
        self.provider = VLLMProvider(self.settings)

    def test_not_available_before_init(self):
        """Test provider not available before initialization."""
        assert self.provider.is_available() is False

    def test_initialize_creates_client(self):
        """Test initialize creates HTTP client."""
        mock_httpx = MagicMock()
        mock_client_instance = MagicMock()
        mock_httpx.Client.return_value = mock_client_instance
        mock_httpx.Timeout = MagicMock()

        with patch.dict(sys.modules, {"httpx": mock_httpx}):
            # Need fresh provider to use mock
            provider = VLLMProvider(self.settings)
            provider.initialize()

            assert provider._initialized is True
            mock_httpx.Client.assert_called_once()

    def test_infer_uses_openai_format(self):
        """Test inference uses OpenAI-compatible format."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Thought: Test\nAction: click(100, 200)"}}],
            "usage": {"completion_tokens": 10},
        }
        mock_client = MagicMock()
        mock_client.post.return_value = mock_response

        mock_httpx = MagicMock()
        mock_httpx.Client.return_value = mock_client
        mock_httpx.Timeout = MagicMock()

        with patch.dict(sys.modules, {"httpx": mock_httpx}):
            provider = VLLMProvider(self.settings)
            provider.initialize()

            image = np.zeros((100, 100, 3), dtype=np.uint8)
            request = UITARSInferenceRequest(image=image, prompt="Test")

            result = provider.infer(request)

            # Check OpenAI endpoint was called
            mock_client.post.assert_called_once()
            call_args = mock_client.post.call_args
            assert call_args[0][0] == "/v1/chat/completions"
            assert result.provider == "vllm"


class TestActionParsingEdgeCases:
    """Test edge cases in action parsing."""

    def setup_method(self):
        """Set up test fixtures."""
        self.settings = UITARSSettings()
        self.provider = LocalTransformersProvider(self.settings)

    def test_parse_action_with_quoted_params(self):
        """Test parsing action with quoted parameters."""
        raw_output = """Thought: Typing text.
Action: type("hello world")"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.TYPE
        assert action.text == "hello world"

    def test_parse_action_with_single_quotes(self):
        """Test parsing action with single quotes."""
        raw_output = """Thought: Test.
Action: type('test text')"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.text == "test text"

    def test_parse_scroll_direction_variants(self):
        """Test parsing various scroll directions."""
        for direction in ["up", "down", "left", "right"]:
            raw_output = f"""Thought: Scrolling.
Action: scroll({direction})"""

            thought, action = self.provider.parse_output(raw_output)

            assert action.action_type == UITARSActionType.SCROLL
            assert action.scroll_direction == direction

    def test_parse_hotkey_multiple_keys(self):
        """Test parsing hotkey with multiple keys."""
        raw_output = """Thought: Copy all.
Action: hotkey(ctrl, shift, a)"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.HOTKEY
        assert action.keys == ["ctrl", "shift", "a"]

    def test_parse_empty_hotkey(self):
        """Test parsing hotkey with no keys."""
        raw_output = """Thought: Empty hotkey.
Action: hotkey()"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.HOTKEY
        assert action.keys == []

    def test_parse_wait_without_duration(self):
        """Test parsing wait without duration."""
        raw_output = """Thought: Wait.
Action: wait()"""

        thought, action = self.provider.parse_output(raw_output)

        assert action.action_type == UITARSActionType.WAIT
        # Duration should be None when no params provided

    def test_parse_extra_whitespace(self):
        """Test parsing with extra whitespace."""
        raw_output = """  Thought:   Lots of spaces
Action:   click(  100  ,  200  )  """

        thought, action = self.provider.parse_output(raw_output)

        assert "Lots of spaces" in thought.reasoning
        assert action.action_type == UITARSActionType.CLICK


# The grounding replies the llama-swap A/B recorded on 2026-12-15 for a 2560x1440 frame
# (benchmarks/screenshots/notepad_file_menu.png), and the pixel each must yield.
FRAME = (2560, 1440)
RECORDED_GROUNDING = [
    # UI-TARS-2B-SFT: a bare (x, y) on a 0-1000 grid.
    ("(674,684)", (1725, 984)),
    ("(810,936)", (2073, 1347)),
    ("(330,55)", (844, 79)),
    # UI-TARS-7B-SFT: the same form.
    ("(770,685)", (1971, 986)),
    ("(808,936)", (2068, 1347)),
    ("(331,56)", (847, 80)),
    # UI-TARS-1.5-7B under the SFT template: `Action: click` in pixels of the frame, and two
    # malformed replies.
    ("Action: click(840, 80)", (840, 80)),
    ("Action: click(x1, 976)", None),
    ("Action: click(x='2064,1337)", None),
    # A Thought whose prose opens a parenthesis after "action:" does not hide the real action.
    ("Thought: Transaction: approve(it)\nAction: click(500, 300)", (500, 300)),
    # An Action on the Thought's own line is not read: actions are line-anchored.
    ("Thought: x Action: click(1,2)", None),
]

# UI-TARS-1.5-7B under its own template (executor UITARS15_GROUNDING_TEMPLATE), recorded
# 2026-12-17 on 18a180dcf200: pixels of the 2548x1428 smart_resize'd frame, mapped back. Read
# only when the settings name a 1.5 model.
RECORDED_GROUNDING_UITARS15 = [
    ("Action: click(start_box='(1719,977)')", (1727, 985)),
    ("Action: click(start_box='(2063,1337)')", (2072, 1348)),
    ("Action: click(start_box='(840,80)')", (843, 80)),
    # The other two documented forms of the same click.
    ("Action: click(start_box='<|box_start|>(2063,1337)<|box_end|>')", (2072, 1348)),
    ("Action: click(point='<point>2063 1337</point>')", (2072, 1348)),
    # Mixed or undocumented forms are no coordinate.
    ("Action: click(point='(187,1105)')", None),
    ("Action: click(start_box='<point>1 2</point>')", None),
    ("Action: click(start_box='<|box_start|>(1,2)')", None),
    # Prose "action:" before the real action is skipped, with or without a parenthesis: only a
    # line that starts with `Action:` is an action.
    (
        "Thought: the next action: press OK.\nAction: click(start_box='(2063,1337)')",
        (2072, 1348),
    ),
    ("Thought: Transaction: approve it\nAction: click(start_box='(2063,1337)')", (2072, 1348)),
    ("Thought: Transaction: approve(it)\nAction: click(start_box='(2063,1337)')", (2072, 1348)),
    (
        "Thought: the next action: press(OK).\nAction: click(start_box='(2063,1337)')",
        (2072, 1348),
    ),
    # An indented Action line is still an action.
    ("Thought: x\n  Action: click(start_box='(2063,1337)')", (2072, 1348)),
    ("Thought: x\n\tAction: click(start_box='(2063,1337)')", (2072, 1348)),
    # The cost of line-anchoring: an Action on the Thought's own line is not read.
    ("Thought: x Action: click(1,2)", None),
    ("Thought: x Action: click(start_box='(2063,1337)')", None),
    # Only the first Action: is read.
    ("Action: type(content='x')\nAction: click(start_box='(500,500)')", None),
]
UITARS15 = UITARSSettings(model_size="1.5-7B", vllm_model_name=None)
SFT = UITARSSettings(model_size="2B", vllm_model_name=None)


class TestRecordedGroundingReplies:
    """parse_output on the grounding replies the deployed UI-TARS checkpoints actually give."""

    def setup_method(self):
        self.provider = LocalTransformersProvider(SFT)

    def test_each_recorded_reply_yields_its_pixel(self):
        for raw, expected in RECORDED_GROUNDING:
            _thought, action = self.provider.parse_output(raw, FRAME)
            got = None if action.x is None or action.y is None else (action.x, action.y)
            assert got == expected, raw

    def test_each_recorded_uitars15_reply_yields_its_pixel(self):
        provider = LocalTransformersProvider(UITARS15)
        for raw, expected in RECORDED_GROUNDING_UITARS15:
            _thought, action = provider.parse_output(raw, FRAME)
            got = None if action.x is None or action.y is None else (action.x, action.y)
            assert got == expected, raw

    def test_prose_action_in_the_thought_does_not_cut_the_reasoning_short(self):
        thought, action = self.provider.parse_output(
            "Thought: the next action: press OK.\nAction: click(500, 300)", FRAME
        )
        assert thought.reasoning == "the next action: press OK."
        assert (action.x, action.y) == (500, 300)

    def test_empty_thought_does_not_take_the_action_line_as_its_reasoning(self):
        thought, action = self.provider.parse_output("Thought:\nAction: click(5, 6)", FRAME)
        assert thought.reasoning == ""
        assert (action.x, action.y) == (5, 6)

    def test_sft_start_box_reply_is_not_read_as_smart_resize_pixels(self):
        _thought, action = self.provider.parse_output("Action: click(start_box='(500,500)')", FRAME)
        assert action.x is None and action.y is None

    def test_bare_just_once_reply_lands_in_the_just_once_button(self):
        _thought, action = self.provider.parse_output("(810,936)", FRAME)
        assert action.action_type == UITARSActionType.CLICK
        # The 'Just once' button of the frame, measured: x 1927-2221, y 1324-1372.
        assert 1927 <= action.x <= 2221 and 1324 <= action.y <= 1372

    def test_bare_reply_without_a_frame_size_yields_no_coordinate(self):
        _thought, action = self.provider.parse_output("(810,936)")
        assert action.action_type == UITARSActionType.CLICK
        assert action.x is None and action.y is None

    def test_bare_numbers_inside_prose_are_not_a_click(self):
        _thought, action = self.provider.parse_output("It is near (810,936).", FRAME)
        assert action.action_type == UITARSActionType.WAIT
        assert action.x is None

    def test_overflowing_coordinate_is_no_coordinate(self):
        _thought, action = self.provider.parse_output("Action: click(inf, 5)", FRAME)
        assert action.x is None

    def test_infer_passes_the_screenshot_size(self):
        provider = VLLMProvider(UITARSSettings())
        provider._initialized = True
        provider._client = MagicMock()
        response = MagicMock()
        response.json.return_value = {"choices": [{"message": {"content": "(810,936)"}}]}
        provider._client.post.return_value = response
        image = np.zeros((1440, 2560, 3), dtype=np.uint8)
        result = provider.infer(UITARSInferenceRequest(image=image, prompt="p"))
        assert (result.action.x, result.action.y) == (2073, 1347)


def _load_validate_entries():
    import importlib.util

    root = Path(__file__).resolve().parents[4]
    path = root / "docker" / "llama-swap" / "validation" / "validate_entries.py"
    spec = importlib.util.spec_from_file_location("validate_entries_for_parity", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, root


class TestValidateEntriesMirrorsParseOutput:
    """The llama-swap A/B judges UI-TARS replies exactly as this consumer reads them."""

    CORPUS = (
        [raw for raw, _ in RECORDED_GROUNDING]
        + [
            "Thought: the button.\nAction: click(500, 300)",
            "Action: double_click(250, 150)",
            "Action: type(10, 20, hello)",
            "Action: type(hello)",
            "Action: scroll(100, 200, down, 5)",
            "Action: scroll(down)",
            "Action: drag(1, 2, 3, 4)",
            "Action: drag(1, 2)",
            "Action: hotkey(ctrl, c)",
            "Action: wait(2)",
            "Action: done()",
            "Action: teleport(1, 2)",
            "Action: click(500)",
            "Action: click(-5, 7)",
            "Action: click('12', \"34\")",
            "Action: click(1.7, 2.2)",
            "action: CLICK(9, 9)",
            "Action: click(inf, 5)",
            "Action: click(nan, 5)",
            "(810, 936)",
            " (810,936) \n",
            "(810,936) (1,1)",
            "(-5,7)",
            "(1.5,2.5)",
            "(" + "9" * 400 + ",1)",
            "click at (810,936)",
            "no coordinate here",
            "",
            "Thought: the tab.\nAction: click(start_box='(840,80)')",
            "Action: click(start_box=' ( 840 , 80 ) ')",
            "Action: click(start_box='(840,80)",
            "Action: click(start_box='(840,80))",
            "Action: click(start_box='(x1,80)')",
            "Action: click(start_box=(840,80))",
            "Action: click(point='<point>840 80</point>'')",
            "Action: click(point='(187,1105)')",
            "Action: click(start_box='(" + "9" * 400 + ",1)')",
            "Action: click(start_box='<point>1 2</point>')",
            "Action: click(start_box='(1,2)<|box_end|>')",
            "Action: type(content='x')\nAction: click(start_box='(500,500)')",
        ]
        + [raw for raw, _ in RECORDED_GROUNDING_UITARS15]
    )

    def test_uitars15_kind_carries_the_executor_template_and_system(self):
        from qontinui.extraction.runtime.uitars.executor import (
            UITARS15_GROUNDING_SYSTEM,
            UITARS15_GROUNDING_TEMPLATE,
        )

        _validate, root = _load_validate_entries()
        probes = json.loads(
            (root / "docker" / "llama-swap" / "validation" / "probes.json").read_text(
                encoding="utf-8"
            )
        )
        kind = probes["kinds"]["ground_click_uitars15"]
        assert kind["template"] == UITARS15_GROUNDING_TEMPLATE
        assert kind["system"] == UITARS15_GROUNDING_SYSTEM
        assert probes["entries"]["ByteDance-Seed/UI-TARS-1.5-7B"] == ["ground_click_uitars15"]

    def test_sft_kind_carries_the_executor_template_and_system(self):
        from qontinui.extraction.runtime.uitars.executor import (
            SFT_GROUNDING_TEMPLATE,
            grounding_prompt,
        )
        from qontinui.extraction.runtime.uitars.provider import _system_prompt

        _validate, root = _load_validate_entries()
        probes = json.loads(
            (root / "docker" / "llama-swap" / "validation" / "probes.json").read_text(
                encoding="utf-8"
            )
        )
        kind = probes["kinds"]["ground_click_uitars"]
        assert kind["template"] == SFT_GROUNDING_TEMPLATE
        # The system prompt the product's SFT grounding request resolves to, with every setting
        # explicit so no QONTINUI_UITARS_* variable leaks in.
        sft = UITARSSettings(
            model_size="2B",
            vllm_model_name=None,
            system_prompt="the settings' own system prompt",
        )
        request = UITARSInferenceRequest(
            image=np.zeros((4, 4, 3), dtype=np.uint8),
            prompt="p",
            system_prompt=grounding_prompt(sft, "x")[0],
        )
        assert kind["system"] == _system_prompt(request, sft)
        assert probes["entries"]["ByteDance-Seed/UI-TARS-2B-SFT"] == ["ground_click_uitars"]
        assert probes["entries"]["ByteDance-Seed/UI-TARS-7B-SFT"] == ["ground_click_uitars"]

    def test_click_xy_equals_parse_output_on_the_uitars15_kind(self):
        validate, root = _load_validate_entries()
        probes = json.loads(
            (root / "docker" / "llama-swap" / "validation" / "probes.json").read_text(
                encoding="utf-8"
            )
        )
        kind = probes["kinds"]["ground_click_uitars15"]
        provider = LocalTransformersProvider(UITARS15)
        for size in (tuple(kind["image_size"]), (7680, 4320), (200, 100), (1920, 1080)):
            kind = dict(kind, image_size=list(size))
            for raw in self.CORPUS:
                _thought, action = provider.parse_output(raw, size)
                consumer = None if action.x is None or action.y is None else (action.x, action.y)
                assert validate._click_xy(raw, kind) == consumer, (raw, size)

    def test_click_xy_equals_parse_output_on_the_corpus(self):
        validate, root = _load_validate_entries()
        probes = json.loads(
            (root / "docker" / "llama-swap" / "validation" / "probes.json").read_text(
                encoding="utf-8"
            )
        )
        kind = probes["kinds"]["ground_click_uitars"]
        frame = tuple(kind["image_size"])
        provider = LocalTransformersProvider(SFT)
        for raw in self.CORPUS:
            _thought, action = provider.parse_output(raw, frame)
            consumer = None if action.x is None or action.y is None else (action.x, action.y)
            mirror = validate._click_xy(raw, kind)
            assert mirror == consumer, raw


class TestUITARS15Grounding:
    """UI-TARS-1.5-7B gets its own grounding template and no system message."""

    def test_resolved_model_id_prefers_the_vllm_name(self):
        assert UITARSSettings(model_size="1.5-7B").resolved_model_id() == (
            "ByteDance-Seed/UI-TARS-1.5-7B"
        )
        settings = UITARSSettings(vllm_model_name="ByteDance-Seed/UI-TARS-1.5-7B")
        assert settings.resolved_model_id() == "ByteDance-Seed/UI-TARS-1.5-7B"
        assert UITARSSettings(model_size="7B").resolved_model_id() == (
            "ByteDance-Seed/UI-TARS-7B-SFT"
        )

    def test_is_uitars15_follows_the_served_name(self):
        assert UITARSSettings(model_size="7B", vllm_model_name="ui-tars-1.5-7b").is_uitars15()
        assert not UITARSSettings(
            model_size="1.5-7B", vllm_model_name="ByteDance-Seed/UI-TARS-7B-SFT"
        ).is_uitars15()

    def test_unknown_reply_form_is_refused_at_load(self, tmp_path):
        validate, root = _load_validate_entries()
        src = root / "docker" / "llama-swap" / "validation" / "probes.json"
        doc = json.loads(src.read_text(encoding="utf-8"))
        doc["kinds"]["ground_click_uitars15"]["reply_form"] = "uitars1.5"
        doc["images_dir"] = str((src.parent / doc["images_dir"]).resolve())
        bad = tmp_path / "probes.json"
        bad.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(validate.Refusal, match="reply_form"):
            validate._load_probes(bad)

    def test_grounding_prompt_selects_by_model(self):
        from qontinui.extraction.runtime.uitars.executor import (
            SFT_GROUNDING_TEMPLATE,
            UITARS15_GROUNDING_TEMPLATE,
            grounding_prompt,
        )

        system, prompt = grounding_prompt(UITARS15, "the OK button")
        assert system == ""
        assert prompt == UITARS15_GROUNDING_TEMPLATE.format(target="the OK button")
        assert "start_box" in prompt and prompt.endswith("the OK button")
        system, prompt = grounding_prompt(UITARSSettings(model_size="7B"), "the OK button")
        assert system == ""
        assert prompt == SFT_GROUNDING_TEMPLATE.format(target="the OK button")

    def _vllm_messages(self, system_prompt):
        provider = VLLMProvider(UITARS15)
        provider._initialized = True
        provider._client = MagicMock()
        response = MagicMock()
        response.json.return_value = {
            "choices": [{"message": {"content": "Action: click(start_box='(840,80)')"}}]
        }
        provider._client.post.return_value = response
        image = np.zeros((1440, 2560, 3), dtype=np.uint8)
        result = provider.infer(
            UITARSInferenceRequest(image=image, prompt="p", system_prompt=system_prompt)
        )
        payload = provider._client.post.call_args.kwargs["json"]
        return payload["messages"], result

    def test_empty_system_prompt_sends_no_system_message(self):
        messages, result = self._vllm_messages("")
        assert [m["role"] for m in messages] == ["user"]
        assert (result.action.x, result.action.y) == (843, 80)

    def test_unset_system_prompt_sends_the_default(self):
        messages, _result = self._vllm_messages(None)
        assert messages[0] == {"role": "system", "content": UITARSSettings().system_prompt}

    def test_smart_resize_of_a_full_hd_and_a_qhd_frame(self):
        from qontinui.extraction.runtime.uitars.provider import smart_resize

        assert smart_resize(2560, 1440) == (2548, 1428)
        assert smart_resize(1920, 1080) == (1932, 1092)
        # The max_pixels and min_pixels branches.
        assert smart_resize(7680, 4320) == (4760, 2688)
        assert smart_resize(200, 100) == (420, 224)

    def test_uitars15_click_without_a_frame_size_yields_no_coordinate(self):
        provider = LocalTransformersProvider(UITARS15)
        _thought, action = provider.parse_output("Action: click(start_box='(840,80)')")
        assert action.action_type == UITARSActionType.CLICK
        assert action.x is None and action.y is None
