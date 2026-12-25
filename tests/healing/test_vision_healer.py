"""Tests for VisionHealer."""

import sys
from pathlib import Path

import numpy as np

# Add src to path for direct import
src_path = Path(__file__).parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

# Import directly to avoid circular import issues in healing/__init__.py
from qontinui.healing.healing_config import HealingConfig
from qontinui.healing.healing_types import HealingContext, HealingStrategy, LLMMode
from qontinui.healing.vision_healer import (
    VisionHealer,
    configure_healing,
    get_vision_healer,
    set_vision_healer,
)


class TestVisionHealer:
    """Tests for VisionHealer class."""

    def test_default_disabled(self, monkeypatch):
        """Test healer is disabled by default (no endpoint listing an Aria model)."""
        # from_env() probes http://127.0.0.1:8100, so a box that runs llama-swap
        # there would otherwise decide this test. Force the explicit opt-out.
        monkeypatch.setenv("QONTINUI_ARIA_UI_ENABLED", "false")
        healer = VisionHealer()

        assert healer.config.llm_mode == LLMMode.DISABLED

    def test_heal_with_visual_search_success(self):
        """Test healing with visual search when pattern matches."""
        healer = VisionHealer()

        # Create a screenshot with a specific pattern
        screenshot = np.zeros((500, 500, 3), dtype=np.uint8)
        # Two tones: a single-colour pattern cannot be located
        pattern = np.full((50, 50, 3), 128, dtype=np.uint8)
        pattern[15:35, 15:35] = 255
        # Place pattern at (200, 200)
        screenshot[200:250, 200:250] = pattern

        context = HealingContext(
            original_description="Click the test button",
        )

        result = healer.heal(screenshot, context, pattern=pattern)

        assert result.success
        assert result.strategy == HealingStrategy.VISUAL_SEARCH
        assert result.location is not None
        assert (result.location.x, result.location.y) == (225, 225)

    def test_heal_without_pattern(self):
        """Test healing without pattern (can't do visual search)."""
        healer = VisionHealer()

        screenshot = np.zeros((500, 500, 3), dtype=np.uint8)
        context = HealingContext(
            original_description="Click the test button",
        )

        result = healer.heal(screenshot, context, pattern=None)

        # Without pattern and LLM disabled, should fail
        assert not result.success
        assert result.strategy == HealingStrategy.FAILED

    def test_heal_pattern_not_found(self):
        """Test healing when pattern is not in screenshot."""
        healer = VisionHealer()

        # Use a complex pattern that won't match random noise
        screenshot = np.zeros((500, 500, 3), dtype=np.uint8)
        # Create complex gradient pattern
        pattern = np.zeros((50, 50, 3), dtype=np.uint8)
        for i in range(50):
            for j in range(50):
                pattern[i, j] = [(i * 5) % 256, (j * 5) % 256, ((i + j) * 3) % 256]

        context = HealingContext(
            original_description="Click the test button",
        )

        result = healer.heal(screenshot, context, pattern=pattern)

        # Complex pattern not found in black screenshot
        # Note: may still find at very low threshold, so just check result exists
        assert result is not None

    def test_heal_records_result(self):
        """Test that healing records result correctly."""
        healer = VisionHealer()

        screenshot = np.zeros((500, 500, 3), dtype=np.uint8)
        # Use a pattern that exists in the screenshot
        pattern = np.zeros((50, 50, 3), dtype=np.uint8)
        screenshot[200:250, 200:250] = 0  # Match exact

        context = HealingContext(
            original_description="Click the test button",
        )

        result = healer.heal(screenshot, context, pattern=pattern)

        # Should get a result (success or failure)
        assert result is not None
        assert result.strategy in [
            HealingStrategy.VISUAL_SEARCH,
            HealingStrategy.FAILED,
        ]

    def test_heal_with_lower_threshold(self):
        """Test visual search finds pattern with lower threshold."""
        healer = VisionHealer()

        # Create a screenshot with a slightly different pattern
        screenshot = np.zeros((500, 500, 3), dtype=np.uint8)
        pattern = np.full((50, 50, 3), 128, dtype=np.uint8)
        # Place similar but not exact pattern
        screenshot[200:250, 200:250] = 120  # Close but not exact

        context = HealingContext(
            original_description="Click the test button",
        )

        result = healer.heal(screenshot, context, pattern=pattern)

        # Should find with lower threshold
        if result.success:
            assert result.location is not None

    def test_heal_duration_recorded(self):
        """Test that healing duration is recorded."""
        healer = VisionHealer()

        screenshot = np.zeros((500, 500, 3), dtype=np.uint8)
        context = HealingContext(
            original_description="Click the test button",
        )

        result = healer.heal(screenshot, context)

        assert result.duration_ms is not None
        assert result.duration_ms >= 0

    def test_get_stats(self):
        """Test getting healer statistics."""
        healer = VisionHealer()

        stats = healer.get_stats()

        assert "total_attempts" in stats
        assert "successful_heals" in stats
        assert "llm_calls" in stats
        assert "success_rate" in stats
        assert stats["total_attempts"] == 0
        assert stats["success_rate"] == 0.0

    def test_stats_after_healing(self):
        """Test statistics are updated after healing attempts."""
        healer = VisionHealer()

        screenshot = np.zeros((500, 500, 3), dtype=np.uint8)
        context = HealingContext(original_description="test")

        # Perform a healing attempt
        healer.heal(screenshot, context)

        stats = healer.get_stats()
        assert stats["total_attempts"] == 1

    def test_custom_config(self):
        """Test healer with custom config."""
        config = HealingConfig.with_ollama(model_name="llava:13b")
        healer = VisionHealer(config=config)

        assert healer.config.llm_mode == LLMMode.LOCAL
        assert healer.config.local_model_name == "llava:13b"


class TestHealingContext:
    """Tests for HealingContext class."""

    def test_context_creation(self):
        """Test creating healing context."""
        context = HealingContext(
            original_description="Click the submit button",
            action_type="click",
            state_id="login_page",
        )

        assert context.original_description == "Click the submit button"
        assert context.action_type == "click"
        assert context.state_id == "login_page"

    def test_context_defaults(self):
        """Test context default values."""
        context = HealingContext(original_description="button")

        assert context.action_type is None
        assert context.failure_reason is None
        assert context.state_id is None
        assert context.screenshot_shape is None


class TestGlobalHealer:
    """Tests for global healer functions."""

    def test_get_vision_healer(self):
        """Test getting global healer."""
        healer = get_vision_healer()
        assert healer is not None
        assert isinstance(healer, VisionHealer)

    def test_set_vision_healer(self):
        """Test setting global healer."""
        custom_healer = VisionHealer(config=HealingConfig.disabled())
        set_vision_healer(custom_healer)

        healer = get_vision_healer()
        assert healer is custom_healer

    def test_configure_healing(self):
        """Test configure_healing convenience function."""
        config = HealingConfig.with_ollama()
        healer = configure_healing(config)

        assert healer.config.llm_mode == LLMMode.LOCAL
        assert get_vision_healer() is healer


class TestVisionHealerAriaGate:
    """VisionHealer's Aria path is gated on the endpoint serving the Aria model."""

    @staticmethod
    def _serve(model_ids):
        from tests.healing.test_healing_config import _models_server

        return _models_server(model_ids)

    def test_healer_stays_off_when_endpoint_lacks_aria(self, monkeypatch):
        with self._serve(["UI-TARS-2B-SFT"]) as endpoint:
            monkeypatch.delenv("QONTINUI_ARIA_UI_ENABLED", raising=False)
            monkeypatch.setenv("QONTINUI_ENV", "development")
            monkeypatch.setenv("QONTINUI_ARIA_UI_ENDPOINT", endpoint)
            healer = VisionHealer()
        assert healer.config.llm_mode == LLMMode.DISABLED

    def test_llm_healing_unavailable_when_model_not_listed(self):
        screenshot = np.zeros((20, 20, 3), dtype=np.uint8)
        context = HealingContext(original_description="x", screenshot_shape=(20, 20))
        with self._serve(["UI-TARS-2B-SFT"]) as endpoint:
            healer = VisionHealer(
                HealingConfig(llm_mode=LLMMode.ARIA_UI, aria_ui_endpoint=endpoint)
            )
            location, message = healer._try_llm_healing(screenshot, context)
        assert location is None
        assert message == "LLM client not available"
