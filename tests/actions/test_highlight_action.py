"""Unit tests for HIGHLIGHT action executor."""

import os
import subprocess
import sys
from pathlib import Path
from queue import SimpleQueue
from threading import Timer
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from qontinui.action_executors.mouse import MouseActionExecutor as LiveMouseActionExecutor
from qontinui.coordinates import CoordinateService, VirtualDesktopInfo
from qontinui.find.match import Match
from qontinui.mock import MockModeManager
from qontinui.model.element import Location
from qontinui.model.match import Match as ModelMatch
from src.qontinui.action_executors.base import ExecutionContext
from src.qontinui.action_executors.mouse import MouseActionExecutor
from src.qontinui.config.schema import Action, Coordinates, CoordinatesTarget, HighlightActionConfig
from src.qontinui.exceptions import ActionExecutionError

# The display of the test run itself: a shared fixture replaces both variables per test
DISPLAY = os.environ.get("DISPLAY", "")
AUTHORITY = os.environ.get("XAUTHORITY") or str(Path.home() / ".Xauthority")


@pytest.fixture
def mock_context():
    """Create a mock execution context for testing."""
    context = Mock(spec=ExecutionContext)
    context.mouse = Mock()
    context.keyboard = Mock()
    context.screen = Mock()
    context.time = Mock()
    context.config = Mock()
    context.defaults = Mock()
    context.last_action_result = None
    context.variable_context = Mock()
    context.state_executor = None
    context.data_operations_executor = Mock()
    context.workflow_executor = None
    context.emit_event = Mock()
    context.emit_action_event = Mock()
    context.emit_image_recognition_event = Mock()

    # Mock config.image_map
    context.config.image_map = {}

    return context


@pytest.fixture
def mouse_executor(mock_context):
    """Create a MouseActionExecutor with mocked context."""
    return MouseActionExecutor(mock_context)


class TestHighlightAction:
    """Test suite for HIGHLIGHT action."""

    def test_highlight_action_registered(self, mouse_executor):
        """Test that HIGHLIGHT action is in supported action types."""
        supported = mouse_executor.get_supported_action_types()
        assert "HIGHLIGHT" in supported

    @pytest.mark.asyncio
    async def test_highlight_with_coordinates(self, mouse_executor):
        """Test HIGHLIGHT action with coordinate target."""
        # Arrange
        action = Action(
            id="test-highlight-1",
            type="HIGHLIGHT",
            config={},
        )

        config = HighlightActionConfig(
            target=CoordinatesTarget(
                type="coordinates",
                coordinates=Coordinates(x=500, y=300),
            ),
            duration=2000,
            color="#FF0000",
            thickness=5,
            style="box",
        )

        # Mock the overlay
        with patch(
            "src.qontinui.action_executors.highlight_overlay.HighlightOverlay"
        ) as mock_overlay_class:
            mock_overlay = MagicMock()
            mock_overlay_class.return_value = mock_overlay

            # Act
            result = await mouse_executor.execute(action, config)

            # Assert
            assert result is True
            mock_overlay_class.assert_called_once_with(
                x=500,
                y=300,
                duration_ms=2000,
                color="#FF0000",
                thickness=5,
                style="box",
            )
            mock_overlay.show.assert_called_once()

    @pytest.mark.asyncio
    async def test_highlight_with_default_values(self, mouse_executor):
        """Test HIGHLIGHT action uses default values when not specified."""
        # Arrange
        action = Action(
            id="test-highlight-2",
            type="HIGHLIGHT",
            config={},
        )

        config = HighlightActionConfig(
            target=CoordinatesTarget(
                type="coordinates",
                coordinates=Coordinates(x=100, y=200),
            ),
            # No duration, color, thickness, or style specified
        )

        # Mock the overlay
        with patch(
            "src.qontinui.action_executors.highlight_overlay.HighlightOverlay"
        ) as mock_overlay_class:
            mock_overlay = MagicMock()
            mock_overlay_class.return_value = mock_overlay

            # Act
            result = await mouse_executor.execute(action, config)

            # Assert
            assert result is True
            # Check default values are used
            call_args = mock_overlay_class.call_args
            assert call_args.kwargs["duration_ms"] == 2000  # Default
            assert call_args.kwargs["color"] == "#FF0000"  # Default red
            assert call_args.kwargs["thickness"] == 3  # Default
            assert call_args.kwargs["style"] == "box"  # Default

    @pytest.mark.asyncio
    async def test_highlight_with_circle_style(self, mouse_executor):
        """Test HIGHLIGHT action with circle style."""
        # Arrange
        action = Action(
            id="test-highlight-3",
            type="HIGHLIGHT",
            config={},
        )

        config = HighlightActionConfig(
            target=CoordinatesTarget(
                type="coordinates",
                coordinates=Coordinates(x=700, y=400),
            ),
            duration=3000,
            color="#00FF00",
            thickness=4,
            style="circle",
        )

        # Mock the overlay
        with patch(
            "src.qontinui.action_executors.highlight_overlay.HighlightOverlay"
        ) as mock_overlay_class:
            mock_overlay = MagicMock()
            mock_overlay_class.return_value = mock_overlay

            # Act
            result = await mouse_executor.execute(action, config)

            # Assert
            assert result is True
            call_args = mock_overlay_class.call_args
            assert call_args.kwargs["style"] == "circle"
            assert call_args.kwargs["color"] == "#00FF00"

    @pytest.mark.asyncio
    async def test_highlight_with_arrow_style(self, mouse_executor):
        """Test HIGHLIGHT action with arrow style."""
        # Arrange
        action = Action(
            id="test-highlight-4",
            type="HIGHLIGHT",
            config={},
        )

        config = HighlightActionConfig(
            target=CoordinatesTarget(
                type="coordinates",
                coordinates=Coordinates(x=900, y=600),
            ),
            duration=1500,
            color="#0000FF",
            thickness=6,
            style="arrow",
        )

        # Mock the overlay
        with patch(
            "src.qontinui.action_executors.highlight_overlay.HighlightOverlay"
        ) as mock_overlay_class:
            mock_overlay = MagicMock()
            mock_overlay_class.return_value = mock_overlay

            # Act
            result = await mouse_executor.execute(action, config)

            # Assert
            assert result is True
            call_args = mock_overlay_class.call_args
            assert call_args.kwargs["style"] == "arrow"
            assert call_args.kwargs["color"] == "#0000FF"

    @pytest.mark.asyncio
    async def test_highlight_without_target_location(self, mouse_executor):
        """Test HIGHLIGHT action fails gracefully when target not found."""
        # Arrange
        action = Action(
            id="test-highlight-5",
            type="HIGHLIGHT",
            config={},
        )

        # Create a config with no valid target (will return None from _get_target_location)
        config = HighlightActionConfig(
            target=CoordinatesTarget(
                type="coordinates",
                coordinates=Coordinates(x=0, y=0),
            ),
        )

        # Mock _get_target_location to return None (async method, use AsyncMock)
        with patch.object(
            mouse_executor, "_get_target_location", new=AsyncMock(return_value=None)
        ):
            # Act
            result = await mouse_executor.execute(action, config)

            # Assert
            assert not result

    @pytest.mark.asyncio
    async def test_highlight_overlay_exception_handling(self, mouse_executor):
        """An overlay that cannot be created fails the action with its reason."""
        # Arrange
        action = Action(
            id="test-highlight-6",
            type="HIGHLIGHT",
            config={},
        )

        config = HighlightActionConfig(
            target=CoordinatesTarget(
                type="coordinates",
                coordinates=Coordinates(x=500, y=300),
            ),
        )

        # Mock the overlay to raise an exception
        with patch(
            "src.qontinui.action_executors.highlight_overlay.HighlightOverlay"
        ) as mock_overlay_class:
            mock_overlay_class.side_effect = RuntimeError("Overlay creation failed")

            # Act and assert
            with pytest.raises(ActionExecutionError, match="Overlay creation failed"):
                await mouse_executor.execute(action, config)


class TestHighlightOverlay:
    """Test suite for HighlightOverlay class."""

    def test_overlay_initialization(self):
        """Test that HighlightOverlay initializes correctly."""
        from src.qontinui.action_executors.highlight_overlay import HighlightOverlay

        overlay = HighlightOverlay(
            x=500,
            y=300,
            duration_ms=2000,
            color="#FF0000",
            thickness=5,
            style="box",
            size=100,
        )

        assert overlay.x == 500
        assert overlay.y == 300
        assert overlay.duration_ms == 2000
        assert overlay.color == "#FF0000"
        assert overlay.thickness == 5
        assert overlay.style == "box"
        assert overlay.size == 100

    def test_overlay_default_values(self):
        """Test that HighlightOverlay uses default values correctly."""
        from src.qontinui.action_executors.highlight_overlay import HighlightOverlay

        overlay = HighlightOverlay(x=100, y=200)

        assert overlay.x == 100
        assert overlay.y == 200
        assert overlay.duration_ms == 2000
        assert overlay.color == "#FF0000"
        assert overlay.thickness == 3
        assert overlay.style == "box"
        assert overlay.size == 100


class TestShowingTheOverlay:
    """A highlight that was not drawn is no success."""

    @pytest.fixture
    def drawn(self, monkeypatch):
        """Live mode with a display; the window is a stand-in, or raises `error`."""
        from qontinui.action_executors import highlight_overlay

        self.windows = []
        self.settings = SimpleNamespace(core=SimpleNamespace(headless=False))
        self.error = None

        def window(_root):
            if self.error:
                raise self.error
            self.windows.append(MagicMock())
            return self.windows[-1]

        root = MagicMock()
        root.winfo_children.return_value = []
        monkeypatch.setattr(highlight_overlay.tk, "Tk", lambda: root)
        monkeypatch.setattr(highlight_overlay.tk, "Toplevel", window)
        monkeypatch.setattr(highlight_overlay.tk, "Canvas", MagicMock())
        # A drawing thread of its own, which starts with the stand-ins
        monkeypatch.setattr(highlight_overlay, "_requests", SimpleQueue())
        monkeypatch.setattr(highlight_overlay, "_drawer", None)
        monkeypatch.setattr(highlight_overlay, "get_settings", lambda: self.settings)
        monkeypatch.setattr(MockModeManager, "is_mock_mode", lambda: False)
        screen = {"left": 0, "top": 0, "width": 1920, "height": 1080}
        service = CoordinateService.__new__(CoordinateService)
        service._virtual_desktop = VirtualDesktopInfo.from_mss_monitors([screen, screen])
        monkeypatch.setattr(CoordinateService, "_instance", service)
        return self.windows

    @staticmethod
    def _by_match():
        return Match(ModelMatch(target=Location(50, 60), score=0.9)).highlight()

    @staticmethod
    async def _by_executor():
        context = SimpleNamespace(config=None, defaults=None)
        executor = LiveMouseActionExecutor(context)
        executor._get_target_location = AsyncMock(return_value=(50, 60))
        config = HighlightActionConfig(
            target=CoordinatesTarget(
                type="coordinates", coordinates=Coordinates(x=50, y=60)
            )
        )
        action = Action(id="h", type="HIGHLIGHT", config={})
        return await executor._execute_highlight(action, config)

    async def test_the_window_is_drawn(self, drawn):
        assert self._by_match().success
        assert await self._by_executor()
        assert len(drawn) == 2
        assert all(window.update.called for window in drawn)

    async def test_a_window_that_cannot_be_drawn_fails(self, drawn):
        self.error = RuntimeError("no display name")

        result = self._by_match()

        assert not result.success
        assert "no display name" in result.output_text
        with pytest.raises(RuntimeError, match="no display name"):
            await self._by_executor()

    async def test_headless_mode_fails(self, drawn):
        self.settings.core.headless = True

        result = self._by_match()

        assert not result.success
        assert "headless" in result.output_text
        with pytest.raises(RuntimeError, match="headless"):
            await self._by_executor()
        assert drawn == []

    def test_a_drawing_that_takes_too_long_fails(self, drawn, monkeypatch):
        from qontinui.action_executors import highlight_overlay

        def draw_late(overlay):
            Timer(1.0, overlay._settled.set).start()

        monkeypatch.setattr(highlight_overlay, "DRAW_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(highlight_overlay, "_request", draw_late)

        result = self._by_match()

        assert not result.success
        assert "not drawn within 0.05 seconds" in result.output_text

    async def test_mock_mode_opens_no_window(self, drawn, monkeypatch):
        monkeypatch.setattr(MockModeManager, "is_mock_mode", lambda: True)

        assert self._by_match().success
        assert await self._by_executor()
        assert drawn == []


@pytest.mark.skipif(
    sys.platform == "linux" and not os.environ.get("DISPLAY"), reason="needs a display"
)
def test_a_process_can_highlight_often_and_closes_each_window_in_time():
    # A process of its own, as Tk crashes the one that misuses it
    code = """
import time
from qontinui.action_executors import highlight_overlay
from qontinui.action_executors.highlight_overlay import HighlightOverlay
from qontinui.mock import MockModeManager
MockModeManager.set_mock_mode(False)

closed = []
class Window(highlight_overlay.tk.Toplevel):
    def destroy(self):
        closed.append(time.monotonic())
        super().destroy()
highlight_overlay.tk.Toplevel = Window

for number, style in enumerate(("box", "circle", "arrow")):
    HighlightOverlay(50, 50, duration_ms=300, style=style).show()
    drawn = time.monotonic()
    while len(closed) == number and time.monotonic() < drawn + 10:
        time.sleep(0.01)
    assert len(closed) == number + 1, "the window is still open"
    assert closed[-1] - drawn > 0.2, "the window was closed early"
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "DISPLAY": DISPLAY, "XAUTHORITY": AUTHORITY},
    )
    assert result.returncode == 0, result.stderr
