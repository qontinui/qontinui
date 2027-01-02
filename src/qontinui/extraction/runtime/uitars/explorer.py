"""UI-TARS Explorer for autonomous GUI state discovery.

This module implements RuntimeExtractor using UI-TARS for exploration.
The explorer uses the Thought-Action loop to autonomously navigate and
discover states in a GUI application.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ....primary_monitor import marked_primary
from ...models.base import (
    BoundingBox,
    InferredTransition,
    RuntimeExtractionResult,
    Screenshot,
    Viewport,
)
from ...web.models import BoundingBox as WebBoundingBox
from ...web.models import ExtractedElement, ExtractedState, StateType
from ..base import DetectedRegion, InteractionAction, RuntimeExtractor, StateChange
from ..types import ExtractionTarget, RuntimeStateCapture, RuntimeType
from .config import UITARSSettings
from .hal_dispatch import execute_hal_action
from .models import ExplorationTrajectory, UITARSActionType, UITARSInferenceRequest, UITARSStep
from .provider import UITARSProviderBase, create_provider

if TYPE_CHECKING:
    from qontinui.hal.interfaces.keyboard_controller import IKeyboardController
    from qontinui.hal.interfaces.mouse_controller import IMouseController

logger = logging.getLogger(__name__)


@dataclass
class UITARSExplorationConfig:
    """Configuration for a UI-TARS exploration session."""

    goal: str  # The exploration goal/task
    max_steps: int | None = None  # Override settings max_steps
    timeout_seconds: int | None = None  # Override settings timeout
    output_dir: Path | None = None  # Directory to save screenshots
    save_screenshots: bool = True
    detect_loops: bool = True  # Detect and break out of loops
    loop_threshold: int = 3  # Number of similar states to consider a loop


def _split_hotkey(hotkey: str) -> list[str]:
    """The keys of "ctrl+s"; a trailing "++" names the plus key itself."""
    if hotkey == "+" or hotkey.endswith("++"):
        return [*hotkey[:-2].split("+"), "+"] if len(hotkey) > 1 else ["+"]
    return hotkey.split("+")


class UITARSExplorer(RuntimeExtractor):
    """RuntimeExtractor implementation using UI-TARS.

    Uses UI-TARS Thought-Action loop to autonomously explore GUI applications
    and discover states, elements, and transitions.

    Example:
        settings = UITARSSettings(
            provider="local_transformers",
            model_size="2B",
            quantization="int4"
        )
        explorer = UITARSExplorer(settings)
        await explorer.connect(target)
        trajectory = await explorer.explore(
            goal="Explore the settings menu"
        )
    """

    def __init__(
        self,
        settings: UITARSSettings | None = None,
        provider: UITARSProviderBase | None = None,
        hal_mouse: IMouseController | None = None,
        hal_keyboard: IKeyboardController | None = None,
    ) -> None:
        """Initialize UI-TARS explorer.

        Args:
            settings: UI-TARS configuration settings
            provider: Pre-initialized provider (optional, created from settings if not provided)
            hal_mouse: Mouse controller for actions (defaults to the HAL
                factory's controller, resolved at first use)
            hal_keyboard: Keyboard controller for actions (defaults to the
                HAL factory's controller, resolved at first use)
        """
        self.settings = settings or UITARSSettings()
        self._provider = provider
        self._hal_mouse = hal_mouse
        self._hal_keyboard = hal_keyboard
        self._connected = False
        self._target: ExtractionTarget | None = None
        self._screen_capture: Any = None
        self._current_screenshot: np.ndarray[Any, Any] | None = None
        # Where the last capture of a whole monitor is on the screen
        self._captured_origin = (0, 0)

    @property
    def provider(self) -> UITARSProviderBase:
        """Get or create the inference provider."""
        if self._provider is None:
            self._provider = create_provider(self.settings)
        return self._provider

    async def extract(
        self, target: ExtractionTarget, config: Any = None
    ) -> RuntimeExtractionResult:
        """Explore the target and return the states and transitions it showed.

        This moves the mouse and types on the keyboard of this machine, for as
        many steps and as long as the UI-TARS settings allow.

        A state is a screen that an action was taken on, so the screen after the
        last action is not one of them.

        The ``x`` and ``y`` of a transition are in its screenshot, not absolute
        screen coordinates as `simulate_interaction` takes them.

        Args:
            target: The application to explore
            config: Not used: the limits come from the UI-TARS settings

        Returns:
            States, transitions and screenshots of the exploration, with the
            errors of the steps that failed
        """
        from .trajectory_converter import TrajectoryConverter

        extraction_id = str(uuid.uuid4())
        # Readers find a screenshot at <extraction>/screenshots/<screenshot_id>.png
        output_dir = (
            Path.home() / ".qontinui" / "extraction" / extraction_id / "screenshots"
        )

        try:
            await self.connect(target)
            trajectory = await self.explore(
                config=UITARSExplorationConfig(
                    goal="Explore this application and discover all available features",
                    output_dir=output_dir,
                )
            )
        finally:
            await self.disconnect()

        # A step that failed before it saw the screen shows no state
        seen = [
            step
            for step in trajectory.steps
            if step.screenshot_before_path or step.screenshot_before is not None
        ]
        converted = TrajectoryConverter().convert(replace(trajectory, steps=seen))

        # Without the step that was dropped, a transition over it would name the
        # wrong action and lose a screen
        seen_indices = {step.step_index for step in seen}
        transitions = [
            transition
            for transition in converted.transitions
            if transition.metadata["step_index"] + 1 in seen_indices
        ]

        errors = [
            f"Step {step.step_index}: {step.error or 'the action failed'}"
            for step in trajectory.steps
            if not step.success
        ]
        if not converted.states:
            errors.append(
                f"Exploration saw no state (ended with: {trajectory.final_status})"
            )

        return RuntimeExtractionResult(
            states=[
                ExtractedState(
                    id=state.id,
                    name=state.name,
                    bbox=self._screen_box(state.screenshot_path),
                    state_type=StateType.PAGE,
                    element_ids=[],
                    screenshot_id=(
                        state.screenshot_path.stem if state.screenshot_path else None
                    ),
                    detection_method="uitars_exploration",
                    confidence=state.confidence,
                    metadata={
                        **state.metadata,
                        "screenshot_path": (
                            str(state.screenshot_path)
                            if state.screenshot_path
                            else None
                        ),
                    },
                )
                for state in converted.states
            ],
            transitions=[
                InferredTransition(
                    id=transition.id,
                    from_state_id=transition.from_state_id,
                    to_state_id=transition.to_state_id,
                    trigger_type=transition.action_type,
                    confidence=transition.confidence,
                    metadata={
                        "x": transition.target_x,
                        "y": transition.target_y,
                        "value": transition.action_value,
                        "thought": transition.thought,
                        **transition.metadata,
                    },
                )
                for transition in transitions
            ],
            screenshots=[
                str(step.screenshot_before_path)
                for step in seen
                if step.screenshot_before_path
            ],
            extraction_id=extraction_id,
            errors=errors,
        )

    @staticmethod
    def _screen_box(screenshot_path: Path | None) -> WebBoundingBox:
        """The box of the whole screen, of size zero if no screenshot was saved."""
        if screenshot_path is None:
            return WebBoundingBox(x=0, y=0, width=0, height=0)

        from PIL import Image

        with Image.open(screenshot_path) as image:
            width, height = image.size
        return WebBoundingBox(x=0, y=0, width=width, height=height)

    async def connect(self, target: ExtractionTarget) -> None:
        """Connect to the target application.

        For UI-TARS, this initializes screen capture for the target.
        """
        self._target = target
        logger.info(
            f"Connecting to target: {getattr(target, 'runtime_type', None)}"
        )

        # Initialize screen capture
        try:
            import mss

            self._screen_capture = mss.mss()
        except ImportError:
            logger.error("mss not installed. Run: pip install mss")
            raise

        # Initialize provider
        if not self.provider.is_available():
            self.provider.initialize()

        self._connected = True
        logger.info("UI-TARS explorer connected")

    async def extract_current_state(self) -> RuntimeStateCapture:
        """Extract the current visible UI state.

        Captures a screenshot and uses UI-TARS to identify visible elements.
        """
        if not self._connected:
            raise RuntimeError("Explorer not connected. Call connect() first.")

        # Capture screenshot
        screenshot = await self._capture_screenshot_array()
        self._current_screenshot = screenshot

        # Create capture record
        capture = RuntimeStateCapture(
            capture_id=str(uuid.uuid4()),
            url=self._target.url if self._target else None,
        )

        return capture

    async def extract_elements(self) -> list[ExtractedElement]:
        """Extract all interactive elements from the current UI.

        UI-TARS doesn't explicitly enumerate elements, so this returns
        elements discovered during exploration.
        """
        # UI-TARS works differently - it finds elements on-demand
        # Return empty list; elements are discovered during exploration
        return []

    async def detect_regions(self) -> list[DetectedRegion]:
        """Detect UI regions.

        UI-TARS doesn't explicitly detect regions like traditional extractors.
        """
        return []

    async def capture_screenshot(self, region: BoundingBox | None = None) -> Screenshot:
        """Capture a screenshot of the current state."""
        import tempfile

        from PIL import Image

        screenshot_array = await self._capture_screenshot_array(region)

        # Save to temp file (Screenshot requires a path)
        fd, temp_path = tempfile.mkstemp(suffix=f".{self.settings.screenshot_format}")
        img = Image.fromarray(screenshot_array)
        img.save(temp_path)

        return Screenshot(
            id=str(uuid.uuid4()),
            path=Path(temp_path),
            viewport=Viewport(
                width=screenshot_array.shape[1],
                height=screenshot_array.shape[0],
            ),
        )

    async def navigate_to_route(self, route: str) -> None:
        """Navigate to a specific route.

        For desktop apps, this is handled by UI-TARS actions.
        """
        # UI-TARS handles navigation through actions
        pass

    async def simulate_interaction(self, action: InteractionAction) -> StateChange:
        """Simulate a user interaction and observe state changes.

        The ``x`` and ``y`` of its metadata are absolute screen coordinates.
        """
        screenshot_before = await self._capture_screenshot_array()

        # Execute the action
        await self._execute_hal_action(
            action.action_type,
            x=int(action.metadata.get("x", 0)) if action.metadata.get("x") else None,
            y=int(action.metadata.get("y", 0)) if action.metadata.get("y") else None,
            text=action.action_value,
            keys=(
                _split_hotkey(action.action_value)
                if action.action_type == "hotkey" and action.action_value
                else None
            ),
        )

        # Wait for UI to settle
        await asyncio.sleep(0.5)

        # Capture after state
        screenshot_after = await self._capture_screenshot_array()

        # Compare states
        state_changed = not np.array_equal(screenshot_before, screenshot_after)

        return StateChange(
            screenshot_before=self._save_temp_screenshot(screenshot_before),
            screenshot_after=self._save_temp_screenshot(screenshot_after),
            metadata={"state_changed": state_changed},
        )

    async def disconnect(self) -> None:
        """Disconnect from the target application."""
        if self._screen_capture:
            self._screen_capture.close()
            self._screen_capture = None
        self._connected = False
        logger.info("UI-TARS explorer disconnected")

    @classmethod
    def supports_target(cls, target: ExtractionTarget) -> bool:
        """Check if this extractor supports the given target type.

        UI-TARS supports desktop applications via screen capture.
        """
        # The orchestrator's own target has no runtime type
        return getattr(target, "runtime_type", None) in (
            RuntimeType.NATIVE,
            RuntimeType.TAURI,
            RuntimeType.ELECTRON,
        )

    async def explore(
        self,
        goal: str | None = None,
        config: UITARSExplorationConfig | None = None,
        progress_callback: Callable[[int, str, str], None] | None = None,
    ) -> ExplorationTrajectory:
        """Run autonomous exploration using UI-TARS.

        Args:
            goal: Exploration goal (e.g., "Explore the settings menu")
            config: Full exploration configuration
            progress_callback: Optional callback called after each step with
                (step_number, thought_reasoning, action_description)

        Returns:
            ExplorationTrajectory with all discovered states and transitions
        """
        if not self._connected:
            raise RuntimeError("Explorer not connected. Call connect() first.")

        # Build config
        if config is None:
            config = UITARSExplorationConfig(
                goal=goal
                or "Explore this application and discover all available features",
            )
        elif goal:
            config.goal = goal

        # Initialize trajectory
        trajectory = ExplorationTrajectory(
            trajectory_id=str(uuid.uuid4()),
            goal=config.goal,
            output_dir=config.output_dir,
        )

        # Setup output directory
        if config.save_screenshots and config.output_dir:
            config.output_dir.mkdir(parents=True, exist_ok=True)

        max_steps = config.max_steps or self.settings.max_exploration_steps
        timeout = config.timeout_seconds or self.settings.exploration_timeout_seconds
        start_time = time.time()

        # State tracking for loop detection
        state_hashes: list[str] = []

        logger.info(f"Starting exploration: {config.goal}")

        for step_index in range(max_steps):
            # Check timeout
            if time.time() - start_time > timeout:
                logger.info("Exploration timeout reached")
                trajectory.complete("timeout")
                break

            try:
                # Capture current screenshot
                screenshot = await self._capture_screenshot_array()

                # Check for loops
                if config.detect_loops:
                    state_hash = self._hash_screenshot(screenshot)
                    recent_hashes = state_hashes[-config.loop_threshold :]
                    if state_hash in recent_hashes:
                        logger.info("Loop detected, breaking out")
                        trajectory.complete("loop_detected")
                        break
                    state_hashes.append(state_hash)

                # Build prompt with history context
                prompt = self._build_exploration_prompt(
                    config.goal,
                    step_index,
                    trajectory.steps[-3:] if trajectory.steps else [],
                )

                # Run inference
                request = UITARSInferenceRequest(
                    image=screenshot,
                    prompt=prompt,
                    max_new_tokens=self.settings.max_new_tokens,
                    temperature=self.settings.temperature,
                )

                step_start = time.time()
                result = self.provider.infer(request)

                # Check if done
                if result.action.action_type == UITARSActionType.DONE:
                    logger.info("UI-TARS indicated task complete")
                    trajectory.complete("completed")
                    break

                # Execute action
                success = await self._execute_action(result.action)

                # Wait for UI to settle
                await asyncio.sleep(0.3)

                # Capture after screenshot
                screenshot_after = await self._capture_screenshot_array()

                # Create step record
                step = UITARSStep(
                    step_index=step_index,
                    thought=result.thought,
                    action=result.action,
                    screenshot_before=(
                        screenshot if not config.save_screenshots else None
                    ),
                    screenshot_after=(
                        screenshot_after if not config.save_screenshots else None
                    ),
                    execution_time_ms=(time.time() - step_start) * 1000,
                    success=success,
                )

                # Save screenshots if configured
                if config.save_screenshots and config.output_dir:
                    step.screenshot_before_path = await self._save_screenshot(
                        screenshot,
                        config.output_dir
                        / f"step_{step_index:03d}_before.{self.settings.screenshot_format}",
                    )
                    step.screenshot_after_path = await self._save_screenshot(
                        screenshot_after,
                        config.output_dir
                        / f"step_{step_index:03d}_after.{self.settings.screenshot_format}",
                    )

                trajectory.add_step(step)

                # Call progress callback if provided
                if progress_callback:
                    action_desc = f"{result.action.action_type.value}"
                    if result.action.x is not None and result.action.y is not None:
                        action_desc += f" at ({result.action.x}, {result.action.y})"
                    if result.action.text:
                        action_desc += f": {result.action.text[:50]}"
                    progress_callback(step_index, result.thought.reasoning, action_desc)

                logger.info(
                    f"Step {step_index}: {result.action.action_type.value} "
                    f"({result.thought.reasoning[:50]}...)"
                )

            except Exception as e:
                logger.error(f"Exploration step {step_index} failed: {e}")
                step = UITARSStep(
                    step_index=step_index,
                    thought=(
                        result.thought
                        if "result" in dir()
                        else UITARSStep(
                            step_index=step_index,
                            thought=type("Thought", (), {"reasoning": str(e)})(),
                            action=type(
                                "Action", (), {"action_type": UITARSActionType.WAIT}
                            )(),
                        ).thought
                    ),
                    action=(
                        result.action
                        if "result" in dir()
                        else UITARSStep(
                            step_index=step_index,
                            thought=type("Thought", (), {"reasoning": str(e)})(),
                            action=type(
                                "Action", (), {"action_type": UITARSActionType.WAIT}
                            )(),
                        ).action
                    ),
                    success=False,
                    error=str(e),
                )
                trajectory.add_step(step)

                # Call progress callback for failed steps too
                if progress_callback:
                    progress_callback(step_index, f"Error: {e}", "failed")

        if trajectory.final_status == "incomplete":
            trajectory.complete("max_steps_reached")

        logger.info(
            f"Exploration complete: {trajectory.successful_steps}/{trajectory.total_steps} steps"
        )
        return trajectory

    async def _capture_screenshot_array(
        self,
        region: BoundingBox | None = None,
    ) -> np.ndarray[Any, Any]:
        """Capture screenshot as numpy array.

        Args:
            region: Optional region to capture

        Returns:
            RGB numpy array
        """
        if region:
            monitor = {
                "left": region.x,
                "top": region.y,
                "width": region.width,
                "height": region.height,
            }
        else:
            # The primary monitor, or the first one if the system marks none
            monitors = self._screen_capture.monitors
            monitor = monitors[(marked_primary(monitors) or 0) + 1]
            self._captured_origin = (monitor["left"], monitor["top"])

        screenshot = self._screen_capture.grab(monitor)

        # Convert to numpy RGB (mss captures BGRA)
        img = np.array(screenshot)
        # BGRA to RGB
        return img[:, :, [2, 1, 0]]

    async def _execute_action(self, action: Any) -> bool:
        """Execute a UI-TARS action through the HAL controllers.

        Args:
            action: UITARSAction to execute, with coordinates in the last capture
                of a whole monitor

        Returns:
            True if action succeeded
        """
        left, top = self._captured_origin
        try:
            return await self._execute_hal_action(
                action.action_type.value,
                x=None if action.x is None else action.x + left,
                y=None if action.y is None else action.y + top,
                text=action.text,
                scroll_direction=action.scroll_direction,
                scroll_amount=action.scroll_amount,
                keys=action.keys,
                duration=action.duration,
                end_x=None if action.end_x is None else action.end_x + left,
                end_y=None if action.end_y is None else action.end_y + top,
            )
        except Exception as e:
            logger.error(f"Action execution failed: {e}")
            return False

    async def _execute_hal_action(
        self,
        action_type: str,
        x: int | None = None,
        y: int | None = None,
        text: str | None = None,
        scroll_direction: str | None = None,
        scroll_amount: int | None = None,
        keys: list[str] | None = None,
        duration: float | None = None,
        end_x: int | None = None,
        end_y: int | None = None,
    ) -> bool:
        """Execute action through the HAL mouse/keyboard controllers.

        Args:
            action_type: Type of action (click, type, scroll, etc.)
            x, y: Coordinates for click/type actions
            text: Text for type action
            scroll_direction: Direction for scroll
            scroll_amount: Amount to scroll
            keys: Keys for hotkey
            duration: Duration for wait
            end_x, end_y: End coordinates for drag

        Returns:
            True if successful
        """
        return await execute_hal_action(
            action_type,
            x=x,
            y=y,
            text=text,
            scroll_direction=scroll_direction,
            scroll_amount=scroll_amount,
            keys=keys,
            duration=duration,
            end_x=end_x,
            end_y=end_y,
            mouse=self._hal_mouse,
            keyboard=self._hal_keyboard,
            # The explorer has always reported a pointer action without
            # coordinates (or a hotkey without keys) as a failure.
            incomplete_action_result=False,
        )

    def _build_exploration_prompt(
        self,
        goal: str,
        step_index: int,
        recent_steps: list[UITARSStep],
    ) -> str:
        """Build the exploration prompt for UI-TARS.

        Args:
            goal: Exploration goal
            step_index: Current step number
            recent_steps: Recent steps for context

        Returns:
            Prompt string
        """
        prompt_parts = [
            f"Task: {goal}",
            f"Step: {step_index + 1}",
        ]

        if recent_steps:
            prompt_parts.append("Recent actions:")
            for step in recent_steps:
                prompt_parts.append(
                    f"- {step.action.action_type.value}: {step.thought.reasoning[:100]}"
                )

        prompt_parts.append(
            "Analyze the screenshot and decide the next action to progress toward the goal. "
            "Output your reasoning as Thought: and the action as Action:."
        )

        return "\n".join(prompt_parts)

    def _hash_screenshot(self, screenshot: np.ndarray[Any, Any]) -> str:
        """Create a hash of a screenshot for loop detection.

        Args:
            screenshot: Screenshot array

        Returns:
            Hash string
        """
        # Downsample for faster comparison
        small = screenshot[::10, ::10]
        return hashlib.md5(small.tobytes()).hexdigest()

    async def _save_screenshot(
        self,
        screenshot: np.ndarray[Any, Any],
        path: Path,
    ) -> Path:
        """Save screenshot to file.

        Args:
            screenshot: Screenshot array
            path: Output path

        Returns:
            Path to saved file
        """
        from PIL import Image

        img = Image.fromarray(screenshot)
        img.save(path)
        return path

    def _save_temp_screenshot(self, screenshot: np.ndarray[Any, Any]) -> str | None:
        """Save screenshot to temp file and return path."""
        import tempfile

        from PIL import Image

        img = Image.fromarray(screenshot)
        fd, path = tempfile.mkstemp(suffix=f".{self.settings.screenshot_format}")
        img.save(path)
        return path
