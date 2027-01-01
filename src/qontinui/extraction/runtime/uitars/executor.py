"""UI-TARS Executor for runtime action execution.

This module provides execution capabilities using UI-TARS for element
grounding and action execution. Supports three modes:

1. Local (default): Uses existing RAG/template matching
2. UI-TARS: Always uses UI-TARS for grounding
3. Hybrid: Tries local first, falls back to UI-TARS if confidence is low
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ....primary_monitor import marked_primary
from .config import UITARSSettings
from .hal_dispatch import execute_hal_action
from .models import (
    ActionResult,
    GroundingResult,
    UITARSAction,
    UITARSInferenceRequest,
)
from .provider import UITARSProviderBase, create_provider

if TYPE_CHECKING:
    from qontinui.hal.interfaces.keyboard_controller import IKeyboardController
    from qontinui.hal.interfaces.mouse_controller import IMouseController

logger = logging.getLogger(__name__)


# UI-TARS-1.5-7B's grounding template: bytedance/UI-TARS codes/ui_tars/prompt.py GROUNDING_DOUBAO,
# with its action space written in the start_box form README_coordinates.md documents. Sent as
# the user turn with NO system message, as upstream sends it. Measured 2026-12-17 on a 2560x1440
# frame (llama-swap 18a180dcf200, vLLM): 3/3 replies parsed and landed in their boxes, where
# GROUNDING_DOUBAO's own point form and the SFT template below each failed at least one.
# docker/llama-swap/validation/probes.json kind ground_click_uitars15 carries these same two
# strings; tests/extraction/runtime/uitars/test_provider.py pins that they stay equal.
UITARS15_GROUNDING_TEMPLATE = (
    "You are a GUI agent. You are given a task and your action history, with screenshots. "
    "You need to perform the next action to complete the task. \n\n## Output Format\n\n"
    "Action: ...\n\n\n## Action Space\n"
    "click(start_box='<|box_start|>(x1,y1)<|box_end|>')\n\n## User Instruction\n{target}"
)
UITARS15_GROUNDING_SYSTEM = ""
# The SFT checkpoints' (UI-TARS-2B-SFT, -7B-SFT) template, sent with NO system message. The
# settings' default system prompt made them worse: measured 2026-12-18 on a 2560x1440 frame
# (llama-swap 18a180dcf200, vLLM, temperature 0), with it UI-TARS-7B-SFT put the TERMINAL tab
# click at (256,60) on the 0-1000 grid, outside the tab, twice in a row; with none, both SFT
# checkpoints landed 3/3. docker/llama-swap/validation/probes.json kind ground_click_uitars
# carries these same two strings; tests/extraction/runtime/uitars/test_provider.py pins that.
SFT_GROUNDING_TEMPLATE = (
    "Find the exact location of: {target}\nOutput the center coordinates as Action: click(x, y)"
)
SFT_GROUNDING_SYSTEM = ""


def grounding_prompt(settings: UITARSSettings, target: str) -> tuple[str, str]:
    """(system_prompt, prompt) for grounding ``target`` with the model ``settings`` resolve to.

    Both families' system prompt is an empty string, which sends no system message: the
    settings' default system prompt is not used for grounding.
    """
    if settings.is_uitars15():
        return UITARS15_GROUNDING_SYSTEM, UITARS15_GROUNDING_TEMPLATE.format(target=target)
    return SFT_GROUNDING_SYSTEM, SFT_GROUNDING_TEMPLATE.format(target=target)


# Module-level cache for the interactability detector. Lazy-constructed on
# first use so UI-TARS doesn't pay for OmniParser imports unless the
# pre-filter env flag is on. Guarded by a lock so concurrent callers from
# different threads don't double-construct.
_INTERACTABILITY_DETECTOR: Any = None
_INTERACTABILITY_LOOKUP_FAILED: bool = False
_INTERACTABILITY_LOCK = threading.Lock()


def _prefilter_enabled() -> bool:
    return os.environ.get("QONTINUI_OMNIPARSER_PREFILTER", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _get_interactability_detector() -> Any | None:
    """Lazy-construct a shared OmniParserDetector for click-gating.

    Returns None if OmniParser is disabled or unavailable, in which case the
    gate is a no-op (UI-TARS output is returned unchanged).
    """
    global _INTERACTABILITY_DETECTOR, _INTERACTABILITY_LOOKUP_FAILED
    if _INTERACTABILITY_DETECTOR is not None:
        return _INTERACTABILITY_DETECTOR
    if _INTERACTABILITY_LOOKUP_FAILED:
        return None
    with _INTERACTABILITY_LOCK:
        if _INTERACTABILITY_DETECTOR is not None:
            return _INTERACTABILITY_DETECTOR
        if _INTERACTABILITY_LOOKUP_FAILED:
            return None
        try:
            from qontinui.discovery.element_detection.omniparser_detector import OmniParserDetector
            from qontinui.find.backends.omniparser_config import OmniParserSettings

            settings = OmniParserSettings()
            if not settings.enabled:
                _INTERACTABILITY_LOOKUP_FAILED = True
                return None
            _INTERACTABILITY_DETECTOR = OmniParserDetector(settings=settings)
            return _INTERACTABILITY_DETECTOR
        except Exception:
            logger.warning(
                "UI-TARS executor: OmniParser interactability gate unavailable, "
                "pre-filter will be a no-op",
                exc_info=True,
            )
            _INTERACTABILITY_LOOKUP_FAILED = True
            return None


def _gate_click_coordinate(screenshot: np.ndarray[Any, Any], x: int, y: int) -> str | None:
    """Check whether a UI-TARS click coordinate lands on an interactive element.

    Returns None on pass (gate disabled, or point is interactive).
    Returns a human-readable reason string on rejection.
    """
    if not _prefilter_enabled():
        return None
    detector = _get_interactability_detector()
    if detector is None:
        return None
    try:
        is_interactive, conf = detector.classify_point(screenshot, x, y)
    except Exception:
        logger.debug(
            "UI-TARS executor: interactability classification failed, passing click through",
            exc_info=True,
        )
        return None
    if is_interactive:
        return None
    return (
        f"click point ({x}, {y}) does not overlap any OmniParser-detected "
        f"interactive region (yolo_confidence={conf:.2f})"
    )


class LocalGrounder(Protocol):
    """Protocol for local grounding implementations.

    Allows UITARSExecutor to integrate with existing RAG/template grounding.
    """

    async def find(
        self,
        element_name: str,
        screenshot: np.ndarray[Any, Any],
    ) -> LocalGroundingResult:
        """Find element using local grounding (RAG/template).

        Args:
            element_name: Name or description of element to find
            screenshot: Current screenshot

        Returns:
            LocalGroundingResult with location and confidence
        """
        ...


@dataclass
class LocalGroundingResult:
    """Result from local grounding (RAG/template matching)."""

    x: int
    y: int
    confidence: float
    bbox: tuple[int, int, int, int] | None = None
    found: bool = True


class UITARSExecutor:
    """Execute actions using UI-TARS for visual grounding.

    Integrates with Qontinui's action system as an alternative or
    fallback grounding strategy.

    Example (UI-TARS only):
        executor = UITARSExecutor.from_settings(settings)
        result = await executor.ground_element(
            screenshot,
            "the blue Submit button"
        )

    Example (Hybrid with local fallback):
        executor = UITARSExecutor.from_settings(settings)
        executor.set_local_grounder(rag_grounder)
        result = await executor.hybrid_ground(
            "Submit button",
            screenshot,
            confidence_threshold=0.7
        )
    """

    def __init__(
        self,
        provider: UITARSProviderBase,
        settings: UITARSSettings,
        hal_mouse: IMouseController | None = None,
        hal_keyboard: IKeyboardController | None = None,
    ) -> None:
        """Initialize executor.

        Args:
            provider: UI-TARS inference provider
            settings: Configuration settings
            hal_mouse: Mouse controller for actions (defaults to the HAL
                factory's controller, resolved at first use)
            hal_keyboard: Keyboard controller for actions (defaults to the
                HAL factory's controller, resolved at first use)
        """
        self.provider = provider
        self.settings = settings
        self._hal_mouse = hal_mouse
        self._hal_keyboard = hal_keyboard
        self._local_grounder: LocalGrounder | None = None
        self._screen_capture: Any = None
        self._initialized = False

    @classmethod
    def from_settings(cls, settings: UITARSSettings | None = None) -> UITARSExecutor:
        """Create executor from settings.

        Args:
            settings: UI-TARS settings (uses defaults if not provided)

        Returns:
            Initialized UITARSExecutor
        """
        settings = settings or UITARSSettings()
        provider = create_provider(settings)
        return cls(provider, settings)

    def set_local_grounder(self, grounder: LocalGrounder) -> None:
        """Set the local grounder for hybrid mode.

        Args:
            grounder: Implementation of LocalGrounder protocol
        """
        self._local_grounder = grounder

    def _ensure_initialized(self) -> None:
        """Ensure provider and screen capture are initialized."""
        if not self._initialized:
            if not self.provider.is_available():
                self.provider.initialize()

            try:
                import mss

                self._screen_capture = mss.mss()
            except ImportError:
                logger.warning("mss not installed, screenshot capture unavailable")

            self._initialized = True

    async def ground_element(
        self,
        screenshot: np.ndarray[Any, Any],
        element_description: str,
    ) -> GroundingResult:
        """Find element coordinates using UI-TARS visual grounding.

        Args:
            screenshot: Current screen capture (RGB numpy array)
            element_description: Natural language description of element
                               (e.g., "the Submit button", "search input field")

        Returns:
            GroundingResult with coordinates, confidence, and bounding box
        """
        self._ensure_initialized()

        start_time = time.time()

        system_prompt, prompt = grounding_prompt(self.settings, element_description)
        logger.debug(
            "UI-TARS grounding template for %s: %s",
            self.settings.resolved_model_id(),
            "1.5" if self.settings.is_uitars15() else "SFT",
        )

        request = UITARSInferenceRequest(
            image=screenshot,
            prompt=prompt,
            system_prompt=system_prompt,
            max_new_tokens=128,  # Shorter for grounding
            temperature=0.0,  # Deterministic
        )

        result = self.provider.infer(request)
        inference_time = (time.time() - start_time) * 1000

        # Extract coordinates from action
        if result.action.x is not None and result.action.y is not None:
            gated = _gate_click_coordinate(screenshot, result.action.x, result.action.y)
            if gated is not None:
                logger.info(
                    "UI-TARS grounding rejected by OmniParser interactability "
                    "filter at (%d, %d): %s",
                    result.action.x,
                    result.action.y,
                    gated,
                )
                return GroundingResult(
                    x=result.action.x,
                    y=result.action.y,
                    confidence=0.0,
                    element_description=element_description,
                    found_description=(
                        f"Rejected by interactability filter: {gated}. "
                        f"Original reasoning: {result.thought.reasoning}"
                    ),
                    raw_output=result.raw_output,
                    inference_time_ms=inference_time,
                )
            return GroundingResult(
                x=result.action.x,
                y=result.action.y,
                confidence=result.action.confidence,
                element_description=element_description,
                found_description=result.thought.reasoning,
                raw_output=result.raw_output,
                inference_time_ms=inference_time,
            )
        else:
            # Grounding failed
            return GroundingResult(
                x=0,
                y=0,
                confidence=0.0,
                element_description=element_description,
                found_description=f"Failed to ground: {result.thought.reasoning}",
                raw_output=result.raw_output,
                inference_time_ms=inference_time,
            )

    async def execute_action(
        self,
        screenshot: np.ndarray[Any, Any],
        action_description: str,
    ) -> ActionResult:
        """Execute an action described in natural language.

        Uses UI-TARS Thought-Action decomposition to:
        1. Understand the action intent
        2. Ground the target element
        3. Execute through the HAL input controllers

        Args:
            screenshot: Current screen (RGB numpy array), from (0, 0) of it on:
                       a point in it is used as a point on the screen
            action_description: Natural language action description
                               (e.g., "Click the Save button",
                                "Type 'hello' in the search box")

        Returns:
            ActionResult with success status, coordinates used, confidence
        """
        self._ensure_initialized()

        start_time = time.time()

        # Build action prompt
        prompt = (
            f"Task: {action_description}\n"
            "Analyze the screenshot and perform the action. "
            "Output your reasoning as Thought: and the action as Action:."
        )

        request = UITARSInferenceRequest(
            image=screenshot,
            prompt=prompt,
            max_new_tokens=self.settings.max_new_tokens,
            temperature=self.settings.temperature,
        )

        result = self.provider.infer(request)

        # Create grounding result if coordinates available
        grounding = None
        if result.action.x is not None and result.action.y is not None:
            grounding = GroundingResult(
                x=result.action.x,
                y=result.action.y,
                confidence=result.action.confidence,
                element_description=action_description,
            )

        # Gate LLM-produced click coordinates through the interactability
        # filter (when enabled). If the target point doesn't overlap any
        # YOLO-detected interactive region, reject the action rather than
        # fire an input action at an arbitrary pixel.
        gate_rejected: str | None = None
        if result.action.x is not None and result.action.y is not None:
            gate_rejected = _gate_click_coordinate(screenshot, result.action.x, result.action.y)
        if gate_rejected is not None:
            logger.info(
                "UI-TARS execute_action rejected by OmniParser interactability "
                "filter at (%d, %d): %s",
                result.action.x,
                result.action.y,
                gate_rejected,
            )
            if grounding is not None:
                grounding = GroundingResult(
                    x=grounding.x,
                    y=grounding.y,
                    confidence=0.0,
                    element_description=grounding.element_description,
                    found_description=f"Rejected by interactability filter: {gate_rejected}",
                )
            return ActionResult(
                success=False,
                thought=result.thought,
                action=result.action,
                grounding=grounding,
                screenshot_before=screenshot,
                screenshot_after=None,
                execution_time_ms=(time.time() - start_time) * 1000,
                state_changed=False,
            )

        # Execute the action
        success = await self._execute_hal_action(result.action)

        # Capture after screenshot
        screenshot_after = None
        if self._screen_capture:
            screenshot_after = await self._capture_screenshot()

        return ActionResult(
            success=success,
            thought=result.thought,
            action=result.action,
            grounding=grounding,
            screenshot_before=screenshot,
            screenshot_after=screenshot_after,
            execution_time_ms=(time.time() - start_time) * 1000,
            state_changed=True if success else False,
        )

    async def hybrid_ground(
        self,
        element_name: str,
        screenshot: np.ndarray[Any, Any],
        confidence_threshold: float | None = None,
    ) -> GroundingResult:
        """Hybrid grounding: try local first, fall back to UI-TARS.

        Args:
            element_name: Name/description of element to find
            screenshot: Current screenshot
            confidence_threshold: Min confidence for local grounding
                                 (uses settings default if not provided)

        Returns:
            GroundingResult from best available source
        """
        threshold = confidence_threshold or self.settings.confidence_threshold

        # 1. Try local grounding first if available
        if self._local_grounder is not None:
            try:
                local_result = await self._local_grounder.find(element_name, screenshot)

                if local_result.found and local_result.confidence >= threshold:
                    logger.debug(
                        f"Local grounding succeeded: {element_name} "
                        f"(confidence: {local_result.confidence:.2f})"
                    )
                    return GroundingResult(
                        x=local_result.x,
                        y=local_result.y,
                        confidence=local_result.confidence,
                        bbox=local_result.bbox,
                        element_description=element_name,
                        found_description="Found via local RAG/template matching",
                    )

                logger.debug(
                    f"Local grounding low confidence: {local_result.confidence:.2f} "
                    f"< {threshold:.2f}, falling back to UI-TARS"
                )

            except Exception as e:
                logger.warning(f"Local grounding failed: {e}, falling back to UI-TARS")

        # 2. Fall back to UI-TARS
        if self.settings.uitars_fallback_enabled:
            uitars_result = await self.ground_element(screenshot, element_name)
            logger.debug(
                f"UI-TARS grounding: {element_name} (confidence: {uitars_result.confidence:.2f})"
            )
            return uitars_result

        # 3. Return local result if UI-TARS fallback disabled
        if self._local_grounder is not None:
            local_result = await self._local_grounder.find(element_name, screenshot)
            return GroundingResult(
                x=local_result.x,
                y=local_result.y,
                confidence=local_result.confidence,
                bbox=local_result.bbox,
                element_description=element_name,
                found_description="Local grounding (fallback disabled)",
            )

        # 4. No grounding available
        return GroundingResult(
            x=0,
            y=0,
            confidence=0.0,
            element_description=element_name,
            found_description="No grounding method available",
        )

    async def _execute_hal_action(self, action: UITARSAction) -> bool:
        """Execute action through the HAL mouse/keyboard controllers.

        Args:
            action: UITARSAction to execute

        Returns:
            True if successful
        """
        return await execute_hal_action(
            action.action_type.value,
            x=action.x,
            y=action.y,
            text=action.text,
            scroll_direction=action.scroll_direction,
            scroll_amount=action.scroll_amount,
            keys=action.keys,
            duration=action.duration,
            end_x=action.end_x,
            end_y=action.end_y,
            mouse=self._hal_mouse,
            keyboard=self._hal_keyboard,
        )

    async def _capture_screenshot(self) -> np.ndarray[Any, Any] | None:
        """Capture current screenshot.

        Returns:
            RGB numpy array or None if capture unavailable
        """
        if not self._screen_capture:
            return None

        try:
            monitors = self._screen_capture.monitors
            # The primary monitor, or the first one if the system marks none
            monitor = monitors[(marked_primary(monitors) or 0) + 1]
            screenshot = self._screen_capture.grab(monitor)
            img = np.array(screenshot)
            # BGRA to RGB
            return img[:, :, [2, 1, 0]]
        except Exception as e:
            logger.error(f"Screenshot capture failed: {e}")
            return None


class HybridGrounder:
    """Combines local RAG grounding with UI-TARS fallback.

    This class provides a unified interface for element grounding that
    automatically handles fallback logic based on confidence thresholds.

    Example:
        grounder = HybridGrounder(
            local_grounder=rag_grounder,
            uitars_executor=uitars_executor,
            settings=settings
        )
        location = await grounder.ground(state_image, screenshot)
    """

    def __init__(
        self,
        local_grounder: LocalGrounder | None = None,
        uitars_executor: UITARSExecutor | None = None,
        settings: UITARSSettings | None = None,
    ) -> None:
        """Initialize hybrid grounder.

        Args:
            local_grounder: Local grounding implementation (RAG/template)
            uitars_executor: UI-TARS executor for fallback
            settings: Configuration settings
        """
        self.local_grounder = local_grounder
        self.uitars_executor = uitars_executor
        self.settings = settings or UITARSSettings()

    async def ground(
        self,
        element_name: str,
        screenshot: np.ndarray[Any, Any],
    ) -> GroundingResult:
        """Find element using hybrid grounding strategy.

        Behavior depends on execution_mode setting:
        - "local": Only use local grounding
        - "uitars": Only use UI-TARS
        - "hybrid": Try local first, fall back to UI-TARS

        Args:
            element_name: Name/description of element
            screenshot: Current screenshot

        Returns:
            GroundingResult with location and confidence
        """
        mode = self.settings.execution_mode

        if mode == "local":
            return await self._ground_local(element_name, screenshot)
        elif mode == "uitars":
            return await self._ground_uitars(element_name, screenshot)
        else:  # hybrid
            return await self._ground_hybrid(element_name, screenshot)

    async def _ground_local(
        self,
        element_name: str,
        screenshot: np.ndarray[Any, Any],
    ) -> GroundingResult:
        """Ground using local method only."""
        if self.local_grounder is None:
            return GroundingResult(
                x=0,
                y=0,
                confidence=0.0,
                element_description=element_name,
                found_description="No local grounder configured",
            )

        try:
            result = await self.local_grounder.find(element_name, screenshot)
            return GroundingResult(
                x=result.x,
                y=result.y,
                confidence=result.confidence,
                bbox=result.bbox,
                element_description=element_name,
                found_description="Local grounding",
            )
        except Exception as e:
            logger.error(f"Local grounding failed: {e}")
            return GroundingResult(
                x=0,
                y=0,
                confidence=0.0,
                element_description=element_name,
                found_description=f"Local grounding failed: {e}",
            )

    async def _ground_uitars(
        self,
        element_name: str,
        screenshot: np.ndarray[Any, Any],
    ) -> GroundingResult:
        """Ground using UI-TARS only."""
        if self.uitars_executor is None:
            return GroundingResult(
                x=0,
                y=0,
                confidence=0.0,
                element_description=element_name,
                found_description="No UI-TARS executor configured",
            )

        return await self.uitars_executor.ground_element(screenshot, element_name)

    async def _ground_hybrid(
        self,
        element_name: str,
        screenshot: np.ndarray[Any, Any],
    ) -> GroundingResult:
        """Ground using hybrid strategy (local first, UI-TARS fallback)."""
        # Try local first
        if self.local_grounder is not None:
            try:
                local_result = await self.local_grounder.find(element_name, screenshot)

                if (
                    local_result.found
                    and local_result.confidence >= self.settings.confidence_threshold
                ):
                    return GroundingResult(
                        x=local_result.x,
                        y=local_result.y,
                        confidence=local_result.confidence,
                        bbox=local_result.bbox,
                        element_description=element_name,
                        found_description="Local grounding (hybrid mode)",
                    )

            except Exception as e:
                logger.warning(f"Local grounding failed in hybrid mode: {e}")

        # Fall back to UI-TARS
        if self.settings.uitars_fallback_enabled and self.uitars_executor is not None:
            return await self.uitars_executor.ground_element(screenshot, element_name)

        # Return local result even if low confidence
        if self.local_grounder is not None:
            try:
                local_result = await self.local_grounder.find(element_name, screenshot)
                return GroundingResult(
                    x=local_result.x,
                    y=local_result.y,
                    confidence=local_result.confidence,
                    bbox=local_result.bbox,
                    element_description=element_name,
                    found_description="Local grounding (fallback disabled)",
                )
            except Exception:
                pass

        return GroundingResult(
            x=0,
            y=0,
            confidence=0.0,
            element_description=element_name,
            found_description="No grounding method succeeded",
        )
