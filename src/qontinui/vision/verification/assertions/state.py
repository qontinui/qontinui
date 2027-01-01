"""State assertions with environment integration.

Provides assertions for element visual states (enabled, disabled,
focused, checked, etc.) with support for learned visual signatures
from the GUI environment discovery.
"""

import logging
import time
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray
from qontinui_schemas.common import utc_now
from qontinui_schemas.testing.assertions import AssertionResult, AssertionStatus, BoundingBox

from qontinui.vision.environment.analyzers.states import VisualStateLearner
from qontinui.vision.verification.assertions.unsearchable import report_unsearchable

if TYPE_CHECKING:
    from qontinui_schemas.testing.environment import ElementState as LearnedState
    from qontinui_schemas.testing.environment import GUIEnvironment, VisualSignature

    from qontinui.vision.verification.config import VisionConfig
    from qontinui.vision.verification.locators.base import BaseLocator

logger = logging.getLogger(__name__)


class ElementState(StrEnum):
    """Element visual states."""

    ENABLED = "enabled"
    DISABLED = "disabled"
    FOCUSED = "focused"
    SELECTED = "selected"
    CHECKED = "checked"
    UNCHECKED = "unchecked"
    EXPANDED = "expanded"
    COLLAPSED = "collapsed"
    PRESSED = "pressed"
    HOVERED = "hovered"
    ACTIVE = "active"
    INACTIVE = "inactive"


# The learner names more states than there are here, and hovered differently
_LEARNED_STATES = {
    "enabled": ElementState.ENABLED,
    "disabled": ElementState.DISABLED,
    "hover": ElementState.HOVERED,
    "pressed": ElementState.PRESSED,
    "focused": ElementState.FOCUSED,
    "checked": ElementState.CHECKED,
    "unchecked": ElementState.UNCHECKED,
    "selected": ElementState.SELECTED,
    "expanded": ElementState.EXPANDED,
    "collapsed": ElementState.COLLAPSED,
}

# Distance in RGB space up to which two colors pass for the same. Two learned
# states that are no further apart tell nothing, and an element that is further
# from a learned state does not show it. Shades of one element vary by less, and
# white is 88 from the #CCCCCC of many disabled buttons.
_SAME_COLOR_DISTANCE = 30.0


def _colors(signature: "VisualSignature") -> list[NDArray[np.float64] | None]:
    """The background and foreground color of a signature, as far as it has them."""
    profile = signature.color_profile
    return [
        np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)
        if color
        else None
        for color in (
            (profile.background, profile.foreground) if profile else (None, None)
        )
    ]


def _state_colors(state: "LearnedState") -> list[NDArray[np.float64] | None]:
    """The colors that tell a learned state.

    The foreground is the mean of the center. There it shows the mark of a box,
    but for other elements only how much text they have.
    """
    background, foreground = _colors(state.visual_signature)
    has_mark = state.state_type.value in ("checked", "unchecked")
    return [background, foreground if has_mark else None]


def _nearness(
    seen: list[NDArray[np.float64] | None],
    state: list[NDArray[np.float64] | None],
    other: list[NDArray[np.float64] | None],
) -> float:
    """How much nearer the seen colors are to one state than to another.

    Only the colors in which the two states clearly differ count.

    Returns:
        1.0 at the state, 0.0 at the other and 0.5 halfway or if they do not differ.
    """
    to_state = to_other = 0.0
    for seen_color, color, other_color in zip(seen, state, other, strict=True):
        if seen_color is None or color is None or other_color is None:
            continue
        if np.linalg.norm(color - other_color) > _SAME_COLOR_DISTANCE:
            to_state += float(np.sum((seen_color - color) ** 2))
            to_other += float(np.sum((seen_color - other_color) ** 2))
    if to_state == to_other:
        return 0.5
    return float(np.sqrt(to_other) / (np.sqrt(to_state) + np.sqrt(to_other)))


def _shows(
    seen: list[NDArray[np.float64] | None], state: list[NDArray[np.float64] | None]
) -> bool:
    """Whether the seen colors are those of a state, as far as it has them."""
    return all(
        np.linalg.norm(seen_color - color) <= _SAME_COLOR_DISTANCE
        for seen_color, color in zip(seen, state, strict=True)
        if seen_color is not None and color is not None
    )


@dataclass
class StateDetectionResult:
    """Result of state detection."""

    detected_state: ElementState | None
    confidence: float
    method: str  # 'environment', 'heuristic', 'template'
    details: dict


class StateDetector:
    """Detects element visual states.

    Integrates with discovered GUI environment for accurate
    state detection based on learned visual signatures.

    Usage:
        detector = StateDetector(config, environment)

        # Detect state
        result = detector.detect_state(element_region, screenshot)

        # Check specific state
        is_enabled = detector.is_enabled(element_region, screenshot)
    """

    def __init__(
        self,
        config: "VisionConfig | None" = None,
        environment: "GUIEnvironment | None" = None,
    ) -> None:
        """Initialize state detector.

        Args:
            config: Vision configuration.
            environment: GUI environment with learned states.
        """
        self._config = config
        self._environment = environment

    def _extract_region(
        self,
        screenshot: NDArray[np.uint8],
        bounds: BoundingBox,
    ) -> NDArray[np.uint8]:
        """Extract region from screenshot.

        Args:
            screenshot: Full screenshot.
            bounds: Region bounds.

        Returns:
            Cropped region.
        """
        return screenshot[
            bounds.y : bounds.y + bounds.height,
            bounds.x : bounds.x + bounds.width,
        ]

    def _match_learned_states(
        self,
        region: NDArray[np.uint8],
        names: Collection[str],
    ) -> tuple[str, float] | None:
        """Find which of the named learned states an element shows.

        The element is measured as the learner measured its samples. A state
        matches only if the element has its colors and is clearly nearer to it
        than to each other named state of the same element type, so a state
        learned without an alternative decides nothing.

        Args:
            region: Element region.
            names: Names of the states to choose from.

        Returns:
            Name of the state and confidence (0.5-1.0), or None if undecided.
        """
        if self._environment is None or self._environment.visual_states is None:
            return None

        seen = _colors(VisualStateLearner().extract_visual_signature(region))
        matches: list[tuple[str, float]] = []
        for element_type in self._environment.visual_states.element_states.values():
            learned = {
                state.state_type.value: _state_colors(state)
                for state in element_type.states.values()
                if state.state_type.value in names
            }
            for name, colors in learned.items():
                others = [c for other, c in learned.items() if other != name]
                if others and _shows(seen, colors):
                    confidence = min(_nearness(seen, colors, c) for c in others)
                    matches.append((name, confidence))

        best = max(matches, key=lambda match: match[1], default=None)
        return best if best and best[1] > 0.6 else None

    def detect_state(
        self,
        bounds: BoundingBox,
        screenshot: NDArray[np.uint8],
    ) -> StateDetectionResult:
        """Detect element's visual state.

        Args:
            bounds: Element bounding box.
            screenshot: Screenshot to analyze.

        Returns:
            State detection result.
        """
        region = self._extract_region(screenshot, bounds)

        if region.size == 0:
            return StateDetectionResult(
                detected_state=None,
                confidence=0.0,
                method="none",
                details={"error": "Empty region"},
            )

        # Try environment-based detection first
        learned = self._match_learned_states(region, _LEARNED_STATES)
        if learned:
            name, confidence = learned
            return StateDetectionResult(
                detected_state=_LEARNED_STATES[name],
                confidence=confidence,
                method="environment",
                details={},
            )

        # Fall back to heuristic detection
        return self._detect_state_heuristic(region)

    @staticmethod
    def _saturation_and_brightness(region: NDArray[np.uint8]) -> tuple[float, float]:
        # The median brightness is that of the background, whatever the text
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        return float(hsv[:, :, 1].mean()), float(np.median(hsv[:, :, 2]))

    def _looks_enabled(self, region: NDArray[np.uint8]) -> bool:
        """Disabled elements are grey: neither colored nor bright."""
        saturation, brightness = self._saturation_and_brightness(region)
        return saturation >= 50 or brightness >= 200

    def _detect_state_heuristic(
        self,
        region: NDArray[np.uint8],
    ) -> StateDetectionResult:
        """Detect state using visual heuristics.

        Args:
            region: Element region.

        Returns:
            State detection result.
        """
        saturation, brightness = self._saturation_and_brightness(region)

        # Analyze edges for focus ring detection
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        edge_ratio = edges.sum() / (region.shape[0] * region.shape[1] * 255)

        details = {
            "saturation": float(saturation),
            "brightness": float(brightness),
            "edge_ratio": float(edge_ratio),
        }

        # Determine most likely state
        if not self._looks_enabled(region):
            return StateDetectionResult(
                detected_state=ElementState.DISABLED,
                confidence=0.7,
                method="heuristic",
                details=details,
            )

        if edge_ratio > 0.15:
            return StateDetectionResult(
                detected_state=ElementState.FOCUSED,
                confidence=0.6,
                method="heuristic",
                details=details,
            )

        if brightness > 200:
            return StateDetectionResult(
                detected_state=ElementState.HOVERED,
                confidence=0.5,
                method="heuristic",
                details=details,
            )

        return StateDetectionResult(
            detected_state=ElementState.ENABLED,
            confidence=0.6,
            method="heuristic",
            details=details,
        )

    def is_enabled(
        self,
        bounds: BoundingBox,
        screenshot: NDArray[np.uint8],
    ) -> tuple[bool, float]:
        """Check if element appears enabled.

        Args:
            bounds: Element bounding box.
            screenshot: Screenshot to analyze.

        Returns:
            Tuple of (is_enabled, confidence).
        """
        region = self._extract_region(screenshot, bounds)
        learned = self._match_learned_states(region, ("enabled", "disabled"))
        if learned:
            return learned[0] == "enabled", learned[1]

        is_enabled = self._looks_enabled(region)
        confidence = 0.6 if is_enabled else 0.7

        return is_enabled, confidence

    def is_disabled(
        self,
        bounds: BoundingBox,
        screenshot: NDArray[np.uint8],
    ) -> tuple[bool, float]:
        """Check if element appears disabled.

        Args:
            bounds: Element bounding box.
            screenshot: Screenshot to analyze.

        Returns:
            Tuple of (is_disabled, confidence).
        """
        is_enabled, confidence = self.is_enabled(bounds, screenshot)
        return not is_enabled, confidence

    def is_focused(
        self,
        bounds: BoundingBox,
        screenshot: NDArray[np.uint8],
    ) -> tuple[bool, float]:
        """Check if element appears focused.

        Args:
            bounds: Element bounding box.
            screenshot: Screenshot to analyze.

        Returns:
            Tuple of (is_focused, confidence).
        """
        region = self._extract_region(screenshot, bounds)
        learned = self._match_learned_states(region, ("focused", "unfocused"))
        if learned:
            return learned[0] == "focused", learned[1]

        # Check for focus ring (bright border)
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        edge_ratio = edges.sum() / (region.shape[0] * region.shape[1] * 255)

        is_focused = edge_ratio > 0.1
        confidence = min(edge_ratio * 5, 0.9) if is_focused else 0.6

        return bool(is_focused), float(confidence)

    @staticmethod
    def _knob_is_right(switch: NDArray[np.uint8]) -> bool:
        """Whether what stands out from the track of a switch is on its right."""
        gray = cv2.cvtColor(switch, cv2.COLOR_BGR2GRAY).astype(int)
        _, columns = np.nonzero(np.abs(gray - np.median(gray)) > 25)
        return bool(columns.size and columns.mean() > (switch.shape[1] - 1) / 2)

    def is_checked(
        self,
        bounds: BoundingBox,
        screenshot: NDArray[np.uint8],
    ) -> tuple[bool, float]:
        """Check if checkbox/toggle appears checked.

        Args:
            bounds: Element bounding box.
            screenshot: Screenshot to analyze.

        Returns:
            Tuple of (is_checked, confidence).
        """
        region = self._extract_region(screenshot, bounds)
        learned = self._match_learned_states(region, ("checked", "unchecked"))
        if learned:
            return learned[0] == "checked", learned[1]

        # Only the interior: every box has a border that contrasts with it
        dy, dx = region.shape[0] // 5, region.shape[1] // 5
        interior = region[dy : region.shape[0] - dy, dx : region.shape[1] - dx]

        height, width = region.shape[:2]
        if 1.5 <= width / height <= 2.5:
            has_mark = self._knob_is_right(region)
        else:
            has_mark = cv2.cvtColor(interior, cv2.COLOR_BGR2GRAY).std() > 25
        # Not the saturation, which is high for the nearly black boxes of dark themes
        colorfulness = interior.max(axis=2).astype(int) - interior.min(axis=2)
        has_fill = colorfulness.mean() > 50

        is_checked = bool(has_mark or has_fill)
        confidence = 0.7 if is_checked else 0.6

        return is_checked, confidence


class StateAssertion:
    """Assertions for element visual states.

    Integrates with GUI environment for accurate state detection.

    Usage:
        assertion = StateAssertion(locator, config, environment)

        # State assertions
        result = await assertion.to_be_enabled(screenshot)
        result = await assertion.to_be_disabled(screenshot)
        result = await assertion.to_be_focused(screenshot)
        result = await assertion.to_be_checked(screenshot)
    """

    def __init__(
        self,
        locator: "BaseLocator",
        config: "VisionConfig | None" = None,
        environment: "GUIEnvironment | None" = None,
    ) -> None:
        """Initialize state assertion.

        Args:
            locator: Locator for finding the element.
            config: Vision configuration.
            environment: GUI environment with learned states.
        """
        self._locator = locator
        self._config = config
        self._environment = environment
        self._detector = StateDetector(config, environment)

    @report_unsearchable
    async def to_be_enabled(
        self,
        screenshot: NDArray[np.uint8],
    ) -> AssertionResult:
        """Assert element appears enabled.

        Args:
            screenshot: Screenshot to analyze.

        Returns:
            Assertion result.
        """
        started_at = utc_now()
        start_time = time.monotonic()

        match = await self._locator.find(screenshot)
        if match is None:
            elapsed_ms = int((time.monotonic() - start_time) * 1000)
            completed_at = utc_now()
            return AssertionResult(
                assertion_id="state_enabled",
                assertion_method="to_be_enabled",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message="Element not found",
                expected_value="enabled",
                actual_value="not found",
                matches_found=0,
                duration_ms=elapsed_ms,
            )

        is_enabled, confidence = self._detector.is_enabled(match.bounds, screenshot)

        elapsed_ms = int((time.monotonic() - start_time) * 1000)
        completed_at = utc_now()

        if is_enabled:
            return AssertionResult(
                assertion_id="state_enabled",
                assertion_method="to_be_enabled",
                status=AssertionStatus.PASSED,
                started_at=started_at,
                completed_at=completed_at,
                expected_value="enabled",
                actual_value="enabled",
                matches_found=1,
                duration_ms=elapsed_ms,
            )
        else:
            return AssertionResult(
                assertion_id="state_enabled",
                assertion_method="to_be_enabled",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message=f"Element appears disabled (confidence: {confidence:.0%})",
                expected_value="enabled",
                actual_value="disabled",
                matches_found=0,
                duration_ms=elapsed_ms,
            )

    @report_unsearchable
    async def to_be_disabled(
        self,
        screenshot: NDArray[np.uint8],
    ) -> AssertionResult:
        """Assert element appears disabled.

        Args:
            screenshot: Screenshot to analyze.

        Returns:
            Assertion result.
        """
        started_at = utc_now()
        start_time = time.monotonic()

        match = await self._locator.find(screenshot)
        if match is None:
            elapsed_ms = int((time.monotonic() - start_time) * 1000)
            completed_at = utc_now()
            return AssertionResult(
                assertion_id="state_disabled",
                assertion_method="to_be_disabled",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message="Element not found",
                expected_value="disabled",
                actual_value="not found",
                matches_found=0,
                duration_ms=elapsed_ms,
            )

        is_disabled, confidence = self._detector.is_disabled(match.bounds, screenshot)

        elapsed_ms = int((time.monotonic() - start_time) * 1000)
        completed_at = utc_now()

        if is_disabled:
            return AssertionResult(
                assertion_id="state_disabled",
                assertion_method="to_be_disabled",
                status=AssertionStatus.PASSED,
                started_at=started_at,
                completed_at=completed_at,
                expected_value="disabled",
                actual_value="disabled",
                matches_found=1,
                duration_ms=elapsed_ms,
            )
        else:
            return AssertionResult(
                assertion_id="state_disabled",
                assertion_method="to_be_disabled",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message=f"Element appears enabled (confidence: {confidence:.0%})",
                expected_value="disabled",
                actual_value="enabled",
                matches_found=0,
                duration_ms=elapsed_ms,
            )

    @report_unsearchable
    async def to_be_focused(
        self,
        screenshot: NDArray[np.uint8],
    ) -> AssertionResult:
        """Assert element appears focused.

        Args:
            screenshot: Screenshot to analyze.

        Returns:
            Assertion result.
        """
        started_at = utc_now()
        start_time = time.monotonic()

        match = await self._locator.find(screenshot)
        if match is None:
            elapsed_ms = int((time.monotonic() - start_time) * 1000)
            completed_at = utc_now()
            return AssertionResult(
                assertion_id="state_focused",
                assertion_method="to_be_focused",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message="Element not found",
                expected_value="focused",
                actual_value="not found",
                matches_found=0,
                duration_ms=elapsed_ms,
            )

        is_focused, confidence = self._detector.is_focused(match.bounds, screenshot)

        elapsed_ms = int((time.monotonic() - start_time) * 1000)
        completed_at = utc_now()

        if is_focused:
            return AssertionResult(
                assertion_id="state_focused",
                assertion_method="to_be_focused",
                status=AssertionStatus.PASSED,
                started_at=started_at,
                completed_at=completed_at,
                expected_value="focused",
                actual_value="focused",
                matches_found=1,
                duration_ms=elapsed_ms,
            )
        else:
            return AssertionResult(
                assertion_id="state_focused",
                assertion_method="to_be_focused",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message=f"Element does not appear focused (confidence: {confidence:.0%})",
                expected_value="focused",
                actual_value="not focused",
                matches_found=0,
                duration_ms=elapsed_ms,
            )

    @report_unsearchable
    async def to_be_checked(
        self,
        screenshot: NDArray[np.uint8],
    ) -> AssertionResult:
        """Assert checkbox/toggle appears checked.

        Args:
            screenshot: Screenshot to analyze.

        Returns:
            Assertion result.
        """
        started_at = utc_now()
        start_time = time.monotonic()

        match = await self._locator.find(screenshot)
        if match is None:
            elapsed_ms = int((time.monotonic() - start_time) * 1000)
            completed_at = utc_now()
            return AssertionResult(
                assertion_id="state_checked",
                assertion_method="to_be_checked",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message="Element not found",
                expected_value="checked",
                actual_value="not found",
                matches_found=0,
                duration_ms=elapsed_ms,
            )

        is_checked, confidence = self._detector.is_checked(match.bounds, screenshot)

        elapsed_ms = int((time.monotonic() - start_time) * 1000)
        completed_at = utc_now()

        if is_checked:
            return AssertionResult(
                assertion_id="state_checked",
                assertion_method="to_be_checked",
                status=AssertionStatus.PASSED,
                started_at=started_at,
                completed_at=completed_at,
                expected_value="checked",
                actual_value="checked",
                matches_found=1,
                duration_ms=elapsed_ms,
            )
        else:
            return AssertionResult(
                assertion_id="state_checked",
                assertion_method="to_be_checked",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message=f"Element appears unchecked (confidence: {confidence:.0%})",
                expected_value="checked",
                actual_value="unchecked",
                matches_found=0,
                duration_ms=elapsed_ms,
            )

    @report_unsearchable
    async def to_be_unchecked(
        self,
        screenshot: NDArray[np.uint8],
    ) -> AssertionResult:
        """Assert checkbox/toggle appears unchecked.

        Args:
            screenshot: Screenshot to analyze.

        Returns:
            Assertion result.
        """
        started_at = utc_now()
        start_time = time.monotonic()

        match = await self._locator.find(screenshot)
        if match is None:
            elapsed_ms = int((time.monotonic() - start_time) * 1000)
            completed_at = utc_now()
            return AssertionResult(
                assertion_id="state_unchecked",
                assertion_method="to_be_unchecked",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message="Element not found",
                expected_value="unchecked",
                actual_value="not found",
                matches_found=0,
                duration_ms=elapsed_ms,
            )

        is_checked, confidence = self._detector.is_checked(match.bounds, screenshot)

        elapsed_ms = int((time.monotonic() - start_time) * 1000)
        completed_at = utc_now()

        if not is_checked:
            return AssertionResult(
                assertion_id="state_unchecked",
                assertion_method="to_be_unchecked",
                status=AssertionStatus.PASSED,
                started_at=started_at,
                completed_at=completed_at,
                expected_value="unchecked",
                actual_value="unchecked",
                matches_found=1,
                duration_ms=elapsed_ms,
            )
        else:
            return AssertionResult(
                assertion_id="state_unchecked",
                assertion_method="to_be_unchecked",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message=f"Element appears checked (confidence: {confidence:.0%})",
                expected_value="unchecked",
                actual_value="checked",
                matches_found=0,
                duration_ms=elapsed_ms,
            )

    @report_unsearchable
    async def to_have_state(
        self,
        expected_state: str | ElementState,
        screenshot: NDArray[np.uint8],
    ) -> AssertionResult:
        """Assert element has specific visual state.

        Args:
            expected_state: Expected state.
            screenshot: Screenshot to analyze.

        Returns:
            Assertion result.
        """
        started_at = utc_now()
        start_time = time.monotonic()

        if isinstance(expected_state, str):
            expected_state = ElementState(expected_state)

        match = await self._locator.find(screenshot)
        if match is None:
            elapsed_ms = int((time.monotonic() - start_time) * 1000)
            completed_at = utc_now()
            return AssertionResult(
                assertion_id="state_has_state",
                assertion_method="to_have_state",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message="Element not found",
                expected_value=expected_state.value,
                actual_value="not found",
                matches_found=0,
                duration_ms=elapsed_ms,
            )

        result = self._detector.detect_state(match.bounds, screenshot)

        elapsed_ms = int((time.monotonic() - start_time) * 1000)
        completed_at = utc_now()

        if result.detected_state == expected_state:
            return AssertionResult(
                assertion_id="state_has_state",
                assertion_method="to_have_state",
                status=AssertionStatus.PASSED,
                started_at=started_at,
                completed_at=completed_at,
                expected_value=expected_state.value,
                actual_value=expected_state.value,
                matches_found=1,
                duration_ms=elapsed_ms,
            )
        else:
            actual = result.detected_state.value if result.detected_state else "unknown"
            return AssertionResult(
                assertion_id="state_has_state",
                assertion_method="to_have_state",
                status=AssertionStatus.FAILED,
                started_at=started_at,
                completed_at=completed_at,
                error_message=f"Expected state '{expected_state.value}', got '{actual}'",
                expected_value=expected_state.value,
                actual_value=actual,
                matches_found=0,
                duration_ms=elapsed_ms,
            )


__all__ = [
    "ElementState",
    "StateAssertion",
    "StateDetectionResult",
    "StateDetector",
]
