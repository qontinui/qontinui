"""State detection implementation.

This module provides functionality for detecting and matching application states
from screenshots using various detection strategies.
"""

from dataclasses import dataclass
from enum import Enum


class DetectionMethod(Enum):
    """State detection methods."""

    SIGNATURE = "signature"  # Match against state signatures
    TEMPLATE = "template"  # Template matching
    FEATURE = "feature"  # Feature-based matching
    ML = "ml"  # Machine learning classification
    HYBRID = "hybrid"  # Combination of methods


@dataclass
class StateDetectionResult:
    """Result of state detection.

    Attributes:
        state_id: ID of detected state (None if no match)
        confidence: Detection confidence (0.0 to 1.0)
        matching_elements: Elements that matched the signature
        missing_elements: Required elements that were not found
        method: Detection method used
        metadata: Additional detection metadata
    """

    state_id: str | None
    confidence: float
    matching_elements: list[str]
    missing_elements: list[str] | None = None
    method: DetectionMethod = DetectionMethod.SIGNATURE
    metadata: dict | None = None

    def __repr__(self) -> str:
        """String representation of detection result."""
        return (
            f"StateDetectionResult(state={self.state_id}, "
            f"confidence={self.confidence:.3f}, method={self.method.value})"
        )


class MultiFrameValidator:
    """Validates state detection across multiple frames.

    Reduces false positives by requiring consistent detection
    across multiple consecutive frames.
    """

    def __init__(self, required_frames: int = 3):
        """Initialize multi-frame validator.

        Args:
            required_frames: Number of consecutive frames required for confirmation
        """
        self.required_frames = required_frames
        self.frame_buffer: list[StateDetectionResult] = []

    def validate(self, detection: StateDetectionResult) -> str | None:
        """Validate state detection with multi-frame confirmation.

        Args:
            detection: Current frame detection result

        Returns:
            Confirmed state ID if validation passes, None otherwise
        """
        self.frame_buffer.append(detection)

        # Keep only recent frames
        if len(self.frame_buffer) > self.required_frames:
            self.frame_buffer.pop(0)

        # Check if we have enough frames
        if len(self.frame_buffer) < self.required_frames:
            return None

        # Check if all recent frames agree
        state_ids = [d.state_id for d in self.frame_buffer]
        if len(set(state_ids)) == 1 and state_ids[0] is not None:
            return state_ids[0]

        return None

    def reset(self) -> None:
        """Reset the frame buffer."""
        self.frame_buffer.clear()
