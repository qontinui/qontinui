"""Region analysis implementation.

This module provides functionality for analyzing screen regions, their properties,
and spatial relationships.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

import numpy as np


class RegionType(Enum):
    """Types of screen regions."""

    NAVIGATION = "navigation"
    CONTENT = "content"
    TOOLBAR = "toolbar"
    SIDEBAR = "sidebar"
    MODAL = "modal"
    NOTIFICATION = "notification"
    FOOTER = "footer"
    UNKNOWN = "unknown"


@dataclass
class Region:
    """Represents a screen region.

    Attributes:
        bounds: Region bounding box (x, y, width, height)
        region_type: Classification of region type
        properties: Additional properties (color, density, etc.)
        stability_score: How stable the region is across frames
        element_count: Number of elements in the region
        image: Optional region image
    """

    bounds: tuple[int, int, int, int]
    region_type: RegionType = RegionType.UNKNOWN
    properties: dict | None = None
    stability_score: float = 0.0
    element_count: int = 0
    image: np.ndarray | None = None

    def __repr__(self) -> str:
        """String representation of region."""
        return (
            f"Region(type={self.region_type.value}, "
            f"bounds={self.bounds}, stability={self.stability_score:.3f})"
        )


class RegionAnalyzer(ABC):
    """Abstract base class for region analysis."""

    @abstractmethod
    def analyze(self, screenshot: np.ndarray) -> list[Region]:
        """Analyze screenshot and extract regions.

        Args:
            screenshot: Screenshot image

        Returns:
            List of detected regions
        """
        pass

    @abstractmethod
    def classify_region(self, region: Region, screenshot: np.ndarray) -> RegionType:
        """Classify a region's type.

        Args:
            region: Region to classify
            screenshot: Full screenshot for context

        Returns:
            Classification of region type
        """
        pass


class SpatialRelationshipAnalyzer:
    """Analyzes spatial relationships between regions."""

    @staticmethod
    def is_contained(region1: Region, region2: Region) -> bool:
        """Check if region1 is contained within region2.

        Args:
            region1: First region
            region2: Second region

        Returns:
            True if region1 is fully contained in region2
        """
        x1, y1, w1, h1 = region1.bounds
        x2, y2, w2, h2 = region2.bounds

        return (
            x1 >= x2 and y1 >= y2 and (x1 + w1) <= (x2 + w2) and (y1 + h1) <= (y2 + h2)
        )

    @staticmethod
    def are_adjacent(
        region1: Region, region2: Region, tolerance: int = 10
    ) -> tuple[bool, str]:
        """Check if regions are adjacent.

        Args:
            region1: First region
            region2: Second region
            tolerance: Pixel tolerance for adjacency

        Returns:
            Tuple of (is_adjacent, direction) where direction is
            'left', 'right', 'above', 'below', or 'none'
        """
        x1, y1, w1, h1 = region1.bounds
        x2, y2, w2, h2 = region2.bounds

        # Check horizontal adjacency
        if abs((x1 + w1) - x2) <= tolerance and not (y1 + h1 < y2 or y2 + h2 < y1):
            return True, "left"
        if abs(x1 - (x2 + w2)) <= tolerance and not (y1 + h1 < y2 or y2 + h2 < y1):
            return True, "right"

        # Check vertical adjacency
        if abs((y1 + h1) - y2) <= tolerance and not (x1 + w1 < x2 or x2 + w2 < x1):
            return True, "above"
        if abs(y1 - (y2 + h2)) <= tolerance and not (x1 + w1 < x2 or x2 + w2 < x1):
            return True, "below"

        return False, "none"

    @staticmethod
    def calculate_overlap(region1: Region, region2: Region) -> float:
        """Calculate overlap between two regions.

        Args:
            region1: First region
            region2: Second region

        Returns:
            Overlap ratio (0.0 to 1.0)
        """
        x1, y1, w1, h1 = region1.bounds
        x2, y2, w2, h2 = region2.bounds

        # Calculate intersection
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        union_area = w1 * h1 + w2 * h2 - intersection_area

        return intersection_area / union_area if union_area > 0 else 0.0
