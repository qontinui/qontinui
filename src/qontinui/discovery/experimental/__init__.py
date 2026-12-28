"""Experimental detectors that find interface elements by classical image processing.

Warning:
    Code in this module is experimental and may change or be removed without notice.
    APIs are not stable and should not be relied upon in production code.

Available Detectors:
    - HybridDetector: Combines multiple detection strategies with consensus voting
    - ConsistencyDetector: Finds elements consistent across multiple screenshots
    - EdgeBasedDetector: Edge detection using Canny algorithm
    - ContourDetector: Adaptive thresholding and contour detection
    - MSERDetector: Maximally Stable Extremal Regions detection
    - ColorClusterDetector: Color-based k-means clustering detection
    - TemplateDetector: Groups of nearby corners

Example:
    >>> from qontinui.discovery.experimental import EdgeBasedDetector
    >>> # EXPERIMENTAL - Use at your own risk, API may change
    >>> detector = EdgeBasedDetector()
    >>> results = detector.detect("screenshot.png", canny_low=50, canny_high=150)
"""

# Import base classes
from .base_detector import BaseDetector, MultiScreenshotDetector
from .color_detector import ColorClusterDetector
from .consistency_detector import ConsistencyDetector
from .contour_detector import ContourDetector
from .edge_detector import EdgeBasedDetector
from .hybrid_detector import HybridDetector
from .mser_detector import MSERDetector

# Import experimental detectors
from .template_detector import TemplateDetector

# Import type definitions
from .types import BBox, MultiScreenshotDataset, ScreenshotInfo

__all__: list[str] = [
    # Type definitions
    "BBox",
    "MultiScreenshotDataset",
    "ScreenshotInfo",
    # Base classes
    "BaseDetector",
    "MultiScreenshotDetector",
    # Experimental detectors
    "HybridDetector",
    "ConsistencyDetector",
    "EdgeBasedDetector",
    "ContourDetector",
    "MSERDetector",
    "ColorClusterDetector",
    "TemplateDetector",
]

__version__ = "0.1.0-experimental"
