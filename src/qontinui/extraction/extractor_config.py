"""
Unified configuration for the multi-backend extraction architecture.

This module provides user-configurable extraction rules that work across
all extraction backends (DOM, Vision).
"""

from collections.abc import Callable
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast


class ExtractionBackend(Enum):
    """Available extraction backends."""

    DOM = "dom"  # Playwright/DOM-based
    VISION = "vision"  # Computer Vision
    HYBRID = "hybrid"  # Combine multiple backends
    AUTO = "auto"  # Auto-select best backend


class ElementFilter(Enum):
    """Element filtering strategies."""

    INTERACTIVE_ONLY = "interactive_only"  # Buttons, inputs, links
    ALL_VISIBLE = "all_visible"  # All visible elements
    BY_TYPE = "by_type"  # Filter by element type
    BY_SIZE = "by_size"  # Filter by size threshold
    CUSTOM = "custom"  # Custom filter function


class HybridStrategy(Enum):
    """Strategies for hybrid extraction."""

    PRIMARY_FALLBACK = "primary_fallback"  # Use primary, fall back on failure
    PARALLEL_MERGE = "parallel_merge"  # Run all, merge results
    VALIDATION = "validation"  # Use secondary to validate primary
    SEQUENTIAL = "sequential"  # Run in sequence, stop on first success


@dataclass
class SizeThreshold:
    """Size thresholds for element filtering."""

    min_width: int = 10
    min_height: int = 10
    max_width: int = 10000
    max_height: int = 10000

    def matches(self, width: int, height: int) -> bool:
        """Check if size is within thresholds."""
        return (
            self.min_width <= width <= self.max_width
            and self.min_height <= height <= self.max_height
        )


@dataclass
class ConfidenceThreshold:
    """Confidence thresholds for extraction."""

    element_min: float = 0.5  # Minimum confidence for elements
    state_min: float = 0.5  # Minimum confidence for states
    transition_min: float = 0.5  # Minimum confidence for transitions

    def __post_init__(self) -> None:
        """Validate thresholds are in valid range."""
        for name, value in [
            ("element_min", self.element_min),
            ("state_min", self.state_min),
            ("transition_min", self.transition_min),
        ]:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0, got {value}")


@dataclass
class VisionConfig:
    """Configuration specific to Vision extraction."""

    # Detection methods
    use_classical_cv: bool = True  # OpenCV-based detection
    use_ml_detection: bool = False  # Not implemented: VisionExtractor refuses it
    use_ocr: bool = True  # Text detection
    use_segmentation: bool = False  # Not implemented: VisionExtractor refuses it

    # Model settings
    ocr_engine: str = "easyocr"  # easyocr, tesseract, paddleocr

    # Classical CV thresholds
    edge_detection_low: int = 50
    edge_detection_high: int = 150
    contour_min_area: int = 100
    contour_approximation_epsilon: float = 0.02  # For polygon approximation

    # Text detection
    text_confidence_threshold: float = 0.6
    text_merge_threshold: int = 10  # Merge text boxes within this distance

    # Button detection
    button_aspect_ratio_min: float = 1.5
    button_aspect_ratio_max: float = 8.0
    button_width_min: int = 20
    button_width_max: int = 300
    button_height_min: int = 15
    button_height_max: int = 100

    # Performance
    max_elements: int = 1000
    downscale_factor: float = 1.0  # Downscale for performance (0.5 = half size)

    # Deduplication
    iou_threshold: float = 0.5  # IoU threshold for merging overlapping detections


@dataclass
class DOMConfig:
    """Configuration specific to DOM extraction."""

    # Browser settings
    browser: str = "chromium"  # chromium, firefox, webkit
    headless: bool = True
    viewport: tuple[int, int] = (1920, 1080)

    # Navigation
    wait_for_network_idle: bool = True
    navigation_timeout_ms: int = 30000
    stability_timeout_ms: int = 500

    # Element extraction
    include_shadow_dom: bool = True
    include_iframes: bool = True
    include_hidden: bool = False

    # Selector generation
    prefer_id: bool = True
    prefer_data_testid: bool = True
    prefer_aria_label: bool = True

    # Authentication
    cookies: dict[str, str] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)

    # Crawling (for multi-page extraction)
    max_pages: int = 100
    max_depth: int = 5
    same_origin_only: bool = True
    follow_links: bool = True


@dataclass
class HybridConfig:
    """Configuration for hybrid extraction."""

    # Strategy
    strategy: HybridStrategy = HybridStrategy.PRIMARY_FALLBACK

    # Backend order (primary first)
    backend_order: list[ExtractionBackend] = field(
        default_factory=lambda: [
            ExtractionBackend.DOM,
            ExtractionBackend.VISION,
        ]
    )

    # Merge settings (for parallel strategy)
    merge_iou_threshold: float = 0.5  # IoU threshold for deduplication
    prefer_higher_confidence: bool = True

    # Validation settings (for validation strategy)
    validation_iou_threshold: float = 0.7  # Elements must overlap this much


@dataclass
class ExtractorConfig:
    """
    Main configuration for unified extraction.

    Users can configure:
    - Which backends to use
    - Element filtering rules
    - Confidence thresholds
    - Backend-specific settings

    This configuration is shared across all extraction backends.
    """

    # Backend selection
    backend: ExtractionBackend = ExtractionBackend.AUTO
    fallback_backends: list[ExtractionBackend] = field(
        default_factory=lambda: [ExtractionBackend.VISION]
    )

    # Element filtering
    element_filter: ElementFilter = ElementFilter.INTERACTIVE_ONLY
    element_types: list[str] = field(
        default_factory=lambda: [
            "button",
            "input",
            "link",
            "select",
            "checkbox",
            "radio",
            "textarea",
        ]
    )
    size_threshold: SizeThreshold = field(default_factory=SizeThreshold)
    custom_filter: Callable[[Any], bool] | None = None  # For ElementFilter.CUSTOM

    # Confidence thresholds
    confidence: ConfidenceThreshold = field(default_factory=ConfidenceThreshold)

    # State detection
    detect_states: bool = True
    detect_transitions: bool = True
    state_detection_method: str = "semantic"  # semantic, clustering, containment

    # Screenshots
    capture_screenshots: bool = True
    screenshot_format: str = "png"
    screenshot_quality: int = 90  # For JPEG

    # Backend-specific configs
    vision: VisionConfig = field(default_factory=VisionConfig)
    dom: DOMConfig = field(default_factory=DOMConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)

    # Output
    output_dir: Path | None = None

    # Metadata
    extraction_name: str = "extraction"
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """
        Convert to dictionary for serialization, the cookies and headers of dom included.

        Raises:
            ValueError: If there is a custom_filter, which is a function.
        """
        if self.custom_filter is not None:
            raise ValueError("ExtractorConfig cannot save custom_filter, a function")
        data: dict[str, Any] = _plain(self)
        del data["custom_filter"]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExtractorConfig":
        """
        Create from what to_dict() gives. What is left out has its default.

        Raises:
            ValueError: If there is a setting that does not exist.
        """
        return cast(ExtractorConfig, _read(cls, data))

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "ExtractorConfig":
        """Load configuration from YAML file."""
        import yaml

        with open(yaml_path) as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

    def to_yaml(self, yaml_path: Path) -> None:
        """Save configuration to YAML file, the cookies and headers of dom included."""
        import yaml

        text = yaml.safe_dump(self.to_dict(), default_flow_style=False)
        yaml_path.write_text(text)


_READERS: dict[str, Callable[[Any], Any]] = {
    "backend": ExtractionBackend,
    "fallback_backends": lambda names: [ExtractionBackend(name) for name in names],
    "backend_order": lambda names: [ExtractionBackend(name) for name in names],
    "element_filter": ElementFilter,
    "strategy": HybridStrategy,
    "viewport": tuple,
    "output_dir": lambda path: Path(path) if path else None,
    "size_threshold": lambda data: _read(SizeThreshold, data),
    "confidence": lambda data: _read(ConfidenceThreshold, data),
    "vision": lambda data: _read(VisionConfig, data),
    "dom": lambda data: _read(DOMConfig, data),
    "hybrid": lambda data: _read(HybridConfig, data),
}


def _read(kind: type, data: dict[str, Any]) -> Any:
    """Create a configuration class from plain values, and refuse unknown names."""
    if not isinstance(data, dict):
        raise ValueError(f"{kind.__name__} needs its settings by name, got {data!r}")
    known = {item.name for item in fields(kind)} - {"custom_filter"}
    if unknown := sorted(data.keys() - known):
        raise ValueError(f"{kind.__name__} has no setting {', '.join(unknown)}")
    return kind(
        **{name: _READERS.get(name, lambda v: v)(value) for name, value in data.items()}
    )


def _plain(value: Any) -> Any:
    """Give a setting as JSON and YAML can hold it."""
    if is_dataclass(value):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value
