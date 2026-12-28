"""Qontinui Core: Model-based GUI automation with AI-enhanced perception.

Following Brobot principles with modern Python implementation.
"""

# CRITICAL: Configure logging IMMEDIATELY at import time
# When running under Rust executor, disable console logging entirely to prevent
# JSON parse errors. The executor expects all stderr/stdout to be valid JSON.
import logging
import os
import sys

# Check if running under executor (disable logging to stderr/stdout)
if os.getenv("QONTINUI_DISABLE_CONSOLE_LOGGING") == "1":
    # Disable all console output - use NullHandler
    logging.basicConfig(
        level=logging.CRITICAL + 1,  # Effectively disable all logging
        handlers=[logging.NullHandler()],
        force=True,
    )

    # CRITICAL: Also disable structlog (used for debug messages)
    # Use stdlib logging integration - since logging is disabled, structlog will be too
    import structlog

    structlog.configure(
        processors=[
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
else:
    # Normal logging to stderr for non-executor use
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
        force=True,
    )

# transformers swaps model layers for kernels from the Hugging Face Hub when it loads a model
# directly onto a GPU. That is on by default, most of them are requested by version number with
# no commit hash, and on Windows they can stop a model from loading. Off for the whole process
# unless the user set the variable: to keep kernels, set USE_HUB_KERNELS=1 before importing
# qontinui. This does not cover loaders that pass trust_remote_code=True.
os.environ.setdefault("USE_HUB_KERNELS", "0")

# Discovery System
# CRITICAL: Initialize DPI awareness BEFORE any other imports
# This ensures physical resolution capture on Windows
# Actions (Brobot-style)
# Navigation API
from . import discovery, navigation_api, registry

# NOTE: `embeddings` is not imported eagerly — it pulls sentence-transformers
# (the [ml] extra) when present. `qontinui.embeddings` attribute access still
# works via the module __getattr__ at the bottom of this file (PEP 562),
# importing on first touch.
from .actions import (
    Action,
    ActionConfig,
    ActionInterface,
    ActionResult,
    ClickOptions,
    DragOptions,
    FindOptions,
    FluentActions,
    MouseMoveOptions,
    PureActions,
    ScrollOptions,
    TypeOptions,
)

# Action Cache System
from .cache import (
    ActionCache,
    CacheEntry,
    CacheResult,
    CacheStats,
    get_action_cache,
    set_action_cache,
)

# Checkpointing System
from .checkpointing import CheckpointData, CheckpointService, CheckpointTrigger, TextRegionData
from .discovery import (
    DifferentialConsistencyDetector,
    ElementIdentifier,
    OCRNameGenerator,
    StateBuilder,
    TransitionInfo,
)

# Migration Tools
# NOTE: BrobotConverter requires AI dependencies (faiss-cpu, torch, transformers)
# Uncomment when these packages are installed in your environment
# from .migrations import BrobotConverter
# DSL Parser
from .dsl import QontinuiDSLParser

# Find System (Brobot-style)
from .find import Find, FindImage, FindResults, Match, Matches
from .find.matchers import CachedTemplateMatcher, ImageMatcher, TemplateMatcher

# Self-Healing System
from .healing import (
    ElementNotFoundError,
    HealingConfig,
    HealingContext,
    HealingRecoveryHandler,
    HealingResult,
    HealingStrategy,
    LLMMode,
    MatchNotFoundError,
    VisionHealer,
    configure_healing,
    create_healing_handler,
    enable_healing_recovery,
    get_vision_healer,
    set_vision_healer,
)

# Perception Pipeline
# NOTE: Perception modules require AI dependencies (faiss-cpu, torch, transformers)
# Uncomment when these packages are installed in your environment
# from .perception import (
#     ScreenSegmenter,
#     ObjectVectorizer,
#     ElementMatcher,
# )
# Model Elements (Brobot-style)
from .model.element import HSV, RGB, Anchor, Image, Location, Pattern, Position, Region

# Match System (Brobot-style)
from .model.match import Match as MatchObject
from .model.search_regions import SearchRegions

# State System (Brobot-style)
from .model.state import (
    Path,
    PathFinder,
    State,
    StateEnum,
    StateImage,
    StateLocation,
    StateMemory,
    StateObject,
    StateRegion,
    StateService,
    StateString,
)
from .model.state import State as BrobotState

# Transition System (Brobot-style)
from .model.transition import StateTransition, StateTransitions, TransitionType

# Navigation Reliability
from .navigation import (
    ReliabilityAwarePathFinder,
    TransitionReliability,
    create_reliability_aware_pathfinder,
    get_transition_reliability,
    set_transition_reliability,
)

# Primitives (Brobot-style)
from .primitives import (
    KeyDown,
    KeyPress,
    KeyUp,
    MouseClick,
    MouseDown,
    MouseDrag,
    MouseMove,
    MouseUp,
    MouseWheel,
    TypeText,
)
from .startup import PhysicalResolutionInitializer  # noqa: F401 - documented for user reference
from .state_management import (
    QontinuiStateManager,
    StateMachineBuilder,
    build_state_machine_from_extraction,
)
from .state_management.models import Element, StateGraph, Transition
from .state_management.traversal import StateTraversal

# Visual Validation
from .validation import ChangeType, ExpectedChange, ValidationResult, VisualDiff, VisualValidator

# Initialize DPI awareness after all imports
# NOTE: Commented out automatic initialization to prevent blocking in headless environments
# Users can manually call PhysicalResolutionInitializer.force_initialization() if needed
# PhysicalResolutionInitializer.force_initialization()

__version__ = "0.1.0"

__all__ = [
    # Navigation API
    "navigation_api",
    "registry",
    # Original State Management (from state_management)
    "QontinuiStateManager",
    "State",
    "Element",
    "Transition",
    "StateGraph",
    "StateTraversal",
    # State Machine Builders
    "StateMachineBuilder",
    "build_state_machine_from_extraction",
    # Checkpointing System
    "CheckpointService",
    "CheckpointData",
    "CheckpointTrigger",
    "TextRegionData",
    # Discovery System
    "discovery",
    "DifferentialConsistencyDetector",
    "StateBuilder",
    "ElementIdentifier",
    "OCRNameGenerator",
    "TransitionInfo",
    # Perception
    # NOTE: Perception exports require AI dependencies (faiss-cpu, torch, transformers)
    # "ScreenSegmenter",
    # "ObjectVectorizer",
    # "ElementMatcher",
    # Model Elements (Brobot-style)
    "Location",
    "Region",
    "Image",
    "Pattern",
    "RGB",
    "HSV",
    "Position",
    "Anchor",
    # Find System (Brobot-style)
    "Find",
    "FindImage",
    "Match",
    "Matches",
    "FindResults",
    # Actions (Brobot-style)
    "PureActions",
    "FluentActions",
    "ActionResult",
    "Action",
    "ActionConfig",
    "ActionInterface",
    "ClickOptions",
    "DragOptions",
    "MouseMoveOptions",
    "TypeOptions",
    "ScrollOptions",
    "FindOptions",
    # Primitives (Brobot-style)
    "MouseMove",
    "MouseClick",
    "MouseDrag",
    "MouseWheel",
    "MouseDown",
    "MouseUp",
    "KeyPress",
    "KeyDown",
    "KeyUp",
    "TypeText",
    # State System (Brobot-style)
    "BrobotState",
    "StateEnum",
    "StateImage",
    "StateObject",
    # "StateImageObject",  # REMOVED: Not imported - may be deprecated
    "StateLocation",
    "StateRegion",
    "StateString",
    "StateMemory",
    "StateService",
    "Path",
    "PathFinder",
    # Transition System (Brobot-style)
    "StateTransition",
    "StateTransitions",
    "TransitionType",
    # Match System (Brobot-style)
    "MatchObject",
    "SearchRegions",
    # Tools
    # "BrobotConverter",  # NOTE: Requires AI dependencies (faiss-cpu, torch, transformers)
    "QontinuiDSLParser",
    # Action Cache System
    "ActionCache",
    "CacheEntry",
    "CacheResult",
    "CacheStats",
    "get_action_cache",
    "set_action_cache",
    # Self-Healing System
    "HealingConfig",
    "HealingContext",
    "HealingResult",
    "HealingStrategy",
    "LLMMode",
    "VisionHealer",
    "configure_healing",
    "get_vision_healer",
    "set_vision_healer",
    # Recovery integration
    "HealingRecoveryHandler",
    "ElementNotFoundError",
    "MatchNotFoundError",
    "create_healing_handler",
    "enable_healing_recovery",
    # Navigation Reliability
    "TransitionReliability",
    "ReliabilityAwarePathFinder",
    "create_reliability_aware_pathfinder",
    "get_transition_reliability",
    "set_transition_reliability",
    # Visual Validation
    "VisualValidator",
    "ValidationResult",
    "ExpectedChange",
    "ChangeType",
    "VisualDiff",
    # Enhanced Matchers
    "ImageMatcher",
    "TemplateMatcher",
    "CachedTemplateMatcher",
]


def __getattr__(name: str):
    """Lazy submodule access (PEP 562).

    `embeddings` is not imported eagerly because it pulls sentence-transformers
    (the [ml] extra) when present; `qontinui.embeddings` still works via this
    hook, importing on first attribute access.
    """
    if name == "embeddings":
        import importlib

        return importlib.import_module(".embeddings", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
