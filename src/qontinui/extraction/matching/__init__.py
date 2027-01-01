"""
State matching and correlation.

This module provides functionality for correlating static analysis results
with runtime extraction to build a complete state model.

The matching process involves:
1. Component matching - correlating components to DOM elements
2. State matching - building states from the matched components

Exports:
    - ComponentMatcher: Matches components to DOM elements
    - DefaultStateMatcher: Main correlation implementation
    - Confidence scoring functions
"""

from ..models.base import StateMatcher
from .component_matcher import ComponentMatcher
from .confidence import (
                         EVIDENCE_WEIGHTS,
                         combine_evidence,
                         compute_state_confidence,
                         filter_weak_evidence,
                         get_evidence_summary,
                         get_strongest_evidence,
)
from .matcher import DefaultStateMatcher

__all__ = [
    # Base class
    "StateMatcher",
    # Matchers
    "ComponentMatcher",
    "DefaultStateMatcher",
    # Confidence functions
    "compute_state_confidence",
    "combine_evidence",
    "filter_weak_evidence",
    "get_evidence_summary",
    "get_strongest_evidence",
    "EVIDENCE_WEIGHTS",
]
