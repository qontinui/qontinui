"""
Component Analyzer for React.

Handles component extraction and classification.
"""

from __future__ import annotations

import logging
from pathlib import Path

from qontinui.extraction.static.models import ComponentCategory, ComponentDefinition
from qontinui.extraction.static.typescript import FileParseResult

from . import components as comp_module

logger = logging.getLogger(__name__)


class ComponentAnalyzer:
    """Analyzer for extracting and classifying React components."""

    def __init__(self) -> None:
        """Initialize the component analyzer."""
        self.components: list[ComponentDefinition] = []

    def extract_components(
        self, parsed: FileParseResult, file_path: Path
    ) -> list[ComponentDefinition]:
        """
        Extract all components from a parse result.

        Args:
            parsed: What the parser found in the file
            file_path: Source file path

        Returns:
            List of ComponentDefinition objects
        """
        components = comp_module.extract_components(parsed, file_path)
        self.components.extend(components)
        return components

    def classify_components(self, source_root: Path) -> None:
        """Classify components as states (page-level) or widgets (UI elements)."""
        comp_module.classify_components(self.components, source_root)

    def get_components(self) -> list[ComponentDefinition]:
        """Get all extracted components."""
        return self.components

    def reset(self) -> None:
        """Reset the analyzer state."""
        self.components = []

    def get_stats(self) -> dict[str, int]:
        """
        Get statistics about extracted components.

        Returns:
            Dictionary with component counts by category
        """
        state_count = sum(
            1 for c in self.components if c.category == ComponentCategory.STATE
        )
        widget_count = sum(
            1 for c in self.components if c.category == ComponentCategory.WIDGET
        )

        return {
            "total": len(self.components),
            "states": state_count,
            "widgets": widget_count,
        }
