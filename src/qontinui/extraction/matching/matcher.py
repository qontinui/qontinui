"""
Default implementation of StateMatcher.

Correlates static analysis results with runtime extraction to build
a complete state model with confidence scores.
"""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING

from ..models.correlated import CorrelatedState
from ..models.static import StaticAnalysisResult
from .component_matcher import ComponentMatcher
from .confidence import (
    compute_state_confidence,
    filter_weak_evidence,
)
from .state_matcher import StateVariableMatcher

if TYPE_CHECKING:
    from ..runtime.types import RuntimeExtractionSession


logger = logging.getLogger(__name__)


class DefaultStateMatcher:
    """Default implementation of state matching."""

    def __init__(self):
        """Initialize the state matcher."""
        self.component_matcher = ComponentMatcher()
        self.state_matcher = StateVariableMatcher()

    def supports_framework(self, framework) -> bool:
        """Check if this matcher supports the given framework.

        The DefaultStateMatcher is framework-agnostic and supports all frameworks.

        Args:
            framework: The framework type to check.

        Returns:
            True (this matcher supports all frameworks).
        """
        return True

    async def match(
        self,
        static: StaticAnalysisResult,
        runtime,
        threshold: float = 0.8,
    ) -> list[CorrelatedState]:
        """Match static analysis results with runtime observations (orchestrator API).

        This is the main entry point called by the orchestrator. It converts
        RuntimeExtractionResult to RuntimeExtractionSession and calls correlate().

        Args:
            static: Results from static code analysis.
            runtime: RuntimeExtractionResult from runtime extraction.
            threshold: Minimum correlation score (not used in current implementation).

        Returns:
            List of correlated states with evidence and confidence scores.
        """
        # Convert RuntimeExtractionResult to RuntimeExtractionSession
        # RuntimeExtractionResult has: elements, states, transitions, screenshots
        # RuntimeExtractionSession needs: session_id, target, storage_dir, captures
        # Create a RuntimeStateCapture from the runtime result
        from pathlib import Path

        from qontinui_schemas.common import utc_now

        from ..runtime.types import RuntimeExtractionSession, RuntimeStateCapture

        capture = RuntimeStateCapture(
            capture_id="runtime_capture_0001",
            timestamp=utc_now(),
            elements=runtime.elements if hasattr(runtime, "elements") else [],
            states=runtime.states if hasattr(runtime, "states") else [],
            screenshot_path=(
                Path(runtime.screenshots[0])
                if hasattr(runtime, "screenshots") and runtime.screenshots
                else None
            ),
            url="",
            title="",
            viewport=(1920, 1080),
            scroll_position=(0, 0),
        )

        # Create a mock session with the capture
        from ..runtime.types import ExtractionTarget as RuntimeExtractionTarget
        from ..runtime.types import RuntimeType

        session = RuntimeExtractionSession(
            session_id="correlation_session",
            target=RuntimeExtractionTarget(runtime_type=RuntimeType.WEB),
            storage_dir=Path.cwd() / ".qontinui" / "correlation",
            captures=[capture],
        )

        # Call the existing correlate method
        return self.correlate(static, session)

    def correlate(
        self, static: StaticAnalysisResult, runtime: RuntimeExtractionSession
    ) -> list[CorrelatedState]:
        """Match static analysis results with runtime observations.

        Process:
        1. Match components to DOM elements
        2. Match state variables to UI visibility
        3. Correlate conditional renders to observed states
        4. Build correlated state objects with confidence scores

        Args:
            static: Results from static code analysis.
            runtime: Results from runtime extraction.

        Returns:
            List of correlated states with evidence and confidence scores.
        """
        logger.info("Starting state correlation...")
        correlated_states: list[CorrelatedState] = []

        # Get all runtime captures
        if not runtime.captures:
            logger.warning("No runtime captures available for correlation")
            return correlated_states

        # Extract regions from first capture for matching
        first_capture = runtime.captures[0]
        all_elements = first_capture.elements
        all_states = first_capture.states

        # Match each component to runtime elements
        for component in static.components:
            logger.debug(f"Correlating component: {component.name}")

            # Find matching elements using component matcher
            # Note: regions aren't directly available, so we use states as a proxy
            evidence = self.component_matcher.match_component_to_elements(
                component,
                all_elements,
                [],  # Empty regions for now
            )

            if not evidence:
                logger.debug(f"No evidence found for component: {component.name}")
                continue

            # Filter out weak evidence
            strong_evidence = filter_weak_evidence(evidence, threshold=0.4)

            if not strong_evidence:
                continue

            # Find the most likely runtime state for this component
            self._find_best_runtime_state(component, all_states, evidence)

            # Get state variables for this component (those used by this component)
            component_state_vars = [
                sv.id
                for sv in static.state_variables
                if sv.id in component.state_variables_used
            ]

            # Get element IDs that match this component
            matched_element_ids = [
                e.id
                for e in all_elements
                if any(ev.runtime_reference == e.id for ev in evidence)
            ]

            # Create correlated state
            state_id = f"correlated_{uuid.uuid4().hex[:8]}"
            correlated = CorrelatedState(
                id=state_id,
                name=component.name,
                source_component=component.id,
                controlling_variables=component_state_vars,
                elements=matched_element_ids,
                match_evidence=strong_evidence,
                source_file=component.file_path,
                source_line=component.line_number,
            )

            # Compute confidence
            correlated.confidence = compute_state_confidence(
                correlated, strong_evidence
            )

            logger.info(
                f"Correlated state: {correlated.name} "
                f"(confidence: {correlated.confidence:.2f}, "
                f"evidence: {len(strong_evidence)} items)"
            )

            correlated_states.append(correlated)

        # Match state variables to visibility changes
        for state_var in static.state_variables:
            logger.debug(f"Analyzing state variable: {state_var.name}")

            # This would use conditional renders if we had them extracted
            # For now, we'll skip this part as ConditionalRender extraction
            # would happen during static analysis

        logger.info(f"Correlation complete: {len(correlated_states)} correlated states")
        return correlated_states

    def compute_confidence(self, state: CorrelatedState, evidence: list) -> float:
        """Compute confidence score for a state.

        Args:
            state: Correlated state to score.
            evidence: Matching evidence.

        Returns:
            Confidence score (0.0 to 1.0).
        """
        return compute_state_confidence(state, evidence)

    def _find_best_runtime_state(self, component, all_states, evidence):
        """Find the best matching runtime state for a component.

        Args:
            component: Component from static analysis.
            all_states: All runtime states.
            evidence: Matching evidence.

        Returns:
            Best matching runtime state or None.
        """
        # Get element IDs from evidence
        element_ids = {ev.runtime_reference for ev in evidence if ev.runtime_reference}

        if not element_ids:
            return None

        # Find states that contain these elements
        candidate_states = []
        for state in all_states:
            overlap = len(set(state.element_ids) & element_ids)
            if overlap > 0:
                candidate_states.append((state, overlap))

        if not candidate_states:
            return None

        # Return state with most overlapping elements
        best_state = max(candidate_states, key=lambda x: x[1])
        return best_state[0]
