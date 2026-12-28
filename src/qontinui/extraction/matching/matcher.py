"""
Default implementation of StateMatcher.

Correlates static analysis results with runtime extraction to build
a complete state model with confidence scores.
"""

import logging
from typing import Any

from ..models.base import (
    CorrelatedState,
    FrameworkType,
    RuntimeExtractionResult,
    StateMatcher,
    StaticAnalysisResult,
)
from .component_matcher import ComponentMatcher
from .confidence import (
    compute_state_confidence,
    filter_weak_evidence,
    get_evidence_summary,
)

logger = logging.getLogger(__name__)

# What the parser calls a component without a name of its own
ANONYMOUS = "default"


class DefaultStateMatcher(StateMatcher):
    """Finds the components of the source code among the elements of the running application."""

    def __init__(self) -> None:
        """Initialize the state matcher."""
        self.component_matcher = ComponentMatcher()

    def supports_framework(self, framework: FrameworkType) -> bool:
        """Check if this matcher supports the given framework. It supports all of them."""
        return True

    async def match(
        self,
        static: StaticAnalysisResult,
        runtime: RuntimeExtractionResult,
    ) -> list[CorrelatedState]:
        """
        Give a state for each component that shows in the running application.

        A component shows if its name is found in what identifies an element, such as its
        selector or ARIA label. An anonymous component has no name to look for.

        Args:
            static: Results from static code analysis
            runtime: Results from runtime extraction

        Returns:
            List of correlated states, with the confidence that the evidence gives them
        """
        paths = {route["component"]: route["path"] for route in static.routes}
        states: list[CorrelatedState] = []

        for component in static.components:
            if component["name"] == ANONYMOUS:
                continue
            evidence = filter_weak_evidence(
                self.component_matcher.match_component_to_elements(
                    component["name"], runtime.elements
                ),
                threshold=0.4,
            )
            if not evidence:
                logger.debug(f"No evidence found for component: {component['name']}")
                continue

            matched = {item.runtime_reference for item in evidence}
            runtime_state = self._find_best_runtime_state(runtime.states, matched)
            confidence = compute_state_confidence(evidence)
            states.append(
                CorrelatedState(
                    id=f"correlated_{len(states):04d}",
                    name=component["name"],
                    confidence=confidence,
                    component_name=component["name"],
                    route_path=paths.get(component["id"]),
                    state_variables=[
                        variable["id"]
                        for variable in static.state_definitions
                        if variable["component"] == component["id"]
                    ],
                    source_file=component["file_path"],
                    line_number=component["line"],
                    runtime_state_id=runtime_state.id if runtime_state else None,
                    screenshot_id=runtime_state.screenshot_id if runtime_state else None,
                    url=runtime_state.source_url if runtime_state else None,
                    visible_elements=[e.id for e in runtime.elements if e.id in matched],
                    correlation_score=confidence,
                    metadata={"evidence": get_evidence_summary(evidence)},
                )
            )

        logger.info(f"Correlation complete: {len(states)} correlated states")
        return states

    def _find_best_runtime_state(self, states: list[Any], element_ids: set[str | None]) -> Any:
        """Give the runtime state with the most of these elements, or None if none has any."""

        def overlap(state: Any) -> int:
            return len(element_ids.intersection(state.element_ids))

        best = max(states, key=overlap, default=None)
        return best if best is not None and overlap(best) else None
