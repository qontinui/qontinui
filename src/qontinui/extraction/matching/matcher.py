"""
Default implementation of StateMatcher.

Correlates static analysis results with runtime extraction to build
a complete state model with confidence scores.
"""

import logging
import re
from typing import Any
from urllib.parse import unquote, urlparse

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

# How a segment of a route path begins, its rank and the pattern of what it stands for;
# a fixed segment stands for itself
SEGMENT_KINDS = [
    ("[[...", 3, "(/.+)?"),
    ("[...", 2, "/.+"),
    ("[", 1, "/[^/]+"),
    ("", 0, None),
]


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
        test ID or ARIA label. An anonymous component has no name to look for.

        The runtime state of a page component is one of its route, because links to a page
        often carry its name elsewhere. For another component, it is the one that has the
        most of the elements. Only the evidence in that runtime state counts, and a
        component without any has no state.

        Args:
            static: Results from static code analysis
            runtime: Results from runtime extraction

        Returns:
            List of correlated states, with the confidence that the evidence gives them
        """
        paths = {route["component"]: route["path"] for route in static.routes}
        states_by_path: dict[str, list[Any]] = {}
        for state in runtime.states:
            path = self._route_of(state.source_url, [route["path"] for route in static.routes])
            if path is not None:
                states_by_path.setdefault(path, []).append(state)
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
            route_path = paths.get(component["id"])
            runtime_state = self._find_best_runtime_state(
                runtime.states if route_path is None else states_by_path.get(route_path, []),
                matched,
            )
            if runtime_state is None:
                logger.debug(f"No runtime state shows component: {component['name']}")
                continue

            shown = matched.intersection(runtime_state.element_ids)
            evidence = [item for item in evidence if item.runtime_reference in shown]
            confidence = compute_state_confidence(evidence)
            states.append(
                CorrelatedState(
                    id=f"correlated_{len(states):04d}",
                    name=component["name"],
                    confidence=confidence,
                    component_name=component["name"],
                    route_path=route_path,
                    state_variables=[
                        variable["id"]
                        for variable in static.state_definitions
                        if variable["component"] == component["id"]
                    ],
                    source_file=component["file_path"],
                    line_number=component["line"],
                    runtime_state_id=runtime_state.id,
                    screenshot_id=runtime_state.screenshot_id,
                    url=runtime_state.source_url,
                    visible_elements=[e.id for e in runtime.elements if e.id in shown],
                    correlation_score=confidence,
                    metadata={"evidence": get_evidence_summary(evidence)},
                )
            )

        logger.info(f"Correlation complete: {len(states)} correlated states")
        return states

    @staticmethod
    def _route_of(url: str, route_paths: list[str]) -> str | None:
        """
        Give the route path that a URL belongs to, or None.

        If several fit, a fixed segment goes before `[id]`, that before `[...rest]`, and
        that before `[[...rest]]`, as in Next.js.
        """
        path = unquote(urlparse(url).path).rstrip("/")
        fitting: list[tuple[list[int], str]] = []
        for route_path in route_paths:
            pattern = ""
            ranks = []
            for segment in route_path.strip("/").split("/") if route_path != "/" else []:
                kind = next(kind for kind in SEGMENT_KINDS if segment.startswith(kind[0]))
                ranks.append(kind[1])
                pattern += kind[2] or "/" + re.escape(segment)
            if re.fullmatch(pattern, path):
                fitting.append((ranks, route_path))
        return min(fitting)[1] if fitting else None

    def _find_best_runtime_state(self, states: list[Any], element_ids: set[str | None]) -> Any:
        """Give the runtime state with the most of these elements, or None if none has any."""

        def overlap(state: Any) -> int:
            return len(element_ids.intersection(state.element_ids))

        best = max(states, key=overlap, default=None)
        return best if best is not None and overlap(best) else None
