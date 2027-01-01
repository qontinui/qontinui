"""
Default implementation of StateMatcher.

Correlates static analysis results with runtime extraction to build
a complete state model with confidence scores.
"""

import logging
import re
from collections.abc import Sequence
from typing import Any
from urllib.parse import unquote, urlparse

from ..models.base import (
    CorrelatedState,
    FrameworkType,
    RuntimeExtractionResult,
    StateMatcher,
    StaticAnalysisResult,
)
from ..models.correlated import EvidenceType, MatchingEvidence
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

# A first segment that stands for the locale. The middleware that reads it from the URL can
# leave it out there, so it can stand for a language code such as `en` or `pt-BR`, or for
# nothing. Only if no route fits like that, it can stand for anything.
LOCALE_SEGMENTS = {"[locale]", "[lang]", "[lng]"}
ANY_LOCALE = "/[^/]+"
LOCALE_PATTERNS = ["/[A-Za-z]{2,3}([-_][A-Za-z0-9]+)*", "", ANY_LOCALE]


def route_of(
    url: str, route_paths: list[str], base_path: str = "", locales: Sequence[str] = ()
) -> str | None:
    """
    Give the route path that a URL belongs to, or None.

    If several fit, a fixed segment goes before `[id]`, that before `[...rest]`, and
    that before `[[...rest]]`, as in Next.js. If it is open whether the URL begins with a
    locale, the route with the most fixed segments goes first.

    Args:
        url: The URL, or its path
        route_paths: The paths of the routes
        base_path: The path that the site is served under, if not the root. A URL outside
            it belongs to no route.
        locales: The locales that a URL can begin with and that no route has
    """
    path = unquote(urlparse(url).path).rstrip("/")
    if not f"{path}/".startswith(f"{base_path}/"):
        return None
    path = path[len(base_path) :]
    first = path.split("/")[1] if path else ""
    if first.lower() in {locale.lower() for locale in locales}:
        path = path[len(first) + 1 :]

    found: list[tuple[list[int], str]] = []
    for locale_pattern in LOCALE_PATTERNS:
        if found and locale_pattern == ANY_LOCALE:
            break
        fitting: list[tuple[list[int], str]] = []
        for route_path in route_paths:
            pattern = ""
            ranks = []
            segments = route_path.strip("/").split("/") if route_path != "/" else []
            for index, segment in enumerate(segments):
                _, rank, kind = next(k for k in SEGMENT_KINDS if segment.startswith(k[0]))
                if index == 0 and segment in LOCALE_SEGMENTS:
                    kind = locale_pattern
                if kind != "":
                    ranks.append(rank)
                pattern += "/" + re.escape(segment) if kind is None else kind
            if re.fullmatch(pattern, path):
                fitting.append((ranks, route_path))
        if fitting:
            found.append(min(fitting))
    return max(found, key=lambda fit: fit[0].count(0))[1] if found else None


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
        Give a state for each page that was visited, and for each other component that
        shows in the running application.

        A page was visited if a URL fits its route, which is evidence of its own. A
        component shows if its name is found in what identifies an element, such as its
        test ID or ARIA label. An anonymous component has no name to look for, so the
        state of an anonymous page is named as its route.

        The runtime state of a page is one of its route, because links to a page often
        carry its name elsewhere. For another component, it is the one that has the most of
        the elements. Only the evidence in that runtime state counts.

        Args:
            static: Results from static code analysis
            runtime: Results from runtime extraction

        Returns:
            List of correlated states, with the confidence that the evidence gives them
        """
        paths = {route["component"]: route["path"] for route in static.routes}
        # A page whose file shows no component of its own, as one that is imported
        pages = [
            {
                "id": None,
                "name": ANONYMOUS,
                "file_path": route["file"],
                "line": None,
                "path": route["path"],
            }
            for route in static.routes
            if route["component"] is None
        ]
        states_by_path: dict[str, list[Any]] = {}
        for state in runtime.states:
            path = route_of(
                state.source_url,
                [route["path"] for route in static.routes],
                static.base_path,
                static.locales,
            )
            if path is not None:
                states_by_path.setdefault(path, []).append(state)
        states: list[CorrelatedState] = []

        for component in [*static.components, *pages]:
            route_path = component.get("path") or paths.get(component["id"])
            is_anonymous = component["name"] == ANONYMOUS
            evidence = (
                []
                if is_anonymous
                else filter_weak_evidence(
                    self.component_matcher.match_component_to_elements(
                        component["name"], runtime.elements
                    ),
                    threshold=0.4,
                )
            )
            matched = {item.runtime_reference for item in evidence}
            runtime_state = self._find_best_runtime_state(
                runtime.states if route_path is None else states_by_path.get(route_path, []),
                matched,
            )
            if runtime_state is None:
                logger.debug(f"No runtime state shows component: {component['name']}")
                continue
            shown = matched.intersection(runtime_state.element_ids)
            if route_path is None and not shown:
                logger.debug(f"No evidence found for component: {component['name']}")
                continue

            evidence = [item for item in evidence if item.runtime_reference in shown]
            if route_path is not None:
                evidence.append(
                    MatchingEvidence(
                        evidence_type=EvidenceType.RUNTIME_VERIFIED,
                        strength=1.0,
                        description=f"{runtime_state.source_url} fits the route {route_path}",
                        static_reference=component["name"],
                        runtime_reference=runtime_state.id,
                    )
                )
            confidence = compute_state_confidence(evidence)
            states.append(
                CorrelatedState(
                    id=f"correlated_{len(states):04d}",
                    name=route_path if route_path and is_anonymous else component["name"],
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

    def _find_best_runtime_state(self, states: list[Any], element_ids: set[str | None]) -> Any:
        """Give the first runtime state with the most of these elements, or None."""
        return max(
            states,
            key=lambda state: len(element_ids.intersection(state.element_ids)),
            default=None,
        )
