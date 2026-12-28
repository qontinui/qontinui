"""
Component matcher for correlating components to DOM elements.

Matches React components from static analysis to DOM elements extracted
at runtime using multiple matching strategies.
"""

import logging
import re
from difflib import SequenceMatcher

from ..models.correlated import EvidenceType, MatchingEvidence
from ..models.runtime import ExtractedElement

logger = logging.getLogger(__name__)

# A tag name in a CSS selector, after what comes before it
TAG_NAME = re.compile(r"(^|[\s>+~])[a-zA-Z][\w-]*")


class ComponentMatcher:
    """Matches React components from static analysis to DOM elements."""

    def match_component_to_elements(
        self,
        component_name: str,
        elements: list[ExtractedElement],
    ) -> list[MatchingEvidence]:
        """Find DOM elements that correspond to a component.

        Matching strategies:
        1. data-testid attributes
        2. Class name matching
        3. ARIA label and accessible name matching
        4. Component name in selectors and element IDs

        Args:
            component_name: Name of a component from static analysis.
            elements: Extracted DOM elements.

        Returns:
            List of matching evidence items.
        """
        evidence: list[MatchingEvidence] = []

        # Strategy 1: Test ID matching
        test_id_evidence = self.match_by_test_id(component_name, elements)
        evidence.extend(test_id_evidence)

        # Strategy 2: Class name matching
        class_evidence = self.match_by_class_names(component_name, elements)
        evidence.extend(class_evidence)

        # Strategy 3: ARIA matching
        aria_evidence = self.match_by_aria(component_name, elements)
        evidence.extend(aria_evidence)

        # Strategy 4: Name matching (component name in selectors)
        name_evidence = self.match_by_name(component_name, elements)
        evidence.extend(name_evidence)

        return evidence

    def match_by_test_id(
        self, component_name: str, elements: list[ExtractedElement]
    ) -> list[MatchingEvidence]:
        """Match using data-testid attributes.

        Test IDs are the most reliable matching strategy since they're
        explicitly defined for testing purposes.

        Args:
            component_name: Name of the component to match.
            elements: Available elements.

        Returns:
            List of matching evidence.
        """
        evidence: list[MatchingEvidence] = []

        # Convert component name to common test ID patterns
        joined_name = "".join(self._words(component_name))
        test_id_patterns = [
            joined_name,
            f"{joined_name}container",
            f"{joined_name}wrapper",
        ]

        for element in elements:
            test_id = element.attributes.get("data-testid")
            if not test_id:
                continue

            # Exact match
            if "".join(self._words(test_id)) in test_id_patterns:
                evidence.append(
                    MatchingEvidence(
                        evidence_type=EvidenceType.TEST_ID_MATCH,
                        strength=1.0,
                        description=f"Exact test ID match: {test_id}",
                        static_reference=component_name,
                        runtime_reference=element.id,
                        metadata={"test_id": test_id},
                    )
                )
            # Partial match
            elif self._names(component_name, test_id):
                evidence.append(
                    MatchingEvidence(
                        evidence_type=EvidenceType.TEST_ID_MATCH,
                        strength=0.8,
                        description=f"Partial test ID match: {test_id}",
                        static_reference=component_name,
                        runtime_reference=element.id,
                        metadata={"test_id": test_id},
                    )
                )

        return evidence

    def match_by_class_names(
        self, component_name: str, elements: list[ExtractedElement]
    ) -> list[MatchingEvidence]:
        """Match using CSS class names from source.

        Class names often reflect component names, especially in
        CSS Modules or styled-components.

        Args:
            component_name: Name of the component to match.
            elements: Available elements.

        Returns:
            List of matching evidence.
        """
        evidence: list[MatchingEvidence] = []

        for element in elements:
            for class_name in element.class_names:
                if self._names(component_name, class_name):
                    evidence.append(
                        MatchingEvidence(
                            evidence_type=EvidenceType.CLASS_NAME_MATCH,
                            strength=0.7,
                            description=f"Class name contains component name: {class_name}",
                            static_reference=component_name,
                            runtime_reference=element.id,
                            metadata={"class_name": class_name},
                        )
                    )
                    break  # Only add one evidence per element

        return evidence

    def match_by_aria(
        self, component_name: str, elements: list[ExtractedElement]
    ) -> list[MatchingEvidence]:
        """Match using ARIA role/label.

        ARIA attributes provide semantic meaning and are good indicators
        of component type and identity.

        Args:
            component_name: Name of the component to match.
            elements: Available elements.

        Returns:
            List of matching evidence.
        """
        evidence: list[MatchingEvidence] = []

        component_lower = component_name.lower()

        for element in elements:
            # Match aria-label
            if element.aria_label:
                aria_lower = element.aria_label.lower()
                similarity = SequenceMatcher(None, component_lower, aria_lower).ratio()

                if similarity > 0.8:
                    evidence.append(
                        MatchingEvidence(
                            evidence_type=EvidenceType.ARIA_MATCH,
                            strength=0.8 * similarity,
                            description=f"ARIA label similar to component name: {element.aria_label}",
                            static_reference=component_name,
                            runtime_reference=element.id,
                            metadata={
                                "aria_label": element.aria_label,
                                "similarity": similarity,
                            },
                        )
                    )

            # Match accessible name, which often is the ARIA label
            if element.name and element.name != element.aria_label:
                name_lower = element.name.lower()
                similarity = SequenceMatcher(None, component_lower, name_lower).ratio()

                if similarity > 0.8:
                    evidence.append(
                        MatchingEvidence(
                            evidence_type=EvidenceType.ARIA_MATCH,
                            strength=0.7 * similarity,
                            description=f"Accessible name similar to component name: {element.name}",
                            static_reference=component_name,
                            runtime_reference=element.id,
                            metadata={
                                "accessible_name": element.name,
                                "similarity": similarity,
                            },
                        )
                    )

        return evidence

    def match_by_name(
        self, component_name: str, elements: list[ExtractedElement]
    ) -> list[MatchingEvidence]:
        """Match by component name appearing in selectors or IDs.

        Args:
            component_name: Name of the component to match.
            elements: Available elements.

        Returns:
            List of matching evidence.
        """
        evidence: list[MatchingEvidence] = []

        for element in elements:
            # Check selector, without the tag names in it
            if self._names(component_name, TAG_NAME.sub(r"\1", element.selector)):
                evidence.append(
                    MatchingEvidence(
                        evidence_type=EvidenceType.NAME_MATCH,
                        strength=0.6,
                        description=f"Component name in selector: {element.selector}",
                        static_reference=component_name,
                        runtime_reference=element.id,
                        metadata={"selector": element.selector},
                    )
                )

            # Check element ID attribute
            element_id_attr = element.attributes.get("id")
            if element_id_attr and self._names(component_name, element_id_attr):
                evidence.append(
                    MatchingEvidence(
                        evidence_type=EvidenceType.NAME_MATCH,
                        strength=0.7,
                        description=f"Component name in element ID: {element_id_attr}",
                        static_reference=component_name,
                        runtime_reference=element.id,
                        metadata={"element_id": element_id_attr},
                    )
                )

        return evidence

    @classmethod
    def _names(cls, component_name: str, text: str) -> bool:
        """
        Whether whole words of a text are the name of a component.

        `about-page`, `aboutpage` and `AboutPage_root` name AboutPage; `append` does not
        name App.
        """
        name = "".join(cls._words(component_name))
        words = cls._words(text)
        return any(
            "".join(words[start:end]) == name
            for start in range(len(words))
            for end in range(start + 1, len(words) + 1)
        )

    @staticmethod
    def _words(text: str) -> list[str]:
        """Split PascalCase, camelCase, kebab-case and snake_case into lowercase words."""
        text = re.sub("([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
        text = re.sub("([a-z0-9])([A-Z])", r"\1 \2", text)
        return re.findall("[a-z0-9]+", text.lower())
