"""When the AWAS extractor is used."""

from qontinui.extraction import ExtractionOrchestrator
from qontinui.extraction.runtime.awas.extractor import AwasRuntimeExtractor
from qontinui.extraction.runtime.types import ExtractionTarget, RuntimeType


def test_supports_target_with_url():
    """Whether there is a manifest is known only after connecting."""
    target = ExtractionTarget(runtime_type=RuntimeType.WEB, url="https://unknown.example.com")

    assert AwasRuntimeExtractor.supports_target(target) is True


def test_is_not_selected_automatically():
    """It cannot tell beforehand whether a site has a manifest."""
    assert AwasRuntimeExtractor not in ExtractionOrchestrator().runtime_extractors
