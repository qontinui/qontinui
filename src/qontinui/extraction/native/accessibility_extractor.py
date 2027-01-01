"""The place of an extractor for native applications, which refuses."""

from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from ..abstract_extractor import (
    AbstractExtractor,
    ExtractedElement,
    ExtractedState,
    ExtractionContext,
    ExtractionResult,
)

if TYPE_CHECKING:
    from ..extractor_config import ExtractorConfig


def _refuse() -> NoReturn:
    raise NotImplementedError(
        "Extraction from a native application is not implemented; capture its "
        "accessibility tree with qontinui.hal.implementations.accessibility"
    )


class AccessibilityExtractor(AbstractExtractor):
    """
    Extraction from native applications, which is not implemented.

    Every extraction method refuses and names the capture that works:
    ``qontinui.hal.implementations.accessibility`` reads the tree of a window with
    UI Automation on Windows and with AT-SPI on Linux.
    """

    async def extract(
        self, context: ExtractionContext, config: "ExtractorConfig"
    ) -> ExtractionResult:
        """Refuse."""
        _refuse()

    async def extract_elements(
        self, context: ExtractionContext, config: "ExtractorConfig"
    ) -> list[ExtractedElement]:
        """Refuse."""
        _refuse()

    async def extract_states(
        self,
        context: ExtractionContext,
        config: "ExtractorConfig",
        elements: list[ExtractedElement] | None = None,
    ) -> list[ExtractedState]:
        """Refuse."""
        _refuse()

    async def capture_screenshot(
        self,
        context: ExtractionContext,
        region: tuple[int, int, int, int] | None = None,
    ) -> Path:
        """Refuse."""
        _refuse()

    @classmethod
    def supports_target(cls, context: ExtractionContext) -> bool:
        """No target is supported."""
        return False

    @classmethod
    def get_name(cls) -> str:
        """Return extractor name."""
        return "accessibility"
