"""FindWrapper - Routes find operations to mock or real implementation.

This is the delegation layer in model-based GUI automation architecture.
It's the ONLY class that knows about mock vs real execution.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ...config.framework_settings import FrameworkSettings
from ...model.element import Pattern
from .find_options import FindOptions
from .find_result import FindResult

if TYPE_CHECKING:
    from .mock_find_implementation import MockFindImplementation
    from .real_find_implementation import RealFindImplementation

logger = logging.getLogger(__name__)


class FindWrapper:
    """Routes find operations based on execution mode.

    This wrapper is the decision point for mock vs real execution.
    Both implementations return FindResult in the same format, so
    the action layer above is completely agnostic.

    Single Responsibility: Delegate to correct implementation.
    """

    def __init__(self) -> None:
        """Initialize wrapper with lazy-loaded implementations."""
        self._mock_impl: MockFindImplementation | None = None
        self._real_impl: RealFindImplementation | None = None

    @property
    def mock_implementation(self) -> MockFindImplementation:
        """Get MockFindImplementation (lazy init)."""
        if self._mock_impl is None:
            from .mock_find_implementation import MockFindImplementation

            self._mock_impl = MockFindImplementation()
        return self._mock_impl

    @property
    def real_implementation(self) -> RealFindImplementation:
        """Get RealFindImplementation (lazy init)."""
        if self._real_impl is None:
            from .real_find_implementation import RealFindImplementation

            self._real_impl = RealFindImplementation()
        return self._real_impl

    async def find(
        self,
        patterns: list[Pattern],
        options: FindOptions,
        max_concurrent: int = 15,
    ) -> list[FindResult]:
        """Find images using appropriate implementation.

        Checks ExecutionMode and routes to mock or real. A search of options.image
        is always real.

        Args:
            patterns: List of patterns to find
            options: Find configuration
            max_concurrent: Maximum concurrent pattern searches

        Returns:
            List of FindResults (identical format from both implementations)

        Raises:
            ValueError: If max_concurrent is less than 1, or the options are for
                another number of patterns
        """
        # Checked here too so a mock run fails like a real one
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent must be at least 1, not {max_concurrent}")
        options.of_each(patterns)

        settings = FrameworkSettings.get_instance()
        is_mock = settings.core.mock

        logger.debug(
            f"FindWrapper.find: {len(patterns)} patterns, mode={'MOCK' if is_mock else 'REAL'}"
        )

        # A given image needs no screen, so there is nothing to mock
        if is_mock and options.image is None:
            results = await self.mock_implementation.execute(patterns, options)
        else:
            results = await self.real_implementation.execute(
                patterns, options, max_concurrent
            )

        found_count = sum(1 for r in results if r.found)
        logger.debug(f"FindWrapper.find: {found_count}/{len(results)} patterns found")
        return results
