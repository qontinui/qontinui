from collections.abc import Iterator

import pytest

from tests.real_browser import RealBrowser, real_browser


@pytest.fixture(scope="package")
def browser(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RealBrowser]:
    """One browser serves all tests, as starting and closing it is slow."""
    with real_browser(tmp_path_factory.mktemp("profile")) as browser:
        yield browser
