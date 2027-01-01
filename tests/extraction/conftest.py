import os
import shutil
from pathlib import Path

import pytest

import qontinui.extraction.static.typescript as typescript


@pytest.fixture(scope="session")
def parser_can_run() -> None:
    """For tests of what the JavaScript parser writes."""
    directory = Path(typescript.__file__).parent
    if shutil.which("node") and (directory / "node_modules/@babel/parser").is_dir():
        return
    message = f"needs Node.js and `npm install` in {directory}"
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)
