"""The orchestrator joins what a running application shows with what its source says."""

import asyncio
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from qontinui.extraction import (
    ExtractionConfig,
    ExtractionMode,
    ExtractionOrchestrator,
    ExtractionResult,
    ExtractionTarget,
)
from qontinui.extraction.models.base import RuntimeExtractionResult
from qontinui.extraction.models.static import (
    ComponentDefinition,
    ComponentType,
    RouteDefinition,
    StateVariable,
    StaticAnalysisResult,
)
from qontinui.extraction.runtime.playwright.extractor import PlaywrightExtractor
from qontinui.extraction.static.nextjs import NextJSStaticAnalyzer

PAGES = {
    "/": "<title>Home</title><a id='home-link' href='/about'>Go</a>",
    "/about": "<title>About</title><button id='about-us'>Us</button><button id='x'>X</button>",
}


@pytest.fixture
def url() -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            page = PAGES.get(self.path)
            self.send_response(404 if page is None else 200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write((page or "").encode())

        def log_message(self, *_: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A Next.js project, whose analysis gives a page per address and what shows nowhere."""

    def component(name: str) -> ComponentDefinition:
        file = Path(f"{name}.tsx")
        return ComponentDefinition(
            f"{file}:{name}", name, file, 3, ComponentType.FUNCTION, "react"
        )

    async def analyze(*_: object) -> StaticAnalysisResult:
        about = Path("About.tsx")
        return StaticAnalysisResult(
            components=[component(name) for name in ("Home", "About", "Unseen", "default")],
            routes=[
                RouteDefinition("home", "/", Path("Home.tsx"), component="Home.tsx:Home"),
                RouteDefinition("about", "/about", about, component="About.tsx:About"),
            ],
            state_variables=[
                StateVariable("tab", "tab", about, 4, metadata={"component": "About"}),
                StateVariable("other", "other", about, 9, metadata={"component": "Other"}),
            ],
        )

    monkeypatch.setattr(NextJSStaticAnalyzer, "analyze", analyze)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    (tmp_path / "package.json").write_text('{"dependencies": {"next": "15"}}')
    return tmp_path


def _extract(
    project: Path, url: str, mode: ExtractionMode = ExtractionMode.WHITE_BOX
) -> ExtractionResult:
    target = ExtractionTarget(project_path=project, url=url)
    config = ExtractionConfig(target=target, mode=mode, correlation_threshold=0.3)
    return asyncio.run(ExtractionOrchestrator().extract(config))


def test_components_are_found_on_the_pages_that_show_them(project: Path, url: str) -> None:
    result = _extract(project, url)

    assert result.errors == []
    assert result.runtime_extraction is not None
    ids = [element.id for element in result.runtime_extraction.elements]
    assert len(ids) == len(set(ids)) == 3
    home, about = result.states
    assert (home.name, home.route_path, home.url) == ("Home", "/", f"{url}/")
    assert (about.name, about.route_path, about.url) == ("About", "/about", f"{url}/about")
    assert (about.source_file, about.line_number) == ("About.tsx", 3)
    assert (home.state_variables, about.state_variables) == ([], ["tab"])
    second = result.runtime_extraction.states[1]
    assert (about.runtime_state_id, about.screenshot_id) == (second.id, second.screenshot_id)
    assert about.visible_elements == second.element_ids[:1]
    assert about.correlation_score == about.confidence > 0.3


def test_an_application_that_shows_no_component_is_an_error(
    project: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setitem(PAGES, "/", "<title>Other</title><button id='x'>X</button>")

    result = _extract(project, url)

    assert result.states == []
    assert result.warnings == ["Low correlation score (0.00 < 0.3). Results may be unreliable."]
    assert result.errors == ["Correlation threshold not met and require_correlation=True"]


async def _raise(*_: object) -> RuntimeExtractionResult:
    raise ConnectionError("no page")


async def _only_errors(*_: object) -> RuntimeExtractionResult:
    return RuntimeExtractionResult(errors=["no page"])


@pytest.mark.parametrize("extract", [_raise, _only_errors])
@pytest.mark.parametrize("mode", [ExtractionMode.BLACK_BOX, ExtractionMode.WHITE_BOX])
def test_an_extraction_that_fails_is_no_empty_result(
    project: Path, monkeypatch: pytest.MonkeyPatch, extract: Any, mode: ExtractionMode
) -> None:
    monkeypatch.setattr(PlaywrightExtractor, "extract", extract)

    with pytest.raises(RuntimeError, match="^Runtime extraction failed: no page$"):
        _extract(project, "http://localhost:1", mode)
