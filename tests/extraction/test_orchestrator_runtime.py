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
from qontinui.extraction.matching import ComponentMatcher, DefaultStateMatcher
from qontinui.extraction.matching.matcher import route_of
from qontinui.extraction.models.base import (
    CorrelatedState,
    FrameworkType,
    RuntimeExtractionResult,
)
from qontinui.extraction.models.base import StaticAnalysisResult as StaticAnalysis
from qontinui.extraction.models.static import (
    ComponentDefinition,
    ComponentType,
    RouteDefinition,
    StateVariable,
    StaticAnalysisResult,
)
from qontinui.extraction.runtime.base import InteractionAction, StateChange
from qontinui.extraction.runtime.playwright.extractor import PlaywrightExtractor
from qontinui.extraction.runtime.types import (
    BoundingBox,
    ElementType,
    ExtractedElement,
    ExtractedState,
    RuntimeType,
    StateType,
)
from qontinui.extraction.runtime.types import ExtractionTarget as RuntimeTarget
from qontinui.extraction.static.nextjs import NextJSStaticAnalyzer

PAGES = {
    "/": (
        "<title>Home</title><button data-testid='home'>Hello</button>"
        "<a id='nav-about' href='/about'>Go</a>"
    ),
    "/about": (
        "<title>About</title><button data-testid='about'>Us</button><button id='x'>X</button>"
    ),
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


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def _extract(
    project: Path, url: str, mode: ExtractionMode = ExtractionMode.WHITE_BOX
) -> ExtractionResult:
    target = ExtractionTarget(project_path=project, url=url)
    config = ExtractionConfig(target=target, mode=mode)
    return asyncio.run(ExtractionOrchestrator().extract(config))


def test_components_are_found_on_the_pages_that_show_them(project: Path, url: str) -> None:
    result = _extract(project, url)

    assert (result.errors, result.warnings) == ([], [])
    assert result.runtime_extraction is not None
    ids = [element.id for element in result.runtime_extraction.elements]
    assert len(ids) == len(set(ids)) == 4
    home, about = result.states
    assert (home.name, home.route_path, home.url) == ("Home", "/", f"{url}/")
    assert (about.name, about.route_path, about.url) == ("About", "/about", f"{url}/about")
    assert (about.source_file, about.line_number) == ("About.tsx", 3)
    assert (home.state_variables, about.state_variables) == ([], ["tab"])
    second = result.runtime_extraction.states[1]
    assert (about.runtime_state_id, about.screenshot_id) == (second.id, second.screenshot_id)
    assert about.visible_elements == second.element_ids[:1]
    assert about.correlation_score == about.confidence > 0.8


def test_a_page_whose_url_fits_no_route_is_named(
    project: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    # The site is served under a base path
    monkeypatch.setitem(PAGES, "/", "<button data-testid='home'>Hi</button><a href='/en/about'>")
    monkeypatch.setitem(PAGES, "/en/about", PAGES["/about"])

    result = _extract(project, url)

    assert [state.name for state in result.states] == ["Home"]
    assert result.errors == []
    assert result.warnings == ["No running page was matched to these routes: /about"]


@pytest.mark.usefixtures("parser_can_run")
def test_a_page_under_the_base_path_is_matched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setitem(PAGES, "/docs", "<button>Hi</button><a href='/docs/de/about'>Go</a>")
    monkeypatch.setitem(PAGES, "/docs/de/about", PAGES["/about"])
    page = "export default function {}() {{ return <a href='/docs' />; }}\n"
    _write(
        tmp_path,
        {
            "package.json": '{"dependencies": {"next": "15"}}',
            "next.config.mjs": (
                "const config = { basePath: '/docs', i18n: { locales: ['en', 'de'] } };\n"
                "export default config;\n"
            ),
            "pages/index.tsx": page.format("Home"),
            "pages/about.tsx": page.format("About"),
        },
    )

    result = _extract(tmp_path, f"{url}/docs")

    assert (result.errors, result.warnings) == ([], [])
    assert {(state.name, state.route_path, state.url) for state in result.states} == {
        ("Home", "/", f"{url}/docs"),
        ("About", "/about", f"{url}/docs/de/about"),
    }


@pytest.mark.usefixtures("parser_can_run")
def test_only_links_of_next_leave_the_base_path_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    page = "export default function {}() {{ return <p />; }}\n"
    _write(
        tmp_path,
        {
            "package.json": '{"dependencies": {"next": "15"}}',
            "next.config.js": "module.exports = { basePath: '/docs' };\n",
            "pages/index.tsx": (
                "import Link from 'next/link';\n"
                "export default function Home() {\n"
                "  const router = useRouter();\n"
                "  return <>\n"
                "    <Link href='/docs' />\n"
                "    <a href='/docs' />\n"
                "    <a href='/about' />\n"
                "    <a href='/docs/about' />\n"
                "    <b onClick={() => router.push('/docs')} />\n"
                "  </>;\n}\n"
            ),
            "pages/about.tsx": page.format("About"),
            "pages/docs.tsx": page.format("Docs"),
        },
    )

    result = _extract(tmp_path, url, ExtractionMode.STATIC_ONLY)

    assert result.static_analysis is not None
    flows = result.static_analysis.navigation_flows
    assert [(flow["line"], flow["type"], flow["to"]) for flow in flows] == [
        (5, "link", "/docs"),
        (6, "anchor", "/"),
        (8, "anchor", "/about"),
        (9, "handler", "/docs"),
    ]


@pytest.mark.usefixtures("parser_can_run")
def test_a_folder_named_pages_makes_no_routes_without_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setitem(
        PAGES, "/", "<button data-testid='app'>A</button><button data-testid='home'>B</button>"
    )
    _write(
        tmp_path,
        {
            "package.json": '{"dependencies": {"react": "19"}, "devDependencies": {"vite": "7"}}',
            "src/App.tsx": (
                "import Home from './pages/Home';\n"
                "export default function App() { return <main><Home /></main>; }\n"
            ),
            "src/pages/Home.tsx": "export default function Home() { return <button />; }\n",
        },
    )

    result = _extract(tmp_path, url)

    assert (result.errors, result.warnings) == ([], [])
    assert result.static_analysis is not None
    assert result.static_analysis.routes == []
    assert sorted(state.name for state in result.states) == ["App", "Home"]
    assert min(state.correlation_score for state in result.states) > 0.8


PLAIN = {
    "package.json": '{"dependencies": {"react": "19"}}',
    "src/App.tsx": "export default function App() { return <Home />; }\n",
    "src/pages/Home.tsx": (
        "export default function Home() {\n"
        "  const [tab, setTab] = useState(1);\n  return <button />;\n}\n"
    ),
    "src/pages/Start.tsx": "export default () => <p />;\n",
}


@pytest.mark.usefixtures("parser_can_run")
@pytest.mark.parametrize("mode", [ExtractionMode.STATIC_ONLY, ExtractionMode.WHITE_BOX])
def test_without_routes_the_page_components_are_the_static_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, mode: ExtractionMode
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    # Nothing on the page is named as a component, and the folders above say nothing
    monkeypatch.setitem(PAGES, "/", "<button>X</button>")
    root = tmp_path / "app" / "pages"
    _write(root, PLAIN)

    result = _extract(root, url, mode)

    home = root / "src/pages/Home.tsx"
    assert sorted((s.name, s.source_file, s.line_number, s.route_path) for s in result.states) == [
        ("Home", str(home), 1, None),
        ("Start", str(root / "src/pages/Start.tsx"), 1, None),
    ]
    [state] = [s for s in result.states if s.name == "Home"]
    assert [variable.rsplit(":", 1)[-1] for variable in state.state_variables] == ["tab"]


@pytest.mark.usefixtures("parser_can_run")
def test_an_application_without_pages_keeps_what_was_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    # Only a class names the component, which is weak evidence
    monkeypatch.setitem(PAGES, "/", "<button class='app'>X</button>")
    _write(tmp_path, {name: PLAIN[name] for name in ("package.json", "src/App.tsx")})

    static = _extract(tmp_path, url, ExtractionMode.STATIC_ONLY)
    correlated = _extract(tmp_path, url)

    assert static.states == []
    assert static.warnings == ["The source shows no pages, so there are no states"]
    assert correlated.errors == ["Correlation threshold not met and require_correlation=True"]
    assert [state.name for state in correlated.states] == ["App"]


def test_without_a_visited_page_the_components_count(
    project: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setitem(PAGES, "/shop", "<button data-testid='unseen'>X</button>")

    result = _extract(project, f"{url}/shop")

    assert result.errors == []
    assert result.warnings == ["No running page was matched to these routes: /, /about"]
    [part] = result.states
    assert (part.name, part.route_path) == ("Unseen", None)


def test_without_correlation_the_static_states_stay_beside_the_error(
    project: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setitem(PAGES, "/shop", "<title>Other</title><button>X</button>")

    result = _extract(project, f"{url}/shop")

    assert [(s.name, s.correlation_method) for s in result.states] == [
        ("/", "static_only"),
        ("/about", "static_only"),
    ]
    routes, warning = result.warnings
    assert routes == "No running page was matched to these routes: /, /about"
    assert warning.startswith("Low correlation score (0.00")
    assert result.errors == ["Correlation threshold not met and require_correlation=True"]


def test_what_a_page_shows_does_not_lower_the_score_of_the_pages(
    project: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    # Only classes name the page and a component on it
    monkeypatch.setitem(
        PAGES, "/", "<button class='home'>X</button><button class='unseen'>Y</button>"
    )

    result = _extract(project, url)

    assert result.errors == []
    assert result.warnings == ["No running page was matched to these routes: /about"]
    home, part = result.states
    assert (home.name, home.route_path, part.name, part.route_path) == ("Home", "/", "Unseen", None)
    assert part.correlation_score < 0.8 < home.correlation_score


@pytest.mark.usefixtures("parser_can_run")
@pytest.mark.parametrize("mode", [ExtractionMode.STATIC_ONLY, ExtractionMode.WHITE_BOX])
def test_static_transitions_name_existing_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, mode: ExtractionMode
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    files = {
        "package.json": '{"dependencies": {"next": "15"}}',
        "app/page.tsx": (
            "import Link from 'next/link';\n"
            "export default function Home() { return <Link href='/about?tab=1' />; }\n"
        ),
        "app/about/page.tsx": (
            "export default function About() {\n"
            "  const router = useRouter();\n"
            "  return <button onClick={() => router.push('/')} />;\n}\n"
        ),
        # Several pages can show a component, and nothing shows the page at /gone
        "app/Menu.tsx": "export const Menu = () => <><a href='/about' /><a href='/gone' /></>;\n",
    }
    _write(tmp_path, files)

    result = _extract(tmp_path, url, mode)

    assert result.errors == []
    pages = {state.id: state.route_path for state in result.states}
    found = [
        (pages.get(t.from_state_id, t.from_state_id), pages[t.to_state_id], t.trigger_type)
        for t in result.transitions
    ]
    assert sorted(found) == [
        ("", "/about", "navigation"),
        ("/", "/about", "navigation"),
        ("/about", "/", "click"),
    ]


def _element(number: int, selector: str = "button", **more: Any) -> ExtractedElement:
    box = BoundingBox(0, 0, 10, 10)
    return ExtractedElement(f"e{number}", box, ElementType.BUTTON, selector, **more)


def _match(
    routes: list[dict[str, str]],
    elements: list[ExtractedElement],
    states: list[ExtractedState],
) -> list[CorrelatedState]:
    static = StaticAnalysis(
        FrameworkType.REACT,
        components=[{"id": "item", "name": "Item", "file_path": "Item.tsx", "line": 1}],
        routes=routes,
    )
    runtime = RuntimeExtractionResult(elements=elements, states=states)
    return asyncio.run(DefaultStateMatcher().match(static, runtime))


def _state(number: int, url: str, elements: list[str]) -> ExtractedState:
    box = BoundingBox(0, 0, 10, 10)
    return ExtractedState(
        f"s{number}", "Page", box, StateType.PAGE, elements, f"shot{number}", source_url=url
    )


@pytest.mark.parametrize(
    ("route", "state"),
    [
        ("/about", "s2"),
        ("/users/[id]", "s3"),
        ("/docs/[...rest]", "s4"),
        ("/docs/[[...rest]]", "s4"),
        # /about has a route of its own, so it is no page of this one
        ("/[slug]", "s5"),
        # No page of it was visited
        ("/gone", None),
        (None, "s1"),
    ],
)
def test_a_page_component_is_on_the_page_of_its_route(
    route: str | None, state: str | None
) -> None:
    routes = [{"path": "/", "component": "home"}, {"path": "/about", "component": "other"}]
    if route:
        routes.insert(0, {"path": route, "component": "item"})
    urls = ["", "/about/?a=1#b", "/users/7", "/docs/a/b", "/imprint"]
    # The first page has the name twice, the others once
    elements = [_element(n, "#nav-item") for n in range(6)]
    states = [
        _state(n, f"http://a{path}", [f"e{n}"] + ["e0"] * (n == 1))
        for n, path in enumerate(urls, start=1)
    ]

    found = _match(routes, elements, states)

    if state is None:
        assert found == []
        return
    [item] = found
    assert (item.runtime_state_id, item.route_path) == (state, route)
    assert item.screenshot_id == f"shot{state[1:]}"
    assert item.visible_elements == (["e0", "e1"] if state == "s1" else [f"e{state[1:]}"])


def test_only_the_evidence_on_the_page_counts() -> None:
    routes = [{"path": "/", "component": "home"}, {"path": "/item", "component": "item"}]
    link = _element(1, attributes={"data-testid": "item"})
    states = [_state(1, "http://a/", ["e1"]), _state(2, "http://a/item", ["e2"])]

    # Only a link on another page has the name of the item, so its page has just its URL
    [visited] = _match(routes, [link, _element(2)], states)
    assert (visited.runtime_state_id, visited.visible_elements) == ("s2", [])
    assert visited.metadata["evidence"] == {"runtime_verified": 1}

    [item] = _match(routes, [link, _element(2, class_names=["item"])], states)
    [alone] = _match(routes, [_element(2, class_names=["item"])], states)
    assert item.visible_elements == ["e2"]
    assert item.confidence == item.correlation_score == alone.confidence > 0.8
    assert item.metadata["evidence"] == alone.metadata["evidence"]
    assert item.metadata["evidence"] == {"class_name_match": 1, "runtime_verified": 1}


def test_an_anonymous_page_has_the_name_of_its_route() -> None:
    routes: list[dict[str, Any]] = [
        {"path": "/", "component": "home"},
        # Its file exports what it imports
        {"path": "/about", "component": None, "file": "about/page.tsx"},
    ]
    static = StaticAnalysis(
        FrameworkType.REACT,
        components=[{"id": "home", "name": "default", "file_path": "page.tsx", "line": 1}],
        routes=routes,
    )
    runtime = RuntimeExtractionResult(
        states=[_state(1, "http://a/", []), _state(2, "http://a/about", [])]
    )

    home, about = asyncio.run(DefaultStateMatcher().match(static, runtime))

    assert (home.name, home.source_file, home.runtime_state_id) == ("/", "page.tsx", "s1")
    assert (about.name, about.source_file, about.runtime_state_id) == (
        "/about",
        "about/page.tsx",
        "s2",
    )


@pytest.mark.parametrize(
    ("path", "route"),
    [
        ("/docs", "/"),
        ("/docs/about", "/about"),
        ("/docs/docs", "/docs"),
        ("/docs/pt-br/about", "/about"),
        ("/docs/EN", "/"),
        ("/docsabout", None),
        ("/about", None),
        ("/", None),
        ("/docs/de/about", None),
    ],
)
def test_the_route_under_a_base_path_and_a_locale(path: str, route: str | None) -> None:
    routes = ["/", "/about", "/docs"]
    assert route_of(f"http://a{path}", routes, "/docs", ["en", "pt-BR"]) == route


@pytest.mark.parametrize(
    ("path", "route"),
    [
        ("/", "/[locale]"),
        ("/en", "/[locale]"),
        ("/about", "/[locale]/about"),
        ("/pt-BR/about", "/[locale]/about"),
        ("/news/7", "/[locale]/news/[id]"),
        ("/fil/about", "/[locale]/about"),
        ("/imprint", "/imprint"),
    ],
)
def test_the_locale_of_a_route_can_be_missing_in_the_url(path: str, route: str) -> None:
    routes = ["/[locale]", "/[locale]/about", "/[locale]/news/[id]", "/imprint"]
    assert route_of(f"http://a{path}", routes) == route


@pytest.mark.parametrize(
    ("path", "route"),
    [
        ("/go", "/[locale]/go"),
        ("/fil", "/[locale]"),
        ("/fil/about", "/[locale]/about"),
        ("/en/go", "/[locale]/go"),
        ("/en/a/b", "/[locale]/[user]/[tab]"),
        ("/terms", "/[locale]/[slug]"),
        ("/john/settings", "/[locale]/[user]/[tab]"),
        ("/xx-1/john/settings/more", "/[locale]/[...rest]"),
        ("/english/a/b/c", "/[locale]/[...rest]"),
    ],
)
def test_the_route_with_the_most_fixed_segments_goes_first(path: str, route: str) -> None:
    routes = [
        "/[locale]",
        "/[locale]/go",
        "/[locale]/about",
        "/[locale]/settings",
        "/[locale]/[slug]",
        "/[locale]/[user]/[tab]",
        "/[locale]/[...rest]",
    ]
    assert route_of(f"http://a{path}", routes) == route


@pytest.mark.parametrize(
    ("name", "element", "shows"),
    [
        ("App", {"selector": "a.append"}, False),
        ("App", {"class_names": ["wrapper"]}, False),
        ("App", {"attributes": {"id": "map-pane"}}, False),
        ("App", {"attributes": {"data-testid": "wrapper"}}, False),
        ("Button", {"selector": "button"}, False),
        ("Button", {"selector": "div > button.primary"}, False),
        ("Button", {"selector": "button.primary-button"}, True),
        ("AboutPage", {"selector": "#about-page"}, True),
        ("AboutPage", {"class_names": ["AboutPage_root__x1"]}, True),
        ("AboutPage", {"attributes": {"id": "main-aboutpage"}}, True),
        ("AboutPage", {"attributes": {"data-testid": "about-page"}}, True),
        ("AboutPage", {"name": "About page"}, True),
    ],
)
def test_a_name_is_found_as_whole_words(name: str, element: dict[str, Any], shows: bool) -> None:
    found = ComponentMatcher().match_component_to_elements(name, [_element(1, **element)])
    assert bool(found) is shows


def test_elements_carry_what_names_them(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        PAGES,
        "/",
        "<button id='a' data-testid='save' class='x md:y z'>Save it</button>"
        "<label for='b'>Your name</label><input id='b'>"
        "<h1 id='t'>Title</h1><a href='#' aria-labelledby='t' aria-label='No'>More</a>"
        "<input type='submit' value='Send'><input placeholder='Search'>",
    )

    async def extract() -> list[ExtractedElement]:
        extractor = PlaywrightExtractor()
        await extractor.connect(RuntimeTarget(RuntimeType.WEB, url=url))
        try:
            return await extractor.extract_elements()
        finally:
            await extractor.disconnect()

    button, *others = asyncio.run(extract())
    assert button.attributes == {"id": "a", "data-testid": "save"}
    assert (button.name, button.class_names) == ("Save it", ["x", "md:y", "z"])
    assert [e.name for e in others] == ["Your name", "Your name", "Title", "Send", "Search"]


@pytest.mark.parametrize(
    ("others", "script", "appeared", "disappeared"),
    [
        (["A", "B"], "this.innerText = 'Confirm'", ["elem_000010"], ["elem_000007"]),
        (["A", "B"], "this.remove()", [], ["elem_000007"]),
        # Of two equal buttons, the last one counts as gone
        (["Delete", "B"], "this.remove()", [], ["elem_000008"]),
    ],
)
def test_an_interaction_reports_only_what_changed(
    url: str,
    monkeypatch: pytest.MonkeyPatch,
    others: list[str],
    script: str,
    appeared: list[str],
    disappeared: list[str],
) -> None:
    page = f'<button onclick="{script}">Delete</button>'
    page += "".join(f"<button>{name}</button>" for name in others)
    monkeypatch.setitem(PAGES, "/", page)

    async def interact() -> list[StateChange]:
        extractor = PlaywrightExtractor()
        await extractor.connect(RuntimeTarget(RuntimeType.WEB, url=url))
        try:
            return [
                await extractor.simulate_interaction(InteractionAction("scroll")),
                await extractor.simulate_interaction(
                    InteractionAction("click", target_selector="button")
                ),
            ]
        finally:
            await extractor.disconnect()

    scroll, click = asyncio.run(interact())
    assert (scroll.appeared_elements, scroll.disappeared_elements) == ([], [])
    assert (scroll.appeared_states, scroll.disappeared_states) == ([], [])
    assert (click.appeared_elements, click.disappeared_elements) == (appeared, disappeared)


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
