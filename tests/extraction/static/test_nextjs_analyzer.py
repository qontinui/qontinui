"""The Next.js analyzer reports what small Next.js projects declare."""

import asyncio
import os
import shutil
from pathlib import Path

import pytest

import qontinui.extraction.static.typescript as typescript
from qontinui.extraction import (
    ExtractionConfig,
    ExtractionMode,
    ExtractionOrchestrator,
    ExtractionTarget,
)
from qontinui.extraction.config import StaticConfig
from qontinui.extraction.models.static import (
    APICallDefinition,
    APICallType,
    ComponentType,
    StateScope,
    StateVariable,
    StaticAnalysisResult,
)
from qontinui.extraction.static.nextjs import NextJSStaticAnalyzer

PARSER_DIR = Path(typescript.__file__).parent


@pytest.fixture(scope="module", autouse=True)
def _parser_can_run() -> None:
    if shutil.which("node") and (PARSER_DIR / "node_modules/@babel/parser").is_dir():
        return
    message = f"needs Node.js and `npm install` in {PARSER_DIR}"
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)


def _write(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _analyze(root: Path, files: dict[str, str], **settings: bool) -> StaticAnalysisResult:
    config = StaticConfig(source_root=_write(root, files), **settings)
    return asyncio.run(NextJSStaticAnalyzer().analyze(config))


def _actions(result: StaticAnalysisResult) -> list[APICallDefinition]:
    return [c for c in result.api_calls if c.call_type == APICallType.SERVER_ACTION]


def _hook(result: StaticAnalysisResult, hook: str) -> list[StateVariable]:
    return [v for v in result.state_variables if v.source_name == hook]


APP = {
    "app/layout.tsx": (
        "export default function RootLayout({ children }) {\n"
        "  return <html><body>{children}</body></html>;\n}\n"
    ),
    "app/page.tsx": (
        "import Link from 'next/link';\n"
        "export default function Home() {\n"
        "  return <Link href='/about'>About</Link>;\n}\n"
    ),
    "app/(marketing)/about/page.tsx": "export default () => <h1>About</h1>;\n",
    "app/users/[id]/page.tsx": (
        "'use client';\n"
        "export default function UserPage() { return <UserCard />; }\n"
        "function UserCard() { return <p>user</p>; }\n"
    ),
    "app/docs/[[...slug]]/page.tsx": (
        "export default async function Docs({ params }) { return <main />; }\n"
    ),
    "app/docs/loading.tsx": "export default function Loading() { return <p>…</p>; }\n",
    "app/_drafts/page.tsx": "export default function Draft() { return <p />; }\n",
    "app/api/users/route.ts": "export async function GET() { return Response.json([]); }\n",
}


def test_app_router_routes(tmp_path: Path) -> None:
    result = _analyze(tmp_path, APP)

    assert sorted((r.path, r.metadata["special_file"], r.is_page) for r in result.routes) == [
        ("/", "layout", False),
        ("/", "page", True),
        ("/about", "page", True),
        ("/docs", "loading", False),
        ("/docs/[[...slug]]", "page", True),
        ("/users/[id]", "page", True),
    ]
    pages = {r.path: r for r in result.routes if r.is_page}
    assert pages["/users/[id]"].component == f"{tmp_path / 'app/users/[id]/page.tsx'}:UserPage"
    assert [(p.name, p.catch_all, p.optional) for p in pages["/users/[id]"].params] == [
        ("id", False, False)
    ]
    assert [(p.name, p.catch_all, p.optional) for p in pages["/docs/[[...slug]]"].params] == [
        ("slug", True, True)
    ]
    assert pages["/users/[id]"].metadata["is_server_component"] is False
    assert pages["/"].metadata["is_server_component"] is True


def test_app_router_components(tmp_path: Path) -> None:
    result = _analyze(tmp_path, APP)

    by_type = {
        kind: sorted(c.name for c in result.components if c.component_type == kind)
        for kind in (ComponentType.SERVER, ComponentType.FUNCTION)
    }
    assert by_type[ComponentType.SERVER] == [
        "Docs",
        "Draft",
        "Home",
        "Loading",
        "RootLayout",
        "default",
    ]
    assert {"UserCard", "UserPage"} <= set(by_type[ComponentType.FUNCTION])

    home = next(c for c in result.components if c.name == "Home")
    assert (home.line_number, home.route_path, home.child_components) == (2, "/", ["Link"])
    assert home.metadata["is_default_export"] is True


def test_only_pages_become_state_hints(tmp_path: Path) -> None:
    result = _analyze(tmp_path, APP)

    assert sorted(h.route_path or "" for h in result.state_hints) == [
        "/",
        "/about",
        "/docs/[[...slug]]",
        "/users/[id]",
    ]


def test_server_actions_of_a_file_with_the_directive(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        {
            "app/page.tsx": "export default function Home() { return <p />; }\n",
            "lib/actions.ts": (
                "'use server';\n"
                "export type Todo = { id: string };\n"
                "export async function addTodo(state, { title, done = false }) {\n"
                "  await fetch(`https://api.test/todos`, { method: 'post' });\n"
                "}\n"
                "const removeTodo = async (id: string) => { await axios.delete(url(id)); };\n"
                "export { removeTodo as dropTodo };\n"
                "export const guarded = withUser(async () => {});\n"
                "export { login } from './auth';\n"
                "async function helper() {}\n"
            ),
        },
    )

    actions = {a.metadata["name"]: a for a in _actions(result)}
    assert list(actions) == ["addTodo", "dropTodo", "guarded", "login"]
    assert {a.method for a in actions.values()} == {"POST"}

    add = actions["addTodo"]
    assert (add.file_path, add.line_number) == (tmp_path / "lib/actions.ts", 3)
    assert add.metadata["is_async"] is True
    assert add.metadata["parameters"] == ["state", "{title, done}"]
    assert add.metadata["requests"] == [
        {"caller": "fetch", "method": "POST", "url": "https://api.test/todos", "line": 4}
    ]
    assert actions["dropTodo"].line_number == 6
    assert actions["dropTodo"].metadata["requests"] == [
        {"caller": "axios", "method": "DELETE", "url": "url(id)", "line": 6}
    ]
    # What the file does not show is None, not empty
    assert actions["guarded"].metadata["requests"] is None
    assert actions["login"].metadata["requests"] is None
    assert actions["login"].metadata["source"] == "./auth"


def test_inline_server_actions(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        {
            "app/page.tsx": (
                "export default function Home() {\n"
                "  async function save(data: FormData) {\n"
                "    'use server';\n"
                "  }\n"
                "  function onClick() {}\n"
                "  return <><form action={save} />\n"
                "    <form action={async () => { 'use server'; }} /></>;\n"
                "}\n"
            ),
        },
    )

    assert [(a.metadata["name"], a.line_number) for a in _actions(result)] == [
        ("save", 2),
        (None, 7),
    ]


def test_a_star_export_of_server_actions_is_not_supported(tmp_path: Path) -> None:
    files = {
        "app/page.tsx": "export default function Home() { return <p />; }\n",
        "app/actions.ts": "'use server';\nexport * from './more';\n",
    }

    with pytest.raises(NotImplementedError, match=r"actions\.ts:2: `export \* from './more'`"):
        _analyze(tmp_path, files)


PAGES = {
    "src/pages/_app.tsx": "export default function App() { return <p />; }\n",
    "src/pages/index.tsx": (
        "export default function Home({ items }) { return <ul />; }\n"
        "export async function getServerSideProps({ query }) {\n"
        "  const reply = await fetch('https://api.test/items', { headers });\n"
        "  const save = () => { return { props: { inner: 1 } }; };\n"
        "  if (!reply.ok) return { notFound: true };\n"
        "  return { props: { items: await reply.json(), page: 1, ...extra } };\n"
        "}\n"
    ),
    "src/pages/[org]/posts/[...slug].tsx": (
        "const Post = () => <article />;\n"
        "export default Post;\n"
        "export const getStaticProps = (async () => ({ props: { post: 1 } })) satisfies T;\n"
        "export const getStaticPaths = async () => ({ paths: [], fallback: true });\n"
    ),
    "src/pages/about.tsx": (
        "export default function About() { return <p />; }\n"
        "export { getServerSideProps } from '../lib/session';\n"
    ),
    "src/pages/api/users/[id].ts": "export default function handler(req, res) {}\n",
}


def test_pages_router_routes(tmp_path: Path) -> None:
    result = _analyze(tmp_path, PAGES)

    assert [(r.path, r.route_type.value, [p.name for p in r.params]) for r in result.routes] == [
        ("/[org]/posts/[...slug]", "page", ["org", "slug"]),
        ("/about", "page", []),
        ("/api/users/[id]", "api", ["id"]),
        ("/", "page", []),
    ]
    post = result.routes[0]
    assert post.component == f"{tmp_path / 'src/pages/[org]/posts/[...slug].tsx'}:Post"


def test_pages_router_data_functions(tmp_path: Path) -> None:
    result = _analyze(tmp_path, PAGES)

    calls = {
        (c.metadata["name"], c.endpoint): c
        for c in result.api_calls
        if c.call_type == APICallType.PAGE_DATA
    }
    assert set(calls) == {
        ("getServerSideProps", "/"),
        ("getServerSideProps", "/about"),
        ("getStaticProps", "/[org]/posts/[...slug]"),
    }
    home = calls["getServerSideProps", "/"]
    assert home.line_number == 2
    assert home.metadata["runs_at"] == "request"
    assert home.metadata["requests"] == [
        {"caller": "fetch", "method": "GET", "url": "https://api.test/items", "line": 3}
    ]
    assert home.metadata["returned_props"] == ["items", "page", "...extra"]

    static = calls["getStaticProps", "/[org]/posts/[...slug]"]
    assert static.metadata["runs_at"] == "build"
    assert static.metadata["returned_props"] == ["post"]

    about = calls["getServerSideProps", "/about"]
    assert about.metadata["source"] == "../lib/session"
    assert about.metadata["returned_props"] is None


def test_api_routes_can_be_left_out(tmp_path: Path) -> None:
    result = _analyze(tmp_path, PAGES, analyze_api_routes=False)

    assert [r.path for r in result.routes] == ["/[org]/posts/[...slug]", "/about", "/"]


def test_both_routers_side_by_side(tmp_path: Path) -> None:
    page = "export default function Page() { return <p />; }\n"
    result = _analyze(tmp_path, {"app/new/page.jsx": page, "pages/old.jsx": page})

    assert [(r.path, r.metadata["router"]) for r in result.routes] == [
        ("/new", "app"),
        ("/old", "pages"),
    ]


def test_app_router_hooks(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        {
            "app/page.tsx": (
                "'use client';\n"
                "import { useParams, usePathname, useSearchParams as useQuery,"
                " useRouter } from 'next/navigation';\n"
                "export default function Search() {\n"
                "  const query = useQuery()!;\n"
                "  const pathname = usePathname();\n"
                "  const { id, tab: active } = useParams<{ id: string }>();\n"
                "  const router = useRouter();\n"
                "  if (query.has('page')) router.push('/');\n"
                "  return <p>{query.get('q')}{query.get('q')}{query.toString()}</p>;\n"
                "}\n"
            ),
        },
    )

    [query] = _hook(result, "useSearchParams")
    assert (query.name, query.line_number, query.scope) == ("query", 4, StateScope.ROUTE)
    assert query.metadata["component"] == "Search"
    assert query.metadata["keys"] == ["page", "q"]
    assert [(v.name, v.value_type) for v in _hook(result, "usePathname")] == [
        ("pathname", "string")
    ]
    assert [(v.name, v.metadata["property"]) for v in _hook(result, "useParams")] == [
        ("id", "id"),
        ("active", "tab"),
    ]
    # The router of next/navigation holds no state
    assert _hook(result, "useRouter") == []


def test_pages_router_hook(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        {
            "pages/index.tsx": (
                "import { useRouter } from 'next/router';\n"
                "export default function Home() {\n"
                "  const router = useRouter();\n"
                "  const { query } = router;\n"
                "  if (!router.isReady) return null;\n"
                "  return <p>{router.pathname}{router.pathname}</p>;\n"
                "}\n"
            ),
        },
    )

    [router] = _hook(result, "useRouter")
    assert router.name == "router"
    assert router.metadata["members"] == ["query", "isReady", "pathname"]


def test_hooks_of_other_libraries_do_not_count(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        {
            "app/page.tsx": (
                "import { useParams } from 'react-router-dom';\n"
                "function usePathname() { return ''; }\n"
                "export default function Home() {\n"
                "  const params = useParams();\n"
                "  const pathname = usePathname();\n"
                "  return <p />;\n"
                "}\n"
            ),
        },
    )

    assert result.state_variables == []


def test_a_file_with_a_syntax_error_is_named(tmp_path: Path) -> None:
    result = _analyze(tmp_path, {**APP, "app/broken/page.tsx": "export default function ("})

    [warning] = result.warnings
    assert warning.startswith(f"{tmp_path / 'app/broken/page.tsx'} was not parsed: ")
    broken = next(r for r in result.routes if r.path == "/broken")
    assert broken.metadata["is_server_component"] is None


def test_a_parser_that_cannot_run_is_an_error(tmp_path: Path) -> None:
    _write(tmp_path, APP)
    analyzer = NextJSStaticAnalyzer()
    analyzer.parser = typescript.TypeScriptParser(node_path="no-such-node")

    with pytest.raises(OSError):
        asyncio.run(analyzer.analyze(StaticConfig(source_root=tmp_path)))


def test_the_orchestrator_gives_a_state_per_page(tmp_path: Path) -> None:
    _write(tmp_path, {**APP, "package.json": '{"dependencies": {"next": "15"}}'})
    config = ExtractionConfig(
        target=ExtractionTarget(project_path=tmp_path), mode=ExtractionMode.STATIC_ONLY
    )

    result = asyncio.run(ExtractionOrchestrator().extract(config))

    assert result.errors == []
    assert sorted((s.route_path or "", s.component_name) for s in result.states) == [
        ("/", "Home"),
        ("/about", "default"),
        ("/docs/[[...slug]]", "Docs"),
        ("/users/[id]", "UserPage"),
    ]
