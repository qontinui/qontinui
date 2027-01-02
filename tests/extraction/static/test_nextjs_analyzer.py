"""The Next.js analyzer reports what small Next.js projects declare."""

import asyncio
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
from qontinui.extraction.hybrid.base import HybridExtractionConfig, HybridExtractionResult
from qontinui.extraction.hybrid.nextjs import NextJSExtractor
from qontinui.extraction.hybrid.tauri_typescript import TauriTypeScriptExtractor
from qontinui.extraction.models.static import (
    APICallDefinition,
    APICallType,
    ComponentDefinition,
    ComponentType,
    RouteDefinition,
    StateScope,
    StateVariable,
    StaticAnalysisResult,
    VisibilityState,
)
from qontinui.extraction.static.nextjs import NextJSStaticAnalyzer
from qontinui.extraction.static.react.hint_generator import HintGenerator
from qontinui.extraction.static.react.route_analyzer import RouteAnalyzer

pytestmark = pytest.mark.usefixtures("parser_can_run")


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
        ("/api/users", "route", False),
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


def test_a_star_export_of_server_actions_is_a_warning(tmp_path: Path) -> None:
    files = {
        "app/page.tsx": "export default function Home() { return <p />; }\n",
        "app/actions.ts": "'use server';\nexport * from './more';\n",
        "app/other.ts": "'use server';\nexport async function save() {}\n",
    }

    result = _analyze(tmp_path, files)

    [warning] = result.warnings
    assert warning.startswith(f"{tmp_path / 'app/actions.ts'} was not analyzed completely: ")
    assert "actions.ts:2: `export * from './more'`" in warning
    assert [a.metadata["name"] for a in _actions(result)] == ["save"]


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


def test_route_handlers_are_api_routes(tmp_path: Path) -> None:
    files = {
        "app/api/users/[id]/route.ts": (
            "export const dynamic = 'force-dynamic';\n"
            "export async function GET() { return Response.json([]); }\n"
            "export const POST = async () => {};\n"
            "export { remove as DELETE } from './remove';\n"
        ),
        "app/feed/route.ts": "export * from './handler';\nexport function HEAD() {}\n",
        "app/GET.tsx": "export function GET() { return <p />; }\n",
    }
    result = _analyze(tmp_path, files)

    routes = {r.path: r for r in result.routes}
    assert set(routes) == {"/api/users/[id]", "/feed"}
    users = routes["/api/users/[id]"]
    assert (users.route_type.value, users.is_page, users.component) == ("api", False, None)
    assert users.metadata["methods"] == ["GET", "POST", "DELETE"]
    assert [p.name for p in users.params] == ["id"]
    # The file does not name what it exports
    assert routes["/feed"].metadata["methods"] is None
    # The functions are no components, but one of the same name elsewhere is
    assert [(c.name, c.file_path.name) for c in result.components] == [("GET", "GET.tsx")]

    assert _analyze(tmp_path, files, analyze_api_routes=False).routes == []


def test_slot_pages_beside_a_page_and_intercepting_routes_are_no_pages(tmp_path: Path) -> None:
    page = "export default function View() { return <p />; }\n"
    folders = {
        "@modal/login": ("/login", ["modal"], None),
        "(auth)/login": ("/login", [], None),
        "feed/(.)photo/[id]": ("/feed/photo/[id]", [], "/feed/photo/[id]"),
        "feed/@modal/(.)photo": ("/feed/photo", ["modal"], "/feed/photo"),
        "feed/(group)/(..)photo": ("/photo", [], "/photo"),
        "a/b/c/(..)(..)photo": ("/a/photo", [], "/a/photo"),
        "a/b/c/(...)photo": ("/photo", [], "/photo"),
        "a/(.)[user]": ("/a/[user]", [], "/a/[user]"),
        "photo": ("/photo", [], None),
    }
    result = _analyze(tmp_path, {f"app/{folder}/page.tsx": page for folder in folders})

    found = {
        r.file_path.parent.relative_to(tmp_path / "app").as_posix(): (
            r.path,
            r.metadata["slots"],
            r.metadata["intercepts"],
        )
        for r in result.routes
    }
    assert found == folders
    pages = [r.metadata["relative_path"] for r in result.routes if r.is_page]
    assert pages == ["(auth)/login/page.tsx", "photo/page.tsx"]
    assert [h.route_path for h in result.state_hints] == ["/login", "/photo"]
    [user] = [r for r in result.routes if r.path == "/a/[user]"]
    assert [p.name for p in user.params] == ["user"]


def test_a_page_that_is_only_in_a_slot_is_a_page(tmp_path: Path) -> None:
    page = "export default function View() { return <p />; }\n"
    result = _analyze(
        tmp_path,
        {
            "app/page.tsx": (
                "import Link from 'next/link';\n"
                "export default () => <Link href='/page-views'>Views</Link>;\n"
            ),
            "app/@analytics/page.tsx": page,
            "app/@analytics/page-views/page.tsx": page,
            "app/@team/page-views/page.tsx": page,
            "app/@analytics/page-views/loading.tsx": page,
            # These show nothing beside any page, as to close a modal
            "app/@modal/[...rest]/page.tsx": page,
            "app/@modal/shop/[[...rest]]/page.tsx": page,
        },
    )

    # One page stands for the path that two slots have
    pages = [r.metadata["relative_path"] for r in result.routes if r.is_page]
    assert pages == ["@analytics/page-views/page.tsx", "page.tsx"]
    views = "state_hint_app:@analytics/page-views/page.tsx"
    assert {h.route_path: h.id for h in result.state_hints}["/page-views"] == views
    [link] = [h for h in result.transition_hints if h.navigation_path == "/page-views"]
    assert link.to_state_hint == views


@pytest.mark.parametrize(
    "path, parent", [("/about", "state_hint_app:about/page.tsx"), ("/gone", None), (None, None)]
)
def test_the_parent_of_a_visibility_hint_is_a_hint(path: str | None, parent: str | None) -> None:
    file = Path("app/about/page.tsx")
    about = ComponentDefinition(
        "about", "About", file, 1, ComponentType.FUNCTION, "react", route_path=path
    )
    hints, _, _ = HintGenerator().generate_hints(
        components=[about],
        state_variables=[],
        conditional_renders=[],
        event_handlers=[],
        routes=[RouteDefinition("app:about/page.tsx", "/about", file)],
        visibility_states=[VisibilityState("open", "About_open", parent_component="about")],
        navigation_links=[],
    )

    assert [h.parent_state_hint_id for h in hints] == [None, parent]


def test_every_route_has_an_id_of_its_own(tmp_path: Path) -> None:
    layout = "export default function Layout({ children }) { return children; }\n"
    page = "export default function Page() { return <p />; }\n"
    result = _analyze(
        tmp_path,
        {
            "app/(a)/layout.tsx": layout,
            "app/(b)/layout.tsx": layout,
            "app/x_y/page.tsx": page,
            "app/x/y/page.tsx": page,
            "pages/p_q.tsx": page,
            "pages/p/q.tsx": page,
        },
    )

    assert len(result.routes) == 6
    assert len({r.id for r in result.routes}) == 6


def test_pages_router_files_that_are_no_pages(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        {
            "pages/api.ts": "export default function handler(req, res) {}\n",
            "pages/types.d.ts": "export interface A { b: string }\n",
            "pages/apiary.tsx": "export default function Apiary() { return <p />; }\n",
        },
    )

    assert [(r.path, r.route_type.value) for r in result.routes] == [
        ("/api", "api"),
        ("/apiary", "page"),
    ]


SHELL = "const Shell = () => <p />;\n"


@pytest.mark.parametrize(
    "source, name",
    [
        ("function Page() { return <p />; }\nexport default memo(Page);", "Page"),
        ("function Page() { return <p />; }\nexport { Page as default };", "Page"),
        ("const Page = () => <p />;\nexport default Page satisfies NextPage;", "Page"),
        ("const Page = () => <p />;\nexport default connect(state)(withUser(Page));", "Page"),
        ("const Page = () => <p />;\nconst Fast = memo(Page);\nexport default Fast;", "Page"),
        ("const Page = (() => <p />) satisfies NextPage;\nexport default Page;", "Page"),
        ("export default memo(function Page() { return <p />; });", "Page"),
        ("const Page = React.memo(() => <p />);\nexport { Page as default };", "Page"),
        ("const Page = () => <p />;\nexport default pair(Page, withUser(Page));", "Page"),
        (f"{SHELL}const Page = () => <p />;\nexport default withLayout(Shell, Page);", None),
        (f"{SHELL}const Page = () => <p />;\nexport default a(b(Shell, Page), Page);", None),
        ("export default forwardRef((props, ref) => <p ref={ref} />);", "default"),
        (
            "export default class extends React.Component { render() { return <p />; } }",
            "default",
        ),
        ("export default withAuth(() => <p />);", "default"),
        ("export default Sentry.withProfiler(() => <p />);", "default"),
        ("export default connect(state)(withUser(() => <p />));", "default"),
        ("export default withAuth(function Page() { return <p />; });", "Page"),
        ("const Page = withAuth(() => <p />);\nexport default Page;", "Page"),
        ("const Page = class extends Component {};\nexport default Page;", "Page"),
        ("export default withAuth(class Page extends React.Component {});", "Page"),
        ("export default () => user ? <p /> : <b />;", "default"),
        ("export default () => { return user && (open ? null : <b />); };", "default"),
        # These functions are no components
        ("export default withAuth((request, response) => response.end());", None),
        ("const Rows = items.map(item => <li />);\nexport default Rows;", None),
        ("const Page = lazy(() => import('./view'));\nexport default Page;", None),
        ("const Rows = map(items, item => <li />);\nexport default Rows;", None),
        ("export default debounce(() => <p />);", None),
        ("export { default } from './view';", None),
        ("import View from './view';\nexport default memo(View);", None),
        ("const total = useMemo(() => 1);\nexport default total;", None),
    ],
)
def test_the_component_of_a_page(tmp_path: Path, source: str, name: str | None) -> None:
    result = _analyze(tmp_path, {"app/page.tsx": source, "pages/old.tsx": source})

    assert result.warnings == []
    components = {r.path: r.component for r in result.routes}
    app, pages = tmp_path / "app/page.tsx", tmp_path / "pages/old.tsx"
    assert components == {
        "/": name and f"{app}:{name}",
        "/old": name and f"{pages}:{name}",
    }
    assert set(components.values()) - {None} <= {c.id for c in result.components}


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
    # No variable counts a second time as the state of a custom hook
    assert len(result.state_variables) == 4


def test_a_part_of_a_page_has_the_route_of_the_page(tmp_path: Path) -> None:
    source = (
        "'use client';\n"
        "export default function About() {\n"
        "  const [isOpen, setIsOpen] = useState(false);\n"
        "  return <p>{isOpen && <Menu />}</p>;\n}\n"
    )
    result = _analyze(tmp_path, {"app/about/page.tsx": source})

    assert [s.parent_route for s in result.visibility_states] == ["/about", "/about"]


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

    assert [v.name for v in result.state_variables if v.scope == StateScope.ROUTE] == []


def test_a_file_with_a_syntax_error_is_named(tmp_path: Path) -> None:
    result = _analyze(tmp_path, {**APP, "app/broken/page.tsx": "export default function ("})

    [warning] = result.warnings
    assert warning.startswith(f"{tmp_path / 'app/broken/page.tsx'} was not parsed: ")
    broken = next(r for r in result.routes if r.path == "/broken")
    assert broken.metadata["is_server_component"] is None


@pytest.mark.parametrize(
    "name, source",
    [
        ("prop.tsx", "function Btn({ 'aria-label': label, 5: b, [key]: c }) { return <p />; }"),
        ("members.tsx", "class A extends Component { 'aria-x' = 1; 'on-y'() {} 4() {} #z() {} }"),
        ("attribute.tsx", "const A = () => <svg:rect xlink:href='#a' on:click={go()} />;"),
        ("assertion.ts", "const a = <string>(window as any).x; const f = <T>(x: T) => x;"),
        ("assertion.mts", "export const a = <string>(window as any).x;"),
        ("exports.ts", "export { default } from './a'; export { b as 'c-d', e as default } from 'f';"),
        ("enums.ts", "export enum A { B = 'b', 'c-d' = 'e' } export declare const enum F { G }"),
        ("legacy.ts", "@A() export class B { @C() d: string; constructor(@E(F) private g: H) {} }"),
        ("decorators.ts", "export @a class B { @c accessor d = 1; }"),
        ("attributes.ts", "import a from './a.json' assert { type: 'json' };"),
        ("script.js", "function a() {} function a() {} if (b) return; module.exports = 010;"),
    ],
)
def test_a_file_is_not_lost_to_its_syntax(tmp_path: Path, name: str, source: str) -> None:
    file = tmp_path / name
    file.write_text(source + "\nfunction Shown() { return <p />; }\n" * name.endswith("x"))

    result = typescript.create_parser().parse_files_sync([file])

    assert result.errors == []
    [parsed] = result.files.values()
    if name.endswith("x"):
        assert "Shown" in {component.name for component in parsed.components}


def test_names_that_are_strings(tmp_path: Path) -> None:
    file = tmp_path / "a.tsx"
    file.write_text(
        "function Btn({ 'aria-label': label, id = 1, 5: five, [key]: other }) {\n"
        "  return <svg:rect xlink:href='#a' on:click={go()} />;\n}\n"
    )

    parsed = typescript.create_parser().parse_file_sync(str(file))

    [button] = parsed.components
    assert [prop.name for prop in button.props] == ["aria-label", "id", "5", "key"]
    [rect] = parsed.jsx_elements
    assert (rect.name, [prop["name"] for prop in rect.props]) == (
        "svg:rect",
        ["xlink:href", "on:click"],
    )
    assert [handler.name for handler in parsed.event_handlers] == ["go"]


def test_parser_output_that_cannot_be_used_costs_one_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    convert = typescript.TypeScriptParser._convert_to_dataclasses

    def without_a_name(self: typescript.TypeScriptParser, data: dict) -> typescript.ParseResult:
        for path, file in data["files"].items():
            if path.endswith("loading.tsx"):
                file["components"][0]["props"] = [{"default": "1"}]
        return convert(self, data)

    monkeypatch.setattr(
        typescript.TypeScriptParser, "_convert_to_dataclasses", without_a_name
    )
    result = _analyze(tmp_path, APP)

    [warning] = result.warnings
    assert warning.startswith(f"{tmp_path / 'app/docs/loading.tsx'} was not parsed: ")
    assert "'name'" in warning
    names = {c.name for c in result.components}
    assert "Home" in names and "Loading" not in names


def test_an_analyzer_that_fails_costs_one_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extract = RouteAnalyzer.extract_navigation_links

    def fail(self: RouteAnalyzer, parse_result: object, file_path: Path) -> None:
        extract(self, parse_result, file_path)
        if file_path.name == "loading.tsx":
            raise KeyError("target")

    monkeypatch.setattr(RouteAnalyzer, "extract_navigation_links", fail)
    result = _analyze(tmp_path, APP)

    assert result.warnings == [
        f"{tmp_path / 'app/docs/loading.tsx'} was not analyzed completely: KeyError: 'target'"
    ]
    names = {c.name for c in result.components}
    assert "Home" in names and "Loading" not in names


def test_a_parser_that_cannot_run_is_an_error(tmp_path: Path) -> None:
    _write(tmp_path, APP)
    analyzer = NextJSStaticAnalyzer()
    analyzer.parser = typescript.TypeScriptParser(node_path="no-such-node")

    with pytest.raises(OSError):
        asyncio.run(analyzer.analyze(StaticConfig(source_root=tmp_path)))


BOTH = "basePath and i18n.locales"


@pytest.mark.parametrize(
    "name, source",
    [
        ("js", "module.exports = { basePath: '/docs', i18n: { locales: ['en', 'de'] } };"),
        (
            "mjs",
            "const base = '/docs';\nconst locales = ['en', 'de'];\n"
            "const config = { 'basePath': base, i18n: { locales, domains } };\n"
            "export default withBundle({ enabled })(withMDX(config, { a: 1 }));",
        ),
        (
            "ts",
            "const locales = ['en', 'de'] as const;\n"
            "const config: NextConfig = { ...rest, basePath: '/docs/', i18n: { locales } };\n"
            "export default async () => { return config satisfies NextConfig; };",
        ),
    ],
)
def test_the_base_path_and_the_locales(tmp_path: Path, name: str, source: str) -> None:
    result = _analyze(tmp_path, {f"next.config.{name}": source})

    assert (result.base_path, result.locales) == ("/docs", ["en", "de"])
    assert result.warnings == []


@pytest.mark.parametrize(
    "source",
    [
        "exports = module.exports = { basePath: '/docs' };",
        "const config = { basePath: '/docs' };\nconfig.env = { a: 1 };\n"
        "config.i18n.locales.push('de');\nconfig.env.list.map(log);\nmodule.exports = config;",
        "module.exports = { basePath: '/docs' };\nmodule.exports.env = { a: 1 };",
        "module.exports = withPlugins([withImages], { basePath: '/docs' });",
        "const withBase = config => ({ ...config, basePath: '/docs' });\n"
        "module.exports = withBase({ output: 'export' });",
        "module.exports = withSentryConfig({ basePath: '/docs' }, sentry);",
        "const basePath = '/docs';\nconst assets = basePath.replace('/', '');\n"
        "if (!basePath.startsWith('/')) fail(basePath);\nmodule.exports = { basePath };",
        "const c = { basePath: '/docs' };\nconst name = c.basePath.slice(1);\nmodule.exports = c;",
        "const withLog = c => { log(c); return c; };\n"
        "module.exports = withLog({ basePath: '/docs' });",
        "const c = { basePath: '/docs' };\nconst d = c;\nd.env = {};\nshow(c);\n"
        "function show(x) { print(x); x.env.a = 1; }\nconsole.log(c);\nexport default withX(c);",
    ],
)
def test_a_base_path_that_the_file_shows(tmp_path: Path, source: str) -> None:
    result = _analyze(tmp_path, {"next.config.js": source})

    assert result.base_path == "/docs"
    assert [w for w in result.warnings if "basePath" in w] == []


@pytest.mark.parametrize(
    "source, names",
    [
        ("module.exports = { output: 'export' };", ""),
        ("module.exports = withSentryConfig({ output: 'export' }, { org: 'a' });", ""),
        (
            "import base from './base';\nexport default withSentryConfig(base, { org: 'a' });",
            BOTH,
        ),
        ("module.exports = withSentryConfig(require('./base'), { org: 'a' });", BOTH),
        (
            "module.exports = withX(async phase => {\n"
            "  if (phase) return { basePath: '/a' };\n  return {};\n}, { org: 'a' });",
            BOTH,
        ),
        ("module.exports = Object.assign({}, base, { output: 'export' });", BOTH),
        ("module.exports = withX({}, ...more);", BOTH),
        ("module.exports = withX({ enabled: true }, { basePath: '/a', i18n: {} });", "basePath"),
        ("const c = { basePath: '/a' };\nc.basePath = process.env.BP;\nexport default c;", "basePath"),
        ("const c = {};\nif (a) c.basePath = '/a';\nmodule.exports = c;", "basePath"),
        ("const c = {};\nObject.assign(c, more);\nmodule.exports = c;", BOTH),
        ("const c = {};\nc[name] = '/a';\nmodule.exports = c;", BOTH),
        (
            "const locales = ['en'];\nlocales.push('de');\nexport default { i18n: { locales } };",
            "i18n.locales",
        ),
        (
            "const c = { i18n: { locales: ['en'] } };\nc.i18n.locales.push('de');\n"
            "export default c;",
            "i18n.locales",
        ),
        (
            "const i18n = { locales: ['en'] };\ndelete i18n.locales;\nexport default { i18n };",
            "i18n.locales",
        ),
        ("const c = {};\nconst d = c;\nd.basePath = '/a';\nmodule.exports = c;", "basePath"),
        ("const c = {};\nlet d;\nd = c;\nd.basePath = '/a';\nmodule.exports = c;", "basePath"),
        ("const c = module.exports = {};\nc.basePath = '/a';", "basePath"),
        ("module.exports = {};\nconst c = module.exports;\nc.basePath = '/a';", "basePath"),
        (
            "const c = { i18n: { locales: ['en'] } };\nconst { i18n } = c;\n"
            "i18n.locales.push('de');\nmodule.exports = c;",
            "i18n.locales",
        ),
        ("const c = {};\nsetup(c);\nmodule.exports = c;", BOTH),
        (
            "const c = {};\nsetup(1, c);\nfunction setup(n, x) { x.basePath = '/a'; }\n"
            "module.exports = c;",
            "basePath",
        ),
        (
            "const withBase = c => { c.basePath = '/a'; return c; };\n"
            "module.exports = withBase({});",
            "basePath",
        ),
        ("const f = x => x(x);\nf(f);\nmodule.exports = f();", BOTH),
        ("module.exports = {};\nmodule.exports.basePath = '/a';", "basePath"),
        ("module.exports = {};\nexports.basePath = '/a';", "basePath"),
        ("module.exports = {};\nif (a) module.exports = { basePath: '/a' };", BOTH),
        ("if (a) module.exports = { basePath: '/a' };", BOTH),
        ("a && (module.exports = { basePath: '/a' });", BOTH),
        ("module.exports = { basePath: process.env.BASE };", "basePath"),
        ("let base = '/a'; base = '/b';\nexport default { basePath: base };", "basePath"),
        ("module.exports = { i18n };", "i18n.locales"),
        ("module.exports = { basePath: '/a', ...rest, i18n: {} };", "basePath"),
        ("module.exports = require('./base');", BOTH),
    ],
)
def test_a_computed_setting_is_a_warning(tmp_path: Path, source: str, names: str) -> None:
    result = _analyze(tmp_path, {"next.config.js": source})

    assert (result.base_path, result.locales) == ("", [])
    file = tmp_path / "next.config.js"
    assert [w.split(". ")[0] for w in result.warnings] == (
        [f"{file} does not show the value of {names}"] if names else []
    )


@pytest.mark.parametrize("mode", [ExtractionMode.STATIC_ONLY, ExtractionMode.WHITE_BOX])
def test_an_analysis_that_fails_is_no_empty_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: ExtractionMode
) -> None:
    async def fail(*_: object) -> StaticAnalysisResult:
        raise OSError("no node")

    monkeypatch.setattr(NextJSStaticAnalyzer, "analyze", fail)
    _write(tmp_path, {**APP, "package.json": '{"dependencies": {"next": "15"}}'})
    target = ExtractionTarget(project_path=tmp_path, url="http://localhost:1")

    with pytest.raises(RuntimeError, match="Static analysis failed: no node"):
        asyncio.run(ExtractionOrchestrator().extract(ExtractionConfig(target=target, mode=mode)))


@pytest.mark.parametrize("extractor", [NextJSExtractor, TauriTypeScriptExtractor])
def test_a_hybrid_extraction_names_what_the_analysis_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extractor: type
) -> None:
    _write(tmp_path, {"src/a.tsx": "const A = () => <p />;\n", "src/b.tsx": "export ("})
    config = HybridExtractionConfig(project_path=tmp_path)
    result = HybridExtractionResult(extraction_id="1", tech_stack="any")

    data = asyncio.run(extractor()._run_static_analysis(config, result))
    assert [c["name"] for c in data["components"]] == ["A"]
    [warning] = result.warnings
    assert "b.tsx: " in warning
    assert result.errors == []

    async def fail(*_: object, **__: object) -> None:
        raise OSError("no node")

    monkeypatch.setattr(typescript.TypeScriptParser, "parse_directory", fail)
    asyncio.run(extractor()._run_static_analysis(config, result))
    assert result.errors == ["Static analysis failed: no node"]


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
