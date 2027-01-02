"""The React analyzer reports what the parser finds in small source files."""

import asyncio
from pathlib import Path

import pytest

from qontinui.extraction.config import StaticConfig
from qontinui.extraction.models.static import (
    APICallType,
    ConditionalPattern,
    EventHandler,
    StateScope,
    StaticAnalysisResult,
)
from qontinui.extraction.static.react import ReactStaticAnalyzer
from qontinui.extraction.static.typescript import create_parser

pytestmark = pytest.mark.usefixtures("parser_can_run")


def _analyze(root: Path, source: str) -> StaticAnalysisResult:
    (root / "a.jsx").write_text(source, encoding="utf-8")
    result = asyncio.run(ReactStaticAnalyzer().analyze(StaticConfig(source_root=root)))
    assert result.warnings == []
    return result


def _component(body: str) -> str:
    return f"function Panel({{ onClose, setTab }}) {{\n{body}\n}}\n"


def _handler(result: StaticAnalysisResult) -> EventHandler:
    [handler] = result.event_handlers
    return handler


def test_state_variables_of_each_component(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        "function Panel() {\n"
        "  const [isOpen, setIsOpen] = useState(false);\n"
        "  const [count, setCount] = React.useState(3);\n"
        "  const [word, setWord] = useState('true');\n"
        "  const [form, send] = useReducer(reduce, {});\n"
        "  const theme = useContext(ThemeContext);\n"
        "  const { user, logout: leave } = useContext(AuthContext);\n"
        "  const ref = useRef(null);\n"
        "  const total = useMemo(() => 1, []);\n"
        "  return <p />;\n}\n"
        "const Other = () => {\n  const [isOpen] = useState(true);\n  return <p />;\n};\n"
        "function useToggle() { return useState(false); }\n",
    )

    panel = [v for v in result.state_variables if v.metadata["component"] == "Panel"]
    assert [
        (v.name, v.line_number, v.source_name, v.initial_value, v.metadata.get("setter_name"))
        for v in panel
    ] == [
        ("isOpen", 2, "useState", False, "setIsOpen"),
        ("count", 3, "useState", "3", "setCount"),
        ("word", 4, "useState", "true", "setWord"),
        ("form", 5, "useReducer", "{}", "send"),
        ("theme", 6, "ThemeContext", None, None),
        ("user", 7, "AuthContext", None, None),
        ("leave", 7, "AuthContext", None, None),
    ]
    assert [v.scope for v in panel][3:5] == [StateScope.LOCAL, StateScope.CONTEXT]
    others = [v for v in result.state_variables if v not in panel]
    assert [(v.metadata["component"], v.initial_value) for v in others] == [("Other", True)]
    used = {c.name: len(c.state_variables_used) for c in result.components}
    assert used == {"Panel": 7, "Other": 1}


def test_state_of_custom_hooks(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        "import { useQuery } from '@tanstack/react-query';\n"
        + _component(
            "  const { data, error: failure } = useQuery(all);\n"
            "  const user = useSelector(pick);\n"
            "  const [on, , toggle] = useToggle();\n"
            "  const navigate = useNavigate();\n"
            "  useEffect(() => {}, []);\n"
            "  return <p />;"
        ),
    )

    assert [(v.name, v.source_name, v.metadata["library"]) for v in result.state_variables] == [
        ("data", "useQuery", "@tanstack/react-query"),
        ("failure", "useQuery", "@tanstack/react-query"),
        ("user", "useSelector", None),
        ("on", "useToggle", None),
        ("toggle", "useToggle", None),
    ]


def test_conditional_renders(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        _component(
            "  const [isOpen, setIsOpen] = useState(false);\n"
            "  const [kind, setKind] = useState('a');\n"
            "  if (!isOpen) return null;\n"
            "  if (items.length > 0) {\n    log(kind);\n    return <List />;\n  }\n"
            "  const pick = () => { if (kind) return null; };\n"
            "  switch (kind) {\n"
            "    case 'a':\n"
            "    case 'b': return <Letter />;\n"
            "    case 'c': log(); break;\n"
            "    default: { return <Other />; }\n"
            "  }\n"
            "  return <>\n"
            "    {isOpen && kind === 'x' && <Modal />}\n"
            "    {isOpen ? <On /> : <Off />}\n"
            "  </>;"
        ),
    )

    names = {v.id: v.name for v in result.state_variables}
    found = [
        (
            c.line_number,
            c.pattern_type,
            c.condition,
            [names[i] for i in c.controlling_variables],
            c.renders_when_true,
            c.renders_when_false,
        )
        for c in result.conditional_renders
    ]
    pattern = ConditionalPattern
    assert found == [
        (4, pattern.EARLY_RETURN, "!isOpen", ["isOpen"], [], []),
        (5, pattern.EARLY_RETURN, "items.length > 0", [], ["List"], []),
        (11, pattern.SWITCH, "kind === 'a'", ["kind"], ["Letter"], []),
        (12, pattern.SWITCH, "kind === 'b'", ["kind"], ["Letter"], []),
        (14, pattern.SWITCH, "default of kind", ["kind"], ["Other"], []),
        (17, pattern.AND, "isOpen && kind === 'x'", ["isOpen", "kind"], ["Modal"], []),
        (18, pattern.TERNARY, "isOpen", ["isOpen"], ["On"], ["Off"]),
    ]


@pytest.mark.parametrize(
    ("before", "value", "name", "changes"),
    [
        ("", "() => setOpen(true)", "inline", ["open"]),
        ("const save = () => { setOpen(false); };", "save", "save", ["open"]),
        ("const save = useCallback(() => setOpen(false), []);", "save", "save", ["open"]),
        ("function pick(id) { return () => setOpen(id); }", "pick(1)", "pick", ["open"]),
        ("const save = () => setOpen(1);", "open ? save : undefined", "inline", ["open"]),
        ("const save = () => send({ type: 'x' });", "save", "save", ["form"]),
        ("", "setOpen", "setOpen", ["open"]),
        ("", "onClose", "onClose", []),
        ("", "props.onClose", "onClose", []),
        ("", "() => setTimeout(() => {}, 1)", "inline", []),
        # A variable of the handler's own hides the state
        ("", "(setOpen) => log(setOpen)", "inline", []),
    ],
)
def test_state_changes_of_an_event_handler(
    tmp_path: Path, before: str, value: str, name: str, changes: list[str]
) -> None:
    result = _analyze(
        tmp_path,
        _component(
            "const [open, setOpen] = useState(false);\n"
            "const [form, send] = useReducer(reduce, {});\n"
            f"{before}\nreturn <Save title='x' onClick={{{value}}} />;"
        ),
    )

    handler = _handler(result)
    names = {v.id: v.name for v in result.state_variables}
    assert (handler.handler_name, handler.event_type) == (name, "click")
    assert (handler.trigger_element, handler.metadata["component"]) == ("Save", "Panel")
    assert [names[i] for i in handler.state_changes] == changes


@pytest.mark.parametrize(
    ("statement", "call", "target"),
    [
        ("const router = useRouter();", "router.push('/about')", "/about"),
        ("const { replace } = useRouter();", "replace('/about')", "/about"),
        ("const go = useNavigate();", "go('/about')", "/about"),
        ("", "redirect('/about')", "/about"),
        ("const paths = [];", "paths.push('/about')", None),
        ("const router = useRouter();", "router.push(next)", None),
    ],
)
def test_the_page_that_an_event_handler_opens(
    tmp_path: Path, statement: str, call: str, target: str | None
) -> None:
    result = _analyze(
        tmp_path,
        "import { redirect } from 'react-router';\n"
        + _component(f"{statement}\nreturn <a onDoubleClick={{() => {call}}} />;"),
    )

    handler = _handler(result)
    assert (handler.event_type, handler.navigation) == ("dblclick", target)
    hints = [(h.trigger_type, h.navigation_path) for h in result.transition_hints]
    assert hints == ([("dblclick", "/about")] if target else [])


def test_methods_of_a_class_component(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        "class Form extends React.Component {\n"
        "  send() { fetch('/api/send', { method: 'POST' }); }\n"
        "  stop = () => { axios.delete('/api/send'); };\n"
        "  render() {\n"
        "    if (!this.state.ready) return null;\n"
        "    return <form onSubmit={this.send.bind(this)} onReset={this.stop} />;\n"
        "  }\n}\n",
    )

    send, stop = result.event_handlers
    calls = {c.id: (c.method, c.endpoint) for c in result.api_calls}
    assert [calls[i] for i in send.api_calls] == [("POST", "/api/send")]
    assert [calls[i] for i in stop.api_calls] == [("DELETE", "/api/send")]
    assert [c.condition for c in result.conditional_renders] == ["!this.state.ready"]


def test_api_calls_are_requests_not_names(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        "function Widget() { return <p />; }\n"
        "const load = async () => { await fetch(`/api/items`, options); };\n"
        "axios.get(url);\n",
    )

    assert [
        (c.call_type, c.line_number, c.method, c.endpoint, c.metadata["name"])
        for c in result.api_calls
    ] == [
        (APICallType.FETCH, 2, None, "/api/items", "load"),
        (APICallType.AXIOS, 3, "GET", "url", None),
    ]


def test_hints_of_what_a_button_shows_and_hides(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        "function Toolbar() {\n"
        "  const [isOpen, setIsOpen] = useState(false);\n"
        "  return <>\n"
        "    <MenuButton onClick={() => setIsOpen(!isOpen)} />\n"
        "    {isOpen && <Menu />}\n"
        "    {!isOpen && <Tip />}\n"
        "  </>;\n}\n"
        "function MenuButton() { return <button />; }\n",
    )

    handler = _handler(result)
    assert [
        (s.variable_value, s.rendered_components, s.hidden_components, s.toggle_handlers)
        for s in result.visibility_states
    ] == [
        (False, ["Tip"], ["Menu"], [handler.id]),
        (True, ["Menu"], ["Tip"], [handler.id]),
    ]
    assert [(h.name, h.interaction_type) for h in result.state_image_hints] == [
        ("MenuButton", "click")
    ]
    assert {h.to_state_hint for h in result.transition_hints} == {
        h.id for h in result.state_hints
    }


def test_a_render_helper_belongs_to_the_component_around_it(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        _component(
            "  const [isOpen, setIsOpen] = useState(false);\n"
            "  const renderRow = row => <li onClick={() => setIsOpen(true)}>{isOpen && <On />}</li>;\n"
            "  const _row = () => <i />;\n"
            "  function renderEnd() { return <b onClick={() => setIsOpen(false)} />; }\n"
            "  return <ul>{rows.map(renderRow)}{renderEnd()}</ul>;"
        )
        + "const row = () => <li />;\n",
    )

    assert {c.name for c in result.components} == {"Panel", "row"}
    [state] = result.state_variables
    assert [h.state_changes for h in result.event_handlers] == [[state.id], [state.id]]
    [render] = result.conditional_renders
    assert render.controlling_variables == [state.id]


def test_everything_on_one_line_has_an_id_of_its_own(tmp_path: Path) -> None:
    result = _analyze(
        tmp_path,
        _component(
            "  switch (kind) { case 1: return <A />; case 2: return <B />; }\n"
            "  return <p>{a && <A />}{b && <B />}"
            "<i onClick={() => setTab(1)} /><i onClick={() => setTab(2)} /></p>;"
        ),
    )

    assert len({c.id for c in result.conditional_renders}) == 4
    assert len({h.id for h in result.event_handlers}) == 2


@pytest.mark.parametrize("module", ["react-router", "react-router-dom"])
def test_a_link_belongs_to_the_component_around_it(tmp_path: Path, module: str) -> None:
    (tmp_path / "a.jsx").write_text(
        f"import {{ Link }} from '{module}';\n"
        "function Menu() {\n"
        "  const label = () => <b />;\n"
        "  function Icon() { return <i />; }\n"
        "  return <Link to='/about' />;\n}\n"
    )

    parsed = create_parser().parse_file_sync(str(tmp_path / "a.jsx"))

    assert [(link.target, link.component) for link in parsed.navigation_links] == [
        ("/about", "Menu")
    ]
