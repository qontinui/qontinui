"""A ref names one element, and a query is never wider than its selector."""

from __future__ import annotations

import asyncio
import itertools
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest
from qontinui_schemas.accessibility import (
    AccessibilityNode,
    AccessibilityRole,
    AccessibilitySelector,
)

from qontinui.hal.implementations.accessibility import cdp_capture, cdp_connection
from qontinui.hal.implementations.accessibility.atspi_capture import (
    ATSPIAccessibilityCapture,
)
from qontinui.hal.implementations.accessibility.cdp_capture import (
    CDPAccessibilityCapture,
)
from qontinui.hal.implementations.accessibility.cdp_connection import (
    CdpConnection,
    CdpError,
    CdpSession,
)
from qontinui.hal.implementations.accessibility.cdp_frames import DomNode, PageFrames
from qontinui.hal.implementations.accessibility.ref_manager import RefManager
from qontinui.hal.implementations.accessibility.rust_backend import RustBackendCapture


def button(name: str, automation_id: str | None = None) -> AccessibilityNode:
    return AccessibilityNode(
        ref="",
        role=AccessibilityRole.BUTTON,
        name=name,
        is_interactive=True,
        automation_id=automation_id,
    )


class TestRestoredRefs:
    def test_a_restored_ref_names_only_the_restored_node(self):
        manager = RefManager()
        root = button("root")
        root.children = [button("A"), button("B")]
        manager.assign_refs(root)
        a, b = root.children

        manager.restore_ref("@e2", b)

        assert (a.ref, b.ref) == ("@e3", "@e2")
        assert manager.get_node_by_ref("@e2") is b
        assert manager.get_node_by_ref("@e3") is a

    def test_a_ref_beyond_the_new_tree_replaces_the_nodes_own(self):
        manager = RefManager()
        root = button("root")
        manager.assign_refs(root)

        manager.restore_ref("@e9", root)

        assert manager.get_all_refs() == ["@e9"]

    def test_elements_that_look_the_same_keep_their_refs(self):
        manager = RefManager()
        root = button("Delete")
        root.children = [button("Delete"), button("Delete", "id"), button("Delete")]
        manager.assign_refs(root)
        nodes = [root, *root.children]
        saved = {
            n.ref: {"role": "button", "name": "Delete", "automation_id": n.automation_id}
            for n in nodes
        }

        for ref, node in manager.match_saved(saved, root):
            manager.restore_ref(ref, node)

        assert [n.ref for n in nodes] == list(saved)

    def test_an_id_that_another_element_has_now_is_not_followed(self):
        saved = {"@e1": {"role": "button", "name": "Save", "automation_id": "5"}}
        root = button("root")
        root.children = [button("Delete", "5"), button("Save", "6")]

        assert RefManager().match_saved(saved, root) == [("@e1", root.children[1])]

    def test_atspi_moves_the_element_with_its_ref(self):
        capture = ATSPIAccessibilityCapture()
        root = button("root")
        root.children = [button("A"), button("B")]
        capture._ref_manager.assign_refs(root)
        a, b = root.children
        capture._atspi_elements_by_ref = {"@e2": "element A", "@e3": "element B"}

        capture._restore_ref("@e2", b)

        assert capture._find_atspi_element_by_ref(b.ref) == "element B"
        assert capture._find_atspi_element_by_ref(a.ref) == "element A"


def ax(
    node_id: str,
    role: str,
    name: str = "",
    children: list[str] | None = None,
    dom_id: int | None = None,
) -> dict[str, Any]:
    return {
        "nodeId": node_id,
        "role": {"value": role},
        "name": {"value": name},
        "childIds": children or [],
        "backendDOMNodeId": dom_id,
    }


class FakeConnection(CdpConnection):
    """Passes the commands to a FakePage."""

    is_open = True

    def __init__(self, page: FakePage) -> None:
        super().__init__(socket=None)
        self._answers = page

    async def send(
        self, method: str, params: dict[str, Any] | None = None, **_: Any
    ) -> dict[str, Any]:
        return await self._answers.answer(method, params or {})

    def tell(self, method: str, params: dict[str, Any], session: Any) -> None:
        self._answers.sent.append((method, params))


async def until(condition: Callable[[], object]) -> None:
    """Wait for it, however coarse the clock of the event loop is."""
    async with asyncio.timeout(20):
        while not condition():
            await asyncio.sleep(0.001)


class FrameSocket:
    """A browser with frames of other sites, that answers all but some commands."""

    def __init__(self) -> None:
        self.closed = False
        self.events: asyncio.Queue[Any] = asyncio.Queue()
        self.unanswered: set[str] = set()
        self._late: list[dict[str, Any]] = []
        self.sent: list[str] = []

    async def close(self) -> None:
        self.closed = True

    async def send_json(self, message: Any) -> None:
        self.sent.append(message["method"])
        answer = {"id": message["id"], "result": {}}
        if message["method"] in self.unanswered:
            self._late.append(answer)
        else:
            self.tell(answer)

    def answer_late(self) -> None:
        for answer in self._late:
            self.tell(answer)

    def tell(self, data: Any) -> None:
        text = aiohttp.WSMsgType.TEXT
        self.events.put_nowait(SimpleNamespace(type=text, data=json.dumps(data)))

    def attach(
        self, name: str, kind: str = "iframe", frame: str | None = None, **parent: str
    ) -> None:
        info = {"targetId": frame or f"frame {name}", "type": kind}
        params = {"sessionId": name, "targetInfo": info}
        self.tell({"method": "Target.attachedToTarget", "params": params, **parent})

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        return await self.events.get()


class FakePage(CDPAccessibilityCapture):
    """Answers CDP commands for a page with the buttons 'A' (11) and 'B' (12)."""

    def __init__(self) -> None:
        super().__init__()
        self._connection = FakeConnection(self)
        self._frames = PageFrames(self._connection)
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.gone = False
        self.covered: list[int] = []
        self.covered_frame: list[int] = []
        self.takes_text = self.next_takes_text = True
        self.text_taken: bool | None = True
        self.focusable = True
        self.child_frames: dict[str, list[dict[str, Any]]] = {}
        self.documents: dict[str, str] = {}
        # The page shows another document once it has answered this
        self.leaves_after = ""
        self.nodes: list[dict[str, Any]] = [
            ax("1", "main", children=["2", "3"]),
            ax("2", "button", "A", dom_id=11),
            ax("3", "button", "B", dom_id=12),
        ]

    def _ref_persistence_path(self) -> Any:
        return "saved-refs" if self.saves_refs else None

    async def answer(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        answer = self._answer_to(method, params)
        if self.leaves_after and self.leaves_after in (method, params.get("functionDeclaration")):
            self.documents["page"] = "second"
        return answer

    def _answer_to(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.sent.append((method, params))
        if method == "Accessibility.getFullAXTree":
            if params["frameId"] != "page":
                return {"nodes": self.child_frames[params["frameId"]]}
            return {"nodes": self.nodes}
        if method == "Page.getFrameTree":
            page, *frames = [
                {"frame": {"id": name, "loaderId": self.documents.get(name, "first")}}
                for name in ("page", *self.child_frames)
            ]
            return {"frameTree": {**page, "childFrames": frames}}
        if method == "DOM.getFrameOwner":
            if params["frameId"] == "left":
                raise CdpError("Frame with the given id was not found")
            return {"backendNodeId": int(params["frameId"])}
        if method == "DOM.getBoxModel":
            box = [0, 0, 300, 0, 300, 150, 0, 150]
            return {"model": {"content": box, "border": box, "width": 300, "height": 150}}
        if method == "Page.createIsolatedWorld":
            return {"executionContextId": 1}
        if method == "Runtime.evaluate":
            return {"result": {"objectId": "mouse"}}
        if method == "Accessibility.getPartialAXTree":
            nodes = [*self.nodes, *itertools.chain(*self.child_frames.values())]
            number = int(params["objectId"])
            return {"nodes": [n for n in nodes if n.get("backendDOMNodeId") == number]}
        if method == "DOM.resolveNode":
            return {"object": {"objectId": str(params["backendNodeId"])}}
        if method == "Runtime.callFunctionOn":
            if params["functionDeclaration"] == cdp_capture._LABEL_JS:
                return {"result": {"value": None}}
            if params["functionDeclaration"] == cdp_capture._WATCH_INPUT_JS:
                return {"result": {"objectId": "watch"}}
            if params["functionDeclaration"] == cdp_capture._HAS_ARRIVED_JS:
                return {"result": {"value": True}}
            if params["functionDeclaration"] in (cdp_capture._SELECT_JS, cdp_capture._CENTER_JS):
                return {"result": {}}
            if params["objectId"] == "watch":
                if self.text_taken is None:
                    raise RuntimeError("Cannot find context with specified id")
                return {"result": {"value": self.text_taken}}
            if params["functionDeclaration"] == cdp_capture._FOCUS_JS:
                return {"result": {"value": self.focusable}}
            if params["functionDeclaration"] == cdp_capture._TAKES_TEXT_JS:
                anywhere = params["arguments"][0]["value"]
                takes = self.next_takes_text if anywhere else self.takes_text
                return {"result": {"value": takes}}
            x = params["arguments"][0]["value"]
            if params["functionDeclaration"] == cdp_capture._INTO_FRAME_JS:
                inside = None if x in self.covered_frame else [x + 5000, 0]
                return {"result": {"value": inside}}
            return {"result": {"value": x not in self.covered}}
        if method == "DOM.scrollIntoViewIfNeeded" and self.gone:
            raise RuntimeError("Node is detached from document")
        if method == "DOM.getContentQuads":
            x = int(params["objectId"]) * 100
            quads = [[x, y, x + w, y, x + w, y + 10, x, y + 10] for y, w in ((0, 10), (10, 30))]
            return {"quads": quads}
        return {}

    def pressed(self) -> list[int]:
        return [p["x"] for _, p in self.sent if p.get("type") == "mousePressed"]


class TestPage:
    async def test_click_reaches_the_element_a_restored_ref_names(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        page = FakePage()
        saved = {"@e2": {"role": "button", "name": "B"}}
        monkeypatch.setattr(page._ref_manager, "load", lambda _path: saved)
        snapshot = await page.capture_tree()
        a, b = snapshot.root.children
        assert b.ref == "@e2"

        assert await page.click_by_ref(b.ref)
        assert await page.click_by_ref(a.ref)
        assert page.pressed() == [1205, 1105]

    async def test_element_is_scrolled_into_view_before_the_click(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        page = FakePage()
        monkeypatch.setattr(page._ref_manager, "load", lambda _path: {})
        await page.capture_tree()
        page.sent.clear()

        assert await page.click_by_ref("@e2")
        sent = [(m, p) for m, p in page.sent if m.startswith("DOM.") and "objectId" in p]
        assert sent == [
            ("DOM.scrollIntoViewIfNeeded", {"objectId": "11"}),
            ("DOM.getContentQuads", {"objectId": "11"}),
        ]

    async def test_element_that_left_the_page_is_not_clicked(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        page = FakePage()
        monkeypatch.setattr(page._ref_manager, "load", lambda _path: {})
        await page.capture_tree()
        page.gone = True

        assert await page.click_by_ref("@e2") is False
        assert page.pressed() == []

    @pytest.mark.parametrize(
        "covered, pressed", [([], [1105]), ([1105], [1115]), ([1105, 1115], [])]
    )
    async def test_a_part_that_is_not_covered_is_clicked(
        self, covered: list[int], pressed: list[int]
    ):
        page = FakePage()
        page.saves_refs = False
        await page.capture_tree()
        page.covered = covered

        assert await page.click_by_ref("@e2") is bool(pressed)
        assert page.pressed() == pressed

    async def test_nothing_is_done_to_an_element_of_a_page_that_was_left(self):
        page = FakePage()
        page.saves_refs = False
        await page.capture_tree()
        page.documents["page"] = "second"
        page.sent.clear()

        assert await page.click_by_ref("@e2") is False
        assert await page.type_by_ref("@e2", "secret") is False
        assert not [m for m, _ in page.sent if m.startswith(("Input.", "Runtime."))]

    async def test_an_element_of_a_later_document_with_the_same_number_is_left_alone(self):
        page = FakePage()
        page.saves_refs = False
        await page.capture_tree()
        page.leaves_after = "DOM.resolveNode"
        assert await page.click_by_ref("@e2") is False
        page.documents = {}
        page.leaves_after = cdp_capture._FOCUS_JS
        assert await page.type_by_ref("@e2", "secret") is False
        assert not [m for m, _ in page.sent if m.startswith("Input.")]

    async def test_an_element_is_looked_up_once_for_a_click(self):
        """Its number may stand for another element by the time of the press."""
        page = FakePage()
        page.saves_refs = False
        await page.capture_tree()
        page.sent.clear()
        assert await page.click_by_ref("@e2")
        assert [m for m, _ in page.sent].count("DOM.resolveNode") == 1

    @pytest.mark.parametrize(
        "documents, covered_frame, covered, pressed",
        [
            ({}, [], [], [2105]),
            ({}, [2105], [], [2115]),
            ({}, [], [7105], [2115]),
            ({"13": "second"}, [], [], []),
        ],
    )
    async def test_an_element_in_a_frame_is_clicked_while_the_frame_shows_it(
        self,
        documents: dict[str, str],
        covered_frame: list[int],
        covered: list[int],
        pressed: list[int],
    ):
        page = FakePage()
        page.saves_refs = False
        page.nodes[0]["childIds"].append("4")
        page.nodes.append(ax("4", "Iframe", dom_id=13))
        page.child_frames = {"13": [ax("1", "button", "Inside", dom_id=21)]}
        await page.capture_tree()
        [inside] = await page.find_nodes(AccessibilitySelector(name="Inside"))
        page.documents, page.covered = documents, covered
        page.covered_frame = covered_frame

        assert await page.click_by_ref(inside.ref) is bool(pressed)
        assert page.pressed() == pressed

    @pytest.mark.parametrize("frame, partial", [("13", False), ("left", True)])
    async def test_a_frame_that_fails_makes_the_tree_partial(
        self, frame: str, partial: bool
    ):
        page = FakePage()
        page.saves_refs = False
        page.nodes[0]["childIds"].append("4")
        page.nodes.append(ax("4", "Iframe", dom_id=13))
        page.child_frames = {frame: [ax("1", "button", "Inside", dom_id=21)]}
        await page.capture_tree()
        assert page.is_partial is partial
        page.child_frames = {}
        page.nodes[0]["childIds"].remove("4")
        del page.nodes[3]
        await page.capture_tree()
        assert page.is_partial is False

    @pytest.mark.parametrize("name", ["", "OK", "12@", "@F1"])
    async def test_a_name_that_is_not_of_a_dom_node_is_an_error(self, name: str):
        with pytest.raises(ValueError):
            DomNode.parse(name)

    @pytest.mark.parametrize("node, name", [(DomNode(12), "12"), (DomNode(12, "F1"), "12@F1")])
    async def test_a_dom_node_is_known_by_its_name(self, node: DomNode, name: str):
        assert (str(node), DomNode.parse(name)) == (name, node)

    async def test_an_image_has_the_role_img(self):
        page = FakePage()
        page.saves_refs = False
        page.nodes[1]["role"]["value"] = "image"
        await page.capture_tree()
        assert await page.find_nodes(AccessibilitySelector(role=AccessibilityRole.IMG))

    async def test_a_button_made_of_padding_has_bounds(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        page = FakePage()

        async def box(*_args: Any) -> dict[str, Any]:
            point, border = [12, 12] * 4, [0, 0, 24, 0, 24, 24, 0, 24]
            return {"model": {"content": point, "border": border}}

        monkeypatch.setattr(page, "answer", box)
        bounds = await page._get_bounds_of({"backendNodeId": 11}, None)
        assert bounds and (bounds.x, bounds.width, bounds.height) == (0, 24, 24)

    @pytest.mark.parametrize("focusable, takes_text", [(False, True), (True, False)])
    async def test_nothing_is_pressed_for_a_field_that_takes_no_text(
        self, focusable: bool, takes_text: bool
    ):
        page = FakePage()
        page.saves_refs = False
        await page.capture_tree()
        page.focusable, page.takes_text = focusable, takes_text
        assert await page.type_by_ref("@e2", "secret", clear_first=True) is False
        assert not [m for m, _ in page.sent if m.startswith("Input.")]

    @pytest.mark.parametrize("taken, typed", [(True, True), (False, False), (None, True)])
    async def test_typing_fails_when_the_page_did_not_take_the_text(
        self, taken: bool | None, typed: bool
    ):
        """None: the page was left because of the text."""
        page = FakePage()
        page.saves_refs = False
        await page.capture_tree()
        page.text_taken = taken
        assert await page.type_by_ref("@e2", "abc") is typed

    async def test_more_text_needs_a_field_with_the_focus(self):
        page = FakePage()
        page.saves_refs = False
        await page.capture_tree()
        assert await page.insert_text("x") is False
        assert await page.type_by_ref("@e2", "a")
        assert await page.insert_text("b")
        page.next_takes_text = False  # as when the page replaced the field
        assert await page.insert_text("c") is False
        typed = [p["text"] for m, p in page.sent if m == "Input.insertText"]
        assert typed == ["a", "b"]

    async def test_enter_is_pressed_in_the_page(self, monkeypatch: pytest.MonkeyPatch):
        page = FakePage()
        monkeypatch.setattr(page._ref_manager, "load", lambda _path: {})
        await page.capture_tree()
        page.sent.clear()

        assert await page.press_enter()
        assert [(m, p.get("type"), p.get("key")) for m, p in page.sent] == [
            ("Input.dispatchKeyEvent", "keyDown", "Enter"),
            ("Input.dispatchKeyEvent", "keyUp", "Enter"),
        ]


async def test_a_runner_that_does_not_answer_is_not_connected():
    async def hang(_reader: Any, _writer: Any) -> None:
        await asyncio.sleep(5)

    server = await asyncio.start_server(hang, "127.0.0.1", 0)
    capture = RustBackendCapture()
    capture._runner_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    capture._timeout = aiohttp.ClientTimeout(total=0.05)
    assert await capture.connect() is False
    capture._connected = True
    with pytest.raises(RuntimeError, match="Failed to reach runner"):
        await capture.capture_tree()
    assert not capture.is_connected()
    await capture.disconnect()
    server.close()


async def test_leaving_the_runner_keeps_the_connection_its_clients_share(
    monkeypatch: pytest.MonkeyPatch,
):
    posted: list[str] = []

    async def post(_self: Any, path: str, json: Any = None) -> dict[str, Any]:
        posted.append(path)
        return {"connected": True}

    monkeypatch.setattr(RustBackendCapture, "_post", post)
    capture = RustBackendCapture()
    assert await capture.connect()
    posted.clear()
    await capture.disconnect()
    assert posted == []
    assert not capture.is_connected()


def connected_runner() -> RustBackendCapture:
    capture = RustBackendCapture()
    capture._connected = True
    return capture


class TestRunnerQuery:
    @pytest.fixture
    def posted(self, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
        posted: list[Any] = []

        async def post(_self: Any, _path: str, json: Any = None) -> dict[str, Any]:
            posted.append(json)
            return {"nodes": [{"ref_id": "@e1", "name": "OK"}, {"ref_id": "@e2", "name": "ok"}]}

        monkeypatch.setattr(RustBackendCapture, "_post", post)
        return posted

    @pytest.mark.parametrize(
        "selector",
        [
            {"value": "x"},
            {"automation_id": "x"},
            {"ancestor": {"role": "dialog"}},
            {"max_depth": 2},
            {"is_interactive": False},
            {"name": "ok", "case_sensitive": False},
            {"role": ["button", "link"]},
        ],
    )
    async def test_refuses_what_the_runner_cannot_filter_by(
        self, posted: list[Any], selector: dict[str, Any]
    ):
        with pytest.raises(ValueError, match="cannot filter by"):
            await connected_runner().find_nodes(AccessibilitySelector(**selector))
        assert posted == []

    async def test_sends_what_it_can_filter_by(self, posted: list[Any]):
        selector = AccessibilitySelector(
            role=[AccessibilityRole.BUTTON], name_contains="O", is_interactive=True
        )
        nodes = await connected_runner().find_nodes(selector)
        assert posted == [
            {"interactive_only": True, "role": "button", "label_contains": "O"}
        ]
        assert [n.name for n in nodes] == ["OK"]

    async def test_a_part_of_the_name_keeps_the_case_of_the_whole(self, posted: list[Any]):
        for name, found in (("ok", ["ok"]), ("Ok", [])):
            selector = AccessibilitySelector(name=name, name_contains="k")
            nodes = await connected_runner().find_nodes(selector)
            assert [n.name for n in nodes] == found


class TestPageTree:
    @pytest.mark.parametrize("value, text", [(5, "5"), (0, "0"), ("", None), ("a", "a")])
    async def test_a_value_may_be_a_number(self, value: Any, text: str | None):
        page = FakePage()
        page.nodes[1]["value"] = {"value": value}
        assert (await page.capture_tree()).root.children[0].value == text

    async def test_the_elements_of_its_frames_are_in_the_tree(self):
        page = FakePage()
        page.saves_refs = False
        page.nodes = [
            ax("1", "RootWebArea", children=["2", "3"], dom_id=1),
            ax("2", "Iframe", dom_id=20),
            ax("3", "Iframe", dom_id=30),
        ]
        # Node ids repeat between frames. 21 is a frame inside 20, 40 is not
        # shown, and 30 shows a frame that the page did not list.
        page.child_frames = {
            "20": [ax("1", "RootWebArea", children=["2", "3"], dom_id=5),
                   ax("2", "button", "Inside", dom_id=6), ax("3", "Iframe", dom_id=21)],
            "21": [ax("1", "RootWebArea", children=["2"], dom_id=7), ax("2", "button", "Deep", dom_id=8)],
            "40": [ax("1", "button", "Hidden", dom_id=9)],
            "left": [],
        }  # fmt: skip
        root = (await page.capture_tree()).root
        [first] = root.children[0].children
        [deep] = first.children[1].children[0].children
        assert (first.children[0].name, deep.name) == ("Inside", "Deep")
        assert page.is_partial
        assert await page.click_by_ref(deep.ref)
        assert page.pressed() == [805]

    async def test_text_has_its_role_and_no_duplicate_lines(self):
        page = FakePage()
        page.nodes = [
            ax("1", "heading", children=["2"]),
            ax("2", "StaticText", "Title", children=["3"]),
            ax("3", "InlineTextBox", "Title"),
        ]
        [text] = (await page.capture_tree()).root.children
        assert (text.role, text.name) == (AccessibilityRole.STATIC_TEXT, "Title")
        assert text.children == []

    async def test_an_element_keeps_its_identity_when_its_ref_changes(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        page = FakePage()
        monkeypatch.setattr(page._ref_manager, "load", lambda _path: {})
        await page.capture_tree()
        a, b = [await page.get_identity_by_ref(ref) for ref in ("@e2", "@e3")]
        page.nodes[0]["childIds"] = ["3", "2"]
        await page.capture_tree()
        assert await page.get_identity_by_ref("@e2") == b != a
        assert await page.get_identity_by_ref("@e3") == a
        page.documents["page"] = "second"
        await page.capture_tree()
        assert await page.get_identity_by_ref("@e3") != a
        page.documents.clear()
        page.nodes[1]["name"]["value"] = "Another"
        await page.capture_tree()
        assert await page.get_identity_by_ref("@e3") != a


class TestConnection:
    @pytest.mark.parametrize("saves", [True, False])
    async def test_names_reach_the_disk_only_when_refs_are_saved(
        self, tmp_path: Path, saves: bool
    ):
        capture = CDPAccessibilityCapture()
        capture._persistence_dir = tmp_path
        capture._ws_url = "ws://page"
        capture.saves_refs = saves
        capture._ref_manager.assign_refs(button("typed text"))
        await capture.disconnect()
        assert len(list(tmp_path.iterdir())) == int(saves)

    @pytest.mark.parametrize("answer", [(500, []), (200, []), (200, [{"type": "page"}])])
    async def test_a_page_connection_that_fails_closes_its_http_session(
        self, monkeypatch: pytest.MonkeyPatch, answer: tuple[int, list[Any]]
    ):
        opened: list[Any] = []

        class Response:
            status = answer[0]

            async def json(self) -> list[Any]:
                return answer[1]

            async def __aenter__(self) -> Any:
                return self

            async def __aexit__(self, *_: Any) -> None:
                pass

        class Session:
            def __init__(self) -> None:
                self.closed = False
                opened.append(self)

            def get(self, _url: str) -> Response:
                return Response()

            async def close(self) -> None:
                self.closed = True

        monkeypatch.setattr(aiohttp, "ClientSession", Session)
        assert await CDPAccessibilityCapture().connect() is False
        assert [session.closed for session in opened] == [True]

    async def test_a_lost_page_connection_is_released_before_a_new_one(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        capture = CDPAccessibilityCapture()
        closed: list[str] = []

        async def close() -> None:
            closed.append("old session")

        async def close_new() -> None:
            closed.append("new session")

        # The new session cannot reach the browser: it has no get()
        capture._session = SimpleNamespace(close=close)
        monkeypatch.setattr(
            aiohttp, "ClientSession", lambda: SimpleNamespace(close=close_new)
        )
        assert await capture.connect() is False
        assert closed == ["old session", "new session"]

    async def test_a_click_that_opens_an_alert_was_sent(self):
        class Socket:
            closed = False

            def __init__(self) -> None:
                self.events: asyncio.Queue[Any] = asyncio.Queue()
                self.sent: list[Any] = []

            async def close(self) -> None:
                self.closed = True

            async def send_json(self, message: Any) -> None:
                self.sent.append(message.get("params", {}).get("type"))
                if self.sent[-1] == "mousePressed":
                    self.tell({"method": "Page.javascriptDialogOpening"})
                else:
                    self.tell({"id": message["id"], "result": {}})

            def tell(self, data: Any) -> None:
                text = aiohttp.WSMsgType.TEXT
                self.events.put_nowait(SimpleNamespace(type=text, data=json.dumps(data)))

            def __aiter__(self) -> Any:
                return self

            async def __anext__(self) -> Any:
                return await self.events.get()

        socket = Socket()
        page = CdpConnection(socket)
        await page.start()
        socket.sent.clear()
        mouse = "Input.dispatchMouseEvent"
        await page.send(mouse, {"type": "mousePressed"}, timeout=1)
        await page.send(mouse, {"type": "mouseReleased"}, timeout=1)
        with pytest.raises(RuntimeError, match="open dialog"):
            await page.send("Page.getFrameTree")
        assert socket.sent == ["mousePressed"]

        socket.tell({"method": "Page.javascriptDialogClosed"})
        await asyncio.sleep(0.01)
        await page.send(mouse, {"type": "mouseMoved"}, timeout=1)
        await page.close()

    @pytest.mark.parametrize("when", ["set up", "waited for", "about to be waited for"])
    async def test_a_crash_ends_the_wait_for_a_frame(self, when: str):
        """Also one that the browser tells of right after its last answer."""
        socket = FrameSocket()
        connection = CdpConnection(socket)
        await connection.start()
        is_set_up = when == "set up"
        if not is_set_up:
            socket.unanswered.add("Accessibility.enable")
        socket.sent.clear()
        socket.attach("dead")
        last = "Target.setAutoAttach" if is_set_up else "Accessibility.enable"
        async with asyncio.timeout(20):
            while last not in socket.sent:
                await asyncio.sleep(0)
        [dead] = connection.frame_sessions
        waiting = asyncio.create_task(connection.wait_until_ready(dead, 60))
        if when == "waited for":
            await asyncio.sleep(0.01)
        socket.unanswered.add("Accessibility.enable")
        socket.tell({"method": "Inspector.targetCrashed", "sessionId": "dead"})
        with pytest.raises(RuntimeError, match="does not answer"):
            async with asyncio.timeout(20):
                await waiting
        await asyncio.sleep(0.01)
        assert not dead.is_answering
        assert dead.reviving

        socket.unanswered.clear()
        socket.answer_late()
        await asyncio.wait([dead.reviving], timeout=20)
        assert dead.is_answering
        await connection.close()

    @pytest.mark.parametrize("event", ["Target.detachedFromTarget", "Inspector.targetCrashed"])
    async def test_a_press_while_a_frame_ends(self, event: str):
        """The browser never answers for a frame that closed. A crash fails nothing: the
        press may be with another frame, which answers yet."""
        socket = FrameSocket()
        connection = CdpConnection(socket)
        await connection.start()
        socket.attach("closing")
        await asyncio.sleep(0.01)
        [closing] = connection.frame_sessions
        await connection.wait_until_ready(closing, 1)
        mouse = "Input.dispatchMouseEvent"
        socket.unanswered.add(mouse)
        pressing = asyncio.create_task(connection.send(mouse, {"type": "mousePressed"}))
        await asyncio.sleep(0.01)
        assert not pressing.done()
        if event == "Inspector.targetCrashed":
            socket.tell({"method": event, "sessionId": "closing"})
            await asyncio.sleep(0.01)
            assert not pressing.done()
            socket.unanswered.clear()
            socket.answer_late()
        else:
            socket.tell({"method": event, "params": {"sessionId": "closing"}})
        async with asyncio.timeout(20):
            await pressing
        await connection.close()

    async def test_the_end_of_a_frame_ends_what_was_asked_of_it(self):
        socket = FrameSocket()
        connection = CdpConnection(socket)
        socket.unanswered.add("DOM.getDocument")
        await connection.start()
        socket.attach("worker", kind="worker")
        socket.attach("outer")
        socket.attach("inner", sessionId="outer")
        await asyncio.sleep(0.01)
        [outer, inner] = connection.frame_sessions
        assert (outer.parent, inner.parent) == (connection.page, outer)
        await connection.wait_until_ready(inner, 1)
        assert connection.session_of("frame inner") is inner

        asked = [
            asyncio.create_task(connection.send("DOM.getDocument", session=session, timeout=5))
            for session in (outer, inner)
        ]
        await asyncio.sleep(0.01)
        socket.tell({"method": "Target.detachedFromTarget", "params": {"sessionId": "outer"}})
        async with asyncio.timeout(1):
            answers = await asyncio.gather(*asked, return_exceptions=True)
        assert ["frame is gone" in str(answer) for answer in answers] == [True, True]
        with pytest.raises(RuntimeError, match="frame is gone"):
            await connection.send("DOM.getDocument", session=inner)
        with pytest.raises(RuntimeError, match="frame is gone"):
            connection.session_of("frame inner")
        await connection.close()

    async def test_a_frame_that_came_back_is_asked_in_its_newest_process(self):
        socket = FrameSocket()
        connection = CdpConnection(socket)
        await connection.start()
        socket.attach("old", frame="F")
        socket.attach("new", frame="F")
        await asyncio.sleep(0.01)
        assert connection.session_of("F").id == "new"
        await connection.close()

    async def test_closing_ends_the_wait_for_a_silent_frame(self):
        socket = FrameSocket()
        connection = CdpConnection(socket)
        await connection.start()
        socket.unanswered.add("Accessibility.enable")
        socket.attach("dead")
        await asyncio.sleep(0.01)
        [dead] = connection.frame_sessions
        waiting = dead.reviving
        assert waiting and not waiting.done()
        await connection.close()
        assert waiting.done()

    async def test_a_silent_frame_is_asked_again_once_it_answers(self):
        socket = FrameSocket()
        connection = CdpConnection(socket)
        await connection.start()
        socket.attach("slow")
        await asyncio.sleep(0.01)
        [slow] = connection.frame_sessions
        socket.unanswered |= {"DOM.getDocument", "Page.getFrameTree"}
        with pytest.raises(RuntimeError, match="timeout"):
            await connection.send("DOM.getDocument", session=slow, timeout=0.01)
        await asyncio.sleep(0.01)
        socket.unanswered.clear()
        with pytest.raises(RuntimeError, match="does not answer"):
            await connection.send("DOM.getDocument", session=slow)
        await asyncio.sleep(0.01)
        assert not slow.is_answering
        socket.answer_late()
        await asyncio.sleep(0.01)
        assert slow.is_answering
        assert await connection.send("DOM.getDocument", session=slow) == {}
        await connection.close()

    async def test_only_a_frame_that_is_slow_gets_more_time(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(cdp_connection, "_LONGEST_READ_S", 8.0)
        socket = FrameSocket()
        connection = CdpConnection(socket)
        await connection.start()
        socket.attach("slow")
        await until(lambda: connection.frame_sessions)
        [slow] = connection.frame_sessions
        await until(lambda: slow.is_ready and not slow.reviving)
        assert slow.read_limit == 3
        socket.unanswered |= {"DOM.getDocument", "Page.getFrameTree"}
        for at_least in (6, 8):  # twice as long, up to the longest
            with pytest.raises(RuntimeError, match="timeout"):
                await connection.send("DOM.getDocument", session=slow, timeout=0.01)
            await until(lambda: socket.sent[-1] == "Page.getFrameTree")
            socket.answer_late()
            await until(lambda: slow.is_answering)
            assert at_least <= slow.read_limit <= 8

        monkeypatch.setattr(cdp_connection, "_LONGEST_READ_S", 0.05)
        with pytest.raises(RuntimeError, match="timeout"):
            await connection.send("DOM.getDocument", session=slow, timeout=0.01)
        await until(lambda: slow.read_limit == 3)
        assert not slow.is_answering
        monkeypatch.setattr(cdp_connection, "_LONGEST_READ_S", 8.0)
        socket.unanswered.clear()
        await until(lambda: slow.is_answering)
        assert slow.read_limit == 3
        await connection.close()

    async def test_a_frame_that_is_quick_again_gets_less_time(self):
        session = CdpSession("slow", "frame", None)
        session.allow_for(12)
        assert session.read_limit == 24
        limits = []
        for _ in range(4):
            session.allow_for(0.01)
            limits.append(session.read_limit)
        assert limits == [12, 6, 3, 3]

    async def test_a_disconnect_that_is_cancelled_closes_the_socket(self):
        class Blocked(FrameSocket):
            async def send_json(self, message: Any) -> None:
                await asyncio.Event().wait()

        socket = Blocked()
        capture = CDPAccessibilityCapture()
        connection = capture._connection = CdpConnection(socket)
        connection._receiving = asyncio.create_task(connection._receive())
        connection.tell("Runtime.releaseObject", {"objectId": "a"}, connection.page)
        disconnecting = asyncio.create_task(capture.disconnect())
        await asyncio.sleep(0.01)
        disconnecting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await disconnecting
        assert socket.closed
        assert not capture.is_connected()

    async def test_what_was_told_is_sent_before_the_connection_closes(self):
        socket = FrameSocket()
        connection = CdpConnection(socket)
        await connection.start()
        connection.tell("Runtime.releaseObject", {"objectId": "a"}, connection.page)
        await connection.close()
        assert "Runtime.releaseObject" in socket.sent

    async def test_a_command_fails_at_once_when_the_connection_is_lost(self):
        class Socket:
            closed = False

            async def send_json(self, _message: Any) -> None:
                self.closed = True

            def __aiter__(self) -> Any:
                return self

            async def __anext__(self) -> Any:
                while not self.closed:
                    await asyncio.sleep(0)
                raise StopAsyncIteration

        page = CdpConnection(Socket())
        with pytest.raises(RuntimeError, match="connection was lost"):
            await page.start()
        assert not page.is_open

    async def test_a_socket_that_is_closing_is_a_lost_connection(self):
        """It is not closed yet, but takes nothing any more."""

        class Closing(FrameSocket):
            async def send_json(self, message: Any) -> None:
                raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")

        capture = CDPAccessibilityCapture()
        connection = capture._connection = CdpConnection(Closing())
        with pytest.raises(RuntimeError, match="connection was lost"):
            await connection.send("DOM.getDocument")
        assert not capture.is_connected()

    @pytest.mark.parametrize(
        "last, is_written, is_clicked",
        [
            ("mousePressed", False, False),
            ("mousePressed", True, True),
            ("mouseReleased", False, True),
            ("mouseReleased", True, True),
        ],
    )
    async def test_a_press_that_was_sent_counts_when_the_connection_ends(
        self, last: str, is_written: bool, is_clicked: bool
    ):
        class Ending(FrameSocket):
            async def send_json(self, message: Any) -> None:
                if message.get("params", {}).get("type") != last:
                    await super().send_json(message)
                elif is_written:
                    self.events.put_nowait(None)
                else:
                    raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")

            async def __anext__(self) -> Any:
                if (event := await self.events.get()) is None:
                    raise StopAsyncIteration
                return event

        capture = CDPAccessibilityCapture()
        capture._connection = CdpConnection(Ending())
        await capture._connection.start()
        async with asyncio.timeout(20):
            if is_clicked:
                await capture._press(1, 1)
            else:
                with pytest.raises(RuntimeError, match="connection was lost"):
                    await capture._press(1, 1)
        assert not capture.is_connected()
        await capture.disconnect()

    async def test_a_runner_capture_that_fails_is_no_longer_connected(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        async def post(_self: Any, path: str, json: Any = None) -> dict[str, Any]:
            if path == "/a11y/capture":
                raise RuntimeError("Runner API error 400: not connected")
            return {"connected": True}

        monkeypatch.setattr(RustBackendCapture, "_post", post)
        capture = RustBackendCapture()
        assert await capture.connect()
        with pytest.raises(RuntimeError, match="not connected"):
            await capture.capture_tree()
        assert not capture.is_connected()
