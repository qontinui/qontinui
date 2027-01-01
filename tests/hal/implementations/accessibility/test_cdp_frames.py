"""Frames of other sites, which Chromium runs in processes of their own.

The pages come from a local server under several host names, each a site to the browser.
Playwright only names the browser, as it halts new frames of other sites for a moment.
The tab is driven without the library's own code, which could hide its faults.
"""

import asyncio
import base64
import contextlib
import io
import itertools
import json
import socket
import time
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiohttp
import psutil
import pytest
import pytest_asyncio
from aiohttp import web
from PIL import Image, ImageChops
from playwright.async_api import async_playwright
from qontinui_schemas.accessibility import (
    AccessibilityCaptureOptions,
    AccessibilityConfig,
    AccessibilityNode,
    AccessibilityRole,
)

from qontinui.action_executors import DelegatingActionExecutor
from qontinui.config import Action
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.config.models.nesting import ActionIndex
from qontinui.hal import config as hal_config
from qontinui.hal.config import HALConfig
from qontinui.hal.implementations.accessibility.cdp_capture import CDPAccessibilityCapture
from qontinui.mock.mock_mode_manager import MockModeManager
from tests.real_browser import chosen_port

# One browser serves all tests, as starting and closing it is slow
pytestmark = pytest.mark.asyncio(loop_scope="module")

GO = "<button id=go>Go</button>"
FAR = "<div style='height:3000px'></div>"
RECORD = """<!doctype html><script>
window.clicked = [];
addEventListener("click", e => clicked.push(e.target.id || e.target.nodeName), true);
</script>"""


ATTACH = {
    "autoAttach": True,
    "waitForDebuggerOnStart": False,
    "flatten": True,
    "filter": [{"type": "iframe"}],
}

# Runs a script in the window that shows an address, if this process can reach it
IN_WINDOW = """((address, script) => {
  const windows = [window];
  for (const shown of windows) {
    for (let i = 0; i < shown.length; i++) windows.push(shown[i]);
    try {
      if (shown.location.href !== address || shown.document.readyState !== "complete") continue;
    } catch { continue; }
    return [shown.eval(script) ?? null];
  }
  return null;
})(%s, %s)"""


def frame(site: str, style: str = "", **attributes: str) -> str:
    more = " ".join(f"{name}='{value}'" for name, value in attributes.items())
    return f"<iframe src='{site}://' style='{style}' {more}></iframe>"


def in_element(kind: str, site: str) -> str:
    return {
        "iframe": frame(site),
        "iframe role=img": frame(site, role="img"),
        "object": f"<object type=text/html data='{site}://' style='width:400px'></object>",
        "embed": f"<embed type=text/html src='{site}://' style='width:400px'>",
    }[kind]


class Web:
    """Serves one page per name. The part of a name before the dot is its site."""

    def __init__(self, port: int) -> None:
        self.pages: dict[str, str] = {}
        self._port = port
        # Pages that ask for "held" in their main thread stand still until this is set
        self.go_on = asyncio.Event()
        self.is_held = asyncio.Event()

    def url(self, name: str) -> str:
        site, _, path = name.partition(".")
        return f"http://{site}.localhost:{self._port}/{path}"

    async def answer(self, request: web.Request) -> web.Response:
        if request.path == "/held":
            self.is_held.set()
            await self.go_on.wait()
            return web.Response()
        site = request.host.partition(".")[0]
        name = f"{site}.{request.path[1:]}".rstrip(".")
        if name not in self.pages:
            return web.Response(status=404)
        html = self.pages[name]
        for other in self.pages:
            html = html.replace(f"'{other}://'", f"'{self.url(other)}'")
        headers = {"X-Frame-Options": "DENY"} if name == "closed" else {}
        if name.endswith("js"):
            return web.Response(text=html, content_type="text/javascript")
        return web.Response(text=RECORD + html, content_type="text/html", headers=headers)


class DevTools:
    """The least that drives a page and the processes of its frames."""

    def __init__(self, wire: aiohttp.ClientWebSocketResponse) -> None:
        self._wire = wire
        self._numbers = itertools.count(1)
        self._due: dict[int, asyncio.Future[dict[str, Any]]] = {}
        # The page itself, then the frames of other sites
        self.processes: list[str | None] = [None]
        # Of a frame, once the browser tells that its process is gone
        self.gone: asyncio.Queue[str | None] = asyncio.Queue()
        self._listening = asyncio.create_task(self._listen())

    async def begin(self) -> None:
        await self.command("Target.setAutoAttach", ATTACH)

    async def end(self) -> None:
        self._listening.cancel()
        await asyncio.gather(self._listening, return_exceptions=True)
        await self._wire.close()

    async def command(
        self, method: str, params: dict[str, Any] | None = None, process: str | None = None
    ) -> dict[str, Any]:
        number = next(self._numbers)
        self._due[number] = asyncio.get_running_loop().create_future()
        await self._post(number, method, params, process)
        answer = await self._due[number]
        if "error" in answer:
            raise LookupError(answer["error"])
        return dict(answer["result"])

    async def _post(self, number: int, method: str, params: Any, process: str | None) -> None:
        to = {} if process is None else {"sessionId": process}
        await self._wire.send_json({"id": number, "method": method, "params": params or {}, **to})

    async def _listen(self) -> None:
        async for message in self._wire:
            data = json.loads(message.data)
            if (due := self._due.get(data.get("id"))) and not due.done():
                due.set_result(data)
            elif data.get("method") == "Target.attachedToTarget":
                process = data["params"]["sessionId"]
                self.processes.append(process)
                await self._post(next(self._numbers), "Target.setAutoAttach", ATTACH, process)
            elif data.get("method") == "Target.detachedFromTarget":
                self.processes.remove(data["params"]["sessionId"])
            elif data.get("method") == "Inspector.targetCrashed":
                self.gone.put_nowait(data.get("sessionId"))


class Tab:
    """A tab, driven over a connection of its own beside that of the capture."""

    def __init__(self, devtools: DevTools, port: int, served: Web, refs: Path) -> None:
        self.devtools = devtools
        self.port = port
        self.web = served
        self.capture = CDPAccessibilityCapture()
        self.capture._persistence_dir = refs

    async def show(self, **pages: str) -> None:
        """Go to the page of that name, with the others for its frames."""
        self.web.pages = {name.replace("__", "."): html for name, html in pages.items()}
        await self.devtools.command("Page.navigate", {"url": self.web.url("page")})
        await self.ask("page", "1")
        assert await self.capture.connect(port=self.port)

    async def go_to(self, name: str) -> None:
        """Let the frame of the page show another page."""
        address = json.dumps(self.web.url(name))
        await self.ask(
            "page",
            "{ const shown = document.querySelector('iframe, object, embed');"
            f"shown[shown.nodeName === 'OBJECT' ? 'data' : 'src'] = {address} }}",
        )
        await self.ask(name, "1")

    async def halt(self, name: str) -> None:
        """Let the process that shows a page stand still, until the web goes on."""
        await self.ask(
            name,
            "setTimeout(() => { const held = new XMLHttpRequest();"
            "held.open('GET', '/held', false); held.send(); })",
        )
        await asyncio.sleep(0.2)

    async def nodes(self) -> list[AccessibilityNode]:
        nodes = [(await self.capture.capture_tree()).root]
        for node in nodes:
            nodes.extend(node.children)
        return nodes

    async def refs(self, name: str = "Go") -> list[str]:
        """Read the page, and get the refs of its controls of that name."""
        return [
            node.ref
            for node in await self.nodes()
            if node.name == name and node.role != AccessibilityRole.STATIC_TEXT
        ]

    async def wait_for(self, name: str = "Go") -> str:
        """Read the page until it has one control of that name, as FIND does."""
        async with asyncio.timeout(20):
            while len(refs := await self.refs(name)) != 1:
                await asyncio.sleep(0.05)
        return refs[0]

    async def ask(self, name: str, script: str) -> Any:
        """Run a script in the frame that shows a page, once it is loaded."""
        expression = IN_WINDOW % (json.dumps(self.web.url(name)), json.dumps(script))
        async with asyncio.timeout(20):
            while True:
                asked = [
                    asyncio.create_task(self._ask_one(expression, process))
                    for process in self.devtools.processes
                ]
                try:
                    # One that stands still does not answer
                    for answer in asyncio.as_completed(asked, timeout=2):
                        if value := await answer:
                            return value[0]
                except TimeoutError:
                    pass
                finally:
                    for task in asked:
                        task.cancel()
                await asyncio.sleep(0.05)

    async def _ask_one(self, expression: str, process: str | None) -> Any:
        params = {"expression": expression, "returnByValue": True}
        try:
            answer = await self.devtools.command("Runtime.evaluate", params, process)
        except LookupError:
            return None  # the frame is being replaced
        assert "exceptionDetails" not in answer, answer
        return answer["result"].get("value")

    async def clicked(self, name: str) -> list[str]:
        return list(await self.ask(name, "clicked"))


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def chromium(tmp_path_factory: pytest.TempPathFactory) -> AsyncIterator[int]:
    """Start a browser of our own, and get the port it chose."""
    async with async_playwright() as playwright:
        program = playwright.chromium.executable_path
    profile = tmp_path_factory.mktemp("profile")
    process = await asyncio.create_subprocess_exec(
        program,
        "--headless",
        "--no-sandbox",
        "--no-first-run",
        "--window-size=1280,800",
        "--site-per-process",
        "--remote-debugging-port=0",
        f"--user-data-dir={profile}",
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(60):
            while (port := chosen_port(profile)) is None:
                assert process.returncode is None, "The browser did not start"
                await asyncio.sleep(0.1)
            # It answers before it has opened its first tab, which the first test has to close
            async with aiohttp.ClientSession() as session:
                while not await pages_of(session, f"http://127.0.0.1:{port}/json"):
                    await asyncio.sleep(0.05)
        yield port
    finally:
        if process.returncode is None:
            process.terminate()
        await process.wait()


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def served() -> AsyncIterator[Web]:
    with socket.socket() as listening:
        listening.bind(("127.0.0.1", 0))
        served = Web(listening.getsockname()[1])
        app = web.Application()
        app.router.add_get("/{path:.*}", served.answer)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.SockSite(runner, listening).start()
        yield served
        await runner.cleanup()


async def pages_of(session: aiohttp.ClientSession, tabs: str) -> list[str]:
    async with session.get(tabs) as answer:
        return [target["id"] for target in await answer.json() if target["type"] == "page"]


@pytest_asyncio.fixture(loop_scope="module")
async def tab(chromium: int, served: Web, tmp_path: Path) -> AsyncIterator[Tab]:
    tabs = f"http://127.0.0.1:{chromium}/json"
    async with aiohttp.ClientSession() as session:
        async with session.put(f"{tabs}/new") as answer:
            opened = await answer.json()
        # The browser's first tab, or that of the test before; it ends without any
        async with asyncio.timeout(20):
            while others := [t for t in await pages_of(session, tabs) if t != opened["id"]]:
                for other in others:
                    async with session.get(f"{tabs}/close/{other}"):
                        pass
                await asyncio.sleep(0.02)
        devtools = DevTools(
            await session.ws_connect(opened["webSocketDebuggerUrl"], max_msg_size=0)
        )
        await devtools.begin()
        served.go_on.clear()
        served.is_held.clear()
        tab = Tab(devtools, chromium, served, tmp_path)
        try:
            yield tab
        finally:
            served.go_on.set()
            await tab.capture.disconnect()
            await devtools.end()


NESTED = {
    "page": f"<p>Shop</p>{frame('shop')}",
    "shop": f"<p>Bank</p>{frame('bank')}",
}
# Where the control is, and the pages around it
PLACES: dict[str, tuple[str, dict[str, str]]] = {
    "in a frame": ("shop", {"page": frame("shop")}),
    "two sites deep": ("bank", NESTED),
    "back on the site of the page": ("page.inner", {**NESTED, "bank": frame("page.inner")}),
    "in a frame of the frame's own site": (
        "shop.inner",
        {"page": frame("shop"), "shop": frame("shop.inner", "border:7px solid")},
    ),
    "in a frame of a frame of the page's own site": (
        "shop",
        {"page": frame("page.inner", "padding:9px"), "page.inner": frame("shop")},
    ),
    "in a frame with a border": (
        "shop",
        {"page": frame("shop", "border:solid; border-width:11px 3px 5px 40px; padding:30px 2px")},
    ),
    "in scaled frames": (
        "bank",
        {
            "page": frame("shop", "transform:scale(.5); border:9px solid"),
            "shop": frame("bank", "transform:scale(1.5); margin:60px; border:5px solid"),
        },
    ),
    "in a turned frame": (
        "shop",
        {"page": frame("shop", "transform:rotate(180deg); border:solid; border-width:3px 30px")},
    ),
    "out of view": (
        "bank",
        {
            "page": f"{FAR}{frame('shop', 'border:20px solid')}{FAR}",
            "shop": f"{FAR}{frame('bank', 'border:20px solid')}{FAR}",
        },
    ),
    "in a frame taller than the window": (
        "shop",
        {"page": f"{FAR}{frame('shop', 'height:6000px')}{FAR}"},
    ),
    "in an object element": (
        "shop",
        {"page": in_element("object", "shop")},
    ),
    "in an embed element": (
        "shop",
        {"page": in_element("embed", "shop")},
    ),
    "in a frame without a role": ("shop", {"page": frame("shop", role="presentation")}),
}
AT = pytest.mark.parametrize("name, others", PLACES.values(), ids=PLACES)


def show(tab: Tab, name: str, others: dict[str, str], html: str) -> Any:
    pages = {**others, name: html}
    return tab.show(**{key.replace(".", "__"): value for key, value in pages.items()})


@AT
async def test_an_element_is_clicked(tab: Tab, name: str, others: dict[str, str]):
    await show(tab, name, others, f"{FAR}{GO}<button id=other>Other</button>{FAR}")
    [ref] = await tab.refs()
    assert not tab.capture.is_partial
    # Pressing in a turned frame is refused, as in one of the page's own site
    is_turned = "rotate" in others["page"]
    assert await tab.capture.click_by_ref(ref) is not is_turned
    assert await tab.clicked(name) == ([] if is_turned else ["go"])
    assert await tab.clicked("page") == []


@AT
async def test_bounds_are_those_in_the_page(tab: Tab, name: str, others: dict[str, str]):
    style = "background:rgb(255,0,255); color:transparent; border:0; padding:0; width:60px"
    await show(tab, name, others, f"<button id=go style='{style}; height:30px'>Go</button>")
    [ref] = await tab.refs()
    await tab.capture.click_by_ref(ref)  # scrolls to it
    bounds = await tab.capture.get_bounds_by_ref(ref)
    assert bounds
    data = (await tab.devtools.command("Page.captureScreenshot"))["data"]
    picture = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    red, green, blue = picture.split()
    seen = ImageChops.multiply(ImageChops.multiply(red, blue), ImageChops.invert(green))
    box = seen.point(lambda value: 255 * (value > 200)).getbbox()
    assert box
    mine = (bounds.x, bounds.y, bounds.x + bounds.width, bounds.y + bounds.height)
    assert mine == pytest.approx(box, abs=2)


@AT
async def test_a_field_gets_the_text_and_enter(tab: Tab, name: str, others: dict[str, str]):
    field = "<input aria-label=Go value=old onkeydown='window.key = event.key'>"
    await show(tab, name, others, field)
    [ref] = await tab.refs()
    assert await tab.capture.type_by_ref(ref, "new", clear_first=True)
    assert await tab.capture.insert_text("er")
    assert await tab.capture.press_enter()
    held = await tab.ask(name, "[document.querySelector('input').value, window.key]")
    assert held == ["newer", "Enter"]


async def test_equal_node_numbers_are_told_apart(tab: Tab):
    from qontinui.hal.implementations.accessibility.cdp_frames import DomNode

    def buttons(name: str) -> str:
        return "".join(f"<button id={name}{i} aria-label={name}{i}></button>" for i in range(300))

    # A site that no other test uses, so that its process starts to count anew
    await tab.show(page=frame("fresh") + buttons("p"), fresh=buttons("f"))
    by_name = {node.name: node for node in await tab.nodes() if node.role.value == "button"}
    numbers: dict[str, dict[int, str]] = {"p": {}, "f": {}}
    for name, node in by_name.items():
        assert name and node.automation_id
        dom_node = DomNode.parse(node.automation_id)
        assert (dom_node.root is None) == (name[0] == "p")
        numbers[name[0]][dom_node.number] = name
    both = numbers["p"].keys() & numbers["f"].keys()
    assert both
    number = min(both)
    in_page, in_frame = numbers["p"][number], numbers["f"][number]

    identities = [
        await tab.capture.get_identity_by_ref(by_name[name].ref) for name in (in_page, in_frame)
    ]
    assert identities[0] != identities[1]
    assert await tab.capture.click_by_ref(by_name[in_frame].ref)
    assert (await tab.clicked("page"), await tab.clicked("fresh")) == ([], [in_frame])
    assert await tab.capture.click_by_ref(by_name[in_page].ref)
    assert (await tab.clicked("page"), await tab.clicked("fresh")) == ([in_page], [in_frame])


async def test_a_ref_in_a_frame_names_the_node_it_acts_on(tab: Tab):
    controls = f"{GO}<a href='#'>Link</a><input aria-label=Name><p>Text</p>"
    await show(tab, *PLACES["two sites deep"], controls)
    with_ref = [node for node in await tab.nodes() if node.ref]
    mapped = {ref: str(node) for ref, node in tab.capture._ref_to_backend_node_id.items()}
    assert mapped == {node.ref: node.automation_id for node in with_ref}
    in_frames = [name for name in mapped.values() if "@" in name]
    assert len(in_frames) >= 5


async def test_an_identity_outlives_the_connection(tab: Tab):
    await show(tab, *PLACES["two sites deep"], GO)
    [ref] = await tab.refs()
    before = await tab.capture.get_identity_by_ref(ref)
    assert await tab.capture.connect(port=tab.port)
    [ref] = await tab.refs()
    assert before and await tab.capture.get_identity_by_ref(ref) == before


async def test_an_element_covered_by_the_page_is_not_clicked(tab: Tab):
    cover = "<div style='position:fixed; inset:0'></div>"
    await tab.show(page=frame("shop") + cover, shop=GO)
    [ref] = await tab.refs()
    assert await tab.capture.click_by_ref(ref) is False
    assert (await tab.clicked("page"), await tab.clicked("shop")) == ([], [])


async def test_a_dialog_of_a_frame_ends_the_click(tab: Tab):
    await tab.show(page=frame("shop"), shop="<button onclick='alert(1)'>Go</button>")
    [ref] = await tab.refs()
    async with asyncio.timeout(10):
        assert await tab.capture.click_by_ref(ref)
        with pytest.raises(RuntimeError, match="open dialog"):
            await tab.capture.capture_tree()


async def test_a_frame_added_later_is_read(tab: Tab):
    await tab.show(page="<p>Empty</p>", shop=frame("bank"), bank=GO)
    assert await tab.refs() == []
    await tab.ask("page", "document.body.append(document.createElement('iframe'))")
    await tab.go_to("shop")
    assert await tab.capture.click_by_ref(await tab.wait_for())
    assert await tab.clicked("bank") == ["go"]


def while_reading(
    tab: Tab,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[], Any],
    after: str = "Accessibility.getFullAXTree",
    times: int = 1,
) -> None:
    """Make a change after so many answers to a command; the page is read last."""
    connection = tab.capture._cdp
    send = connection.send
    answers = itertools.count(1)

    async def changed(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        answer = await send(method, params, **options)
        if method == after and next(answers) == times:
            monkeypatch.setattr(connection, "send", send)
            await change()
        return answer

    monkeypatch.setattr(connection, "send", changed)


async def test_a_frame_removed_while_the_page_is_read_does_not_count(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
):
    await tab.show(page=f"<p>Text</p>{frame('shop')}", shop=GO)
    while_reading(
        tab, monkeypatch, lambda: tab.ask("page", "document.querySelector('iframe').remove()")
    )
    assert await tab.refs() == []
    assert not tab.capture.is_partial


@pytest.mark.parametrize("to", ["bank", "page.inner", "shop.inner"])
async def test_an_element_is_gone_when_its_frame_shows_another_page(tab: Tab, to: str):
    await tab.show(page=frame("shop"), shop=GO, bank=GO, page__inner=GO, shop__inner=GO)
    [ref] = await tab.refs()
    await tab.go_to(to)
    assert await tab.capture.click_by_ref(ref) is False
    assert await tab.capture.type_by_ref(ref, "x") is False
    assert await tab.clicked(to) == []
    assert await tab.capture.click_by_ref(await tab.wait_for())
    assert await tab.clicked(to) == ["go"]


@pytest.mark.parametrize(
    "page, closed",
    [
        (f"{frame('shop')}<script>new Worker('page.js://')</script>", ""),
        (frame("shop") + frame("bank", "display:none"), ""),
        (frame("shop") + frame("bank", "visibility:hidden"), ""),
        (frame("shop") + frame("bank", "width:0; height:0; border:0"), ""),
        (frame("shop") + frame("closed"), "x"),
    ],
    ids=["worker", "not displayed", "hidden", "without size", "refuses to be framed"],
)
async def test_the_page_is_read_completely(tab: Tab, page: str, closed: str):
    script = "setInterval(() => 0, 1000)"
    await tab.show(page=page, shop=GO, bank="<p>x</p>", closed=closed, page__js=script)
    assert len(await tab.refs()) == 1
    assert not tab.capture.is_partial


@pytest.fixture
def run(tab: Tab, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    """Run an action on the page of the tab, as the JSON runner does."""
    monkeypatch.setattr(hal_config, "_config", HALConfig(accessibility_backend="none"))
    monkeypatch.setattr(MockModeManager, "_mock_mode", False)
    monkeypatch.setattr(MockModeManager, "_initialized", True)
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", False)
    executor = DelegatingActionExecutor(SimpleNamespace(workflows=[], state_map={}, states=[]))

    async def run(action_type: str, name: str | None, **config: Any) -> bool:
        target = {"type": "accessibility", "cdpPort": tab.port, **config.pop("wanted", {})}
        if name is not None:
            target["name"] = name
        if config.pop("last", False):
            target = {"type": "lastFindResult"}
        if (index := config.pop("index", None)) is not None:
            target = {"type": "resultIndex", "index": index}
        action = Action(id="a", type=action_type, config={"target": target, **config})
        return await asyncio.to_thread(
            lambda: asyncio.run(executor.run_action(action)).success
        )

    async def loop(target: dict[str, Any], body: Action) -> bool:
        collection = {"type": "matches", "target": target}
        over = {"loopType": "FOREACH", "collection": collection, "actions": [body.id]}
        action = Action(id="l", type="LOOP", config={**over, "iteratorVariable": "item"})
        workflow = SimpleNamespace(id="w", name="w", actions=[body, action])
        executor.context.config.action_index = ActionIndex([workflow])
        return await asyncio.to_thread(
            lambda: asyncio.run(executor.run_action(action)).success
        )

    run.loop = loop  # type: ignore[attr-defined]
    yield run
    executor.close()


async def vanishes_only_when_it_is_gone(tab: Tab, run: Callable[..., Any], place: str) -> None:
    name, others = PLACES[place]
    await show(tab, name, others, GO)
    assert await run("VANISH", "Go", maxWaitTime=300) is False
    assert await run("CLICK", "Go")
    assert await tab.clicked(name) == ["go"]
    await tab.ask(name, "document.querySelector('#go').remove()")
    assert await run("VANISH", "Go", maxWaitTime=20_000)


async def test_vanish_sees_an_element_in_a_cross_site_frame(tab: Tab, run: Callable[..., Any]):
    await vanishes_only_when_it_is_gone(tab, run, "two sites deep")


async def test_vanish_sees_an_element_in_a_frame_of_the_page(tab: Tab, run: Callable[..., Any]):
    await vanishes_only_when_it_is_gone(tab, run, "in a frame")


@pytest.mark.parametrize("place", ["in a frame", "in an object element"])
async def test_vanish_waits_for_a_frame_that_does_not_answer(
    tab: Tab, run: Callable[..., Any], place: str
):
    """The frame stands still before the first look at it."""
    await show(tab, *PLACES[place], "<p>Text</p>")
    await tab.capture.disconnect()
    await tab.halt("shop")
    assert await run("VANISH", "Go", maxWaitTime=300) is False
    tab.web.go_on.set()
    assert await run("VANISH", "Go", maxWaitTime=30_000)


# How a frame dies, and the pages that do
DEAD: dict[str, tuple[list[str], dict[str, str]]] = {
    "one": (["dead"], {"page": frame("dead")}),
    "two": (["dead", "gone"], {"page": frame("dead") + frame("gone"), "gone": "x"}),
    "with frames inside": (
        ["dead"],
        {"page": frame("dead"), "dead": frame("bank") + frame("shop"), "bank": "x", "shop": "x"},
    ),
    "in an object": (["dead"], {"page": in_element("object", "dead")}),
}


def frames_asked(monkeypatch: pytest.MonkeyPatch) -> tuple[list[Any], list[Any]]:
    """Note the connections that wait for frames of other sites, and those frames."""
    from qontinui.hal.implementations.accessibility.cdp_connection import CdpConnection

    connections: list[Any] = []
    asked: list[Any] = []
    wait_until_ready, send = CdpConnection.wait_until_ready, CdpConnection.send

    async def waited(self: Any, session: Any, timeout: float | None) -> None:
        connections.append(self)
        asked.append(session)
        await wait_until_ready(self, session, timeout)

    async def sent(self: Any, method: str, params: Any = None, **options: Any) -> Any:
        if options.get("session") not in (None, self.page):
            asked.append(options["session"])
        return await send(self, method, params, **options)

    monkeypatch.setattr(CdpConnection, "wait_until_ready", waited)
    monkeypatch.setattr(CdpConnection, "send", sent)
    return connections, asked


async def acts_without_asking_the_frames(
    tab: Tab, run: Callable[..., Any], asked: list[Any]
) -> None:
    asked.clear()
    assert await run("CLICK", "Go")
    assert await run("FIND", "Go")
    assert await run("VANISH", "Nowhere", maxWaitTime=300) is False
    assert asked == []


@pytest.mark.parametrize("how", DEAD)
async def test_a_frame_that_died_does_not_hold_up_the_page(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, how: str
):
    dying, pages = DEAD[how]
    await tab.show(**{"dead": "x", **pages, "page": GO + pages["page"]})
    assert await run("CLICK", "Go")
    for name in dying:
        await tab.halt(name)
    _, asked = frames_asked(monkeypatch)
    # The first one waits for the frames; the others know
    assert await run("CLICK", "Go")
    assert asked
    await acts_without_asking_the_frames(tab, run, asked)
    assert await tab.clicked("page") == ["go"] * 3

    tab.web.go_on.set()
    assert await run("VANISH", "Nowhere", maxWaitTime=30_000)


async def renderers(tab: Tab) -> list[psutil.Process]:
    """Get the processes that show pages, as told by the browser of this test itself."""
    async with aiohttp.ClientSession() as session:
        async with session.get(f"http://127.0.0.1:{tab.port}/json/version") as answer:
            address = (await answer.json())["webSocketDebuggerUrl"]
        browser = DevTools(await session.ws_connect(address, max_msg_size=0))
        try:
            told = await browser.command("SystemInfo.getProcessInfo")
        finally:
            await browser.end()
    pids = {process["id"]: process["type"] for process in told["processInfo"]}
    [own] = [pid for pid, kind in pids.items() if kind == "browser"]
    # Only children of that browser, as a pid may already belong to a stranger
    return [
        process
        for process in psutil.Process(own).children(recursive=True)
        if pids.get(process.pid) == "renderer"
    ]


async def answers_while_stopped(
    tab: Tab, session: str, stopped: list[psutil.Process], patience: float
) -> bool:
    """Tell whether a frame answers while these processes stand still."""
    try:
        for process in stopped:
            process.suspend()
        async with asyncio.timeout(patience):
            while any(process.status() != psutil.STATUS_STOPPED for process in stopped):
                await asyncio.sleep(0.01)
            await tab.devtools.command("Runtime.evaluate", {"expression": "1"}, session)
        return True
    except (TimeoutError, psutil.NoSuchProcess):
        return False
    finally:
        for process in stopped:
            with contextlib.suppress(psutil.NoSuchProcess):
                process.resume()


async def process_of(tab: Tab, session: str) -> psutil.Process:
    """Find the process of a frame: it answers while all others stand still."""
    for patience in (0.5 * 2**i for i in itertools.count()):
        processes = await renderers(tab)
        for process in processes:
            others = [other for other in processes if other != process]
            if await answers_while_stopped(tab, session, others, patience):
                return process
    raise AssertionError


async def crash_the_frame(tab: Tab, process: psutil.Process | None = None) -> None:
    """End the process of the frame, and wait until the browser tells of it.

    It is killed: of a process that crashed by itself, GitHub's runner told nothing.
    """
    [session] = tab.devtools.processes[1:]
    assert session
    async with asyncio.timeout(60):
        (process or await process_of(tab, session)).kill()
        assert await tab.devtools.gone.get() == session


async def test_a_frame_that_crashed_is_not_waited_for(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
):
    await tab.show(page=GO + frame("dead"), dead="x")
    connections, asked = frames_asked(monkeypatch)
    assert await run("CLICK", "Go")
    await crash_the_frame(tab)
    # Nothing was asked since that could have run out of time
    async with asyncio.timeout(20):
        while any(session.is_answering for session in connections[-1].frame_sessions):
            await asyncio.sleep(0.01)
    await acts_without_asking_the_frames(tab, run, asked)
    assert await tab.clicked("page") == ["go"] * 2

    await tab.go_to("dead")
    assert await run("VANISH", "Nowhere", maxWaitTime=30_000)


async def test_a_frame_that_crashed_before_the_first_look_is_not_waited_for(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
):
    from qontinui.hal.implementations.accessibility import cdp_connection

    await tab.show(page=GO + frame("dead"), dead="x")
    await crash_the_frame(tab)
    monkeypatch.setattr(cdp_connection, "_READ_S", 50.0)
    async with asyncio.timeout(40):
        assert await run("CLICK", "Go")
    assert await tab.clicked("page") == ["go"]


async def test_a_frame_thinner_than_a_pixel_is_not_shown(tab: Tab):
    await tab.show(
        page=f"<p>Text</p>{frame('thin', 'width:0.4px; height:50px; border:0')}", thin=GO
    )
    [ref] = await tab.refs()
    assert await tab.capture.get_bounds_by_ref(ref) is None
    assert await tab.capture.click_by_ref(ref) is False
    await tab.halt("thin")
    assert await tab.refs() == []
    assert not tab.capture.is_partial


@pytest.mark.parametrize("kind", ["iframe", "iframe role=img", "object", "embed"])
@pytest.mark.parametrize(
    "start, to, times",
    [
        ("", "shop", 1),  # later it is not in what was read of the page
        *(
            (start, to, times)
            for start, to in [("shop", "page.inner"), ("page.inner", "shop"), ("shop", "bank")]
            for times in (1, 2, 3, 4)
        ),
    ],
)
async def test_a_frame_that_moves_while_the_page_is_read_is_missed_by_no_one(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, kind: str, start: str, to: str, times: int
):
    pages = {"shop": GO, "bank": GO, "page__inner": GO}
    await tab.show(page=f"<p>Text</p>{in_element(kind, start) if start else ''}", **pages)

    async def move() -> None:
        if not start:
            html = in_element(kind, to).replace(f"{to}://", tab.web.url(to))
            await tab.ask("page", f"document.body.insertAdjacentHTML('beforeend', {json.dumps(html)})")
            await tab.ask(to, "1")
        else:
            await tab.go_to(to)

    while_reading(tab, monkeypatch, move, after="Page.getFrameTree", times=times)
    found = await tab.refs()
    assert found or tab.capture.is_partial
    async with asyncio.timeout(20):
        while await tab.refs() == [] or tab.capture.is_partial:
            await asyncio.sleep(0.05)


@pytest.mark.parametrize(
    "to, after, times",
    [
        # Its content is read, but as that of the document before
        ("page.other", "Accessibility.getFullAXTree", 1),
        # The page still lists it with its old content, beside its new process
        ("shop", "Page.getFrameTree", 2),
    ],
)
async def test_a_frame_that_shows_another_page_meanwhile_is_read_again(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, to: str, after: str, times: int
):
    pages = {"page__inner": GO, "page__other": GO, "shop": GO}
    await tab.show(page=in_element("object", "page.inner"), **pages)
    await tab.ask("page.inner", "1")
    while_reading(tab, monkeypatch, lambda: tab.go_to(to), after, times)
    await tab.nodes()
    assert tab.capture.is_partial
    assert await tab.capture.click_by_ref(await tab.wait_for())
    assert not tab.capture.is_partial
    assert await tab.clicked(to) == ["go"]


async def test_a_frame_between_two_processes_was_not_read(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
):
    """For a moment no process lists it, and only its element is left."""
    await tab.show(page=f"<p>Text</p>{in_element('object', 'page.inner')}", page__inner=GO)
    await tab.wait_for()
    connection = tab.capture._cdp
    send = connection.send

    async def without_frames(method: str, *args: Any, **options: Any) -> dict[str, Any]:
        answer = await send(method, *args, **options)
        if method == "Page.getFrameTree":
            answer["frameTree"].pop("childFrames", None)
        return answer

    monkeypatch.setattr(connection, "send", without_frames)
    assert await tab.refs() == []
    assert tab.capture.is_partial
    await tab.ask("page", "document.querySelector('object').remove()")
    assert await tab.refs() == []
    assert not tab.capture.is_partial


async def test_a_frame_whose_element_is_not_learned_makes_the_page_incomplete(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
):
    """Only its element would tell of it, as the page gives it no role of a frame."""
    from qontinui.hal.implementations.accessibility import cdp_frames

    monkeypatch.setattr(cdp_frames, "_FRAMES_SHOWN_S", 0.3)
    await tab.show(page=frame("shop"), shop=f"<p>Text</p>{in_element('object', 'bank')}", bank=GO)
    await tab.wait_for()
    await tab.halt("bank")
    await tab.nodes()
    assert tab.capture.is_partial
    connection = tab.capture._cdp
    send = connection.send
    around, *_ = connection.frame_sessions
    was_read = False

    async def slow_owner(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        nonlocal was_read
        if options.get("session") is around:
            if method == "DOM.getFrameOwner" and was_read:
                options["timeout"] = 0  # the answer comes too late
            was_read |= method == "Accessibility.getFullAXTree"
        return await send(method, params, **options)

    monkeypatch.setattr(connection, "send", slow_owner)
    assert await tab.refs("Go") == []
    assert was_read
    assert tab.capture.is_partial


# More than a frame can tell of in the limit below, on any computer
MANY = "".join(f"<p>{i}</p>" for i in range(8000))


@pytest.fixture
def short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from qontinui.hal.implementations.accessibility import cdp_connection

    monkeypatch.setattr(cdp_connection, "_READ_S", 0.05, raising=False)


@pytest.mark.usefixtures("short_limit")
async def test_a_frame_slower_than_the_limit_is_found_in_the_end(tab: Tab, run: Callable[..., Any]):
    await tab.show(page=GO + frame("shop"), shop=f"<button id=slow>Slow</button>{MANY}")
    assert await run("VANISH", "Slow", maxWaitTime=300) is False
    waits = {"searchOptions": {"timeout": 60_000}}
    assert await run("FIND", "Slow", **waits)
    assert await run("CLICK", "Slow", wanted=waits)
    assert await tab.clicked("shop") == ["slow"]
    assert await run("VANISH", "Nowhere", maxWaitTime=60_000)
    await tab.ask("shop", "document.querySelector('#slow').textContent = 'Changed'")
    assert await run("VANISH", "Changed", maxWaitTime=300) is False
    assert await run("VANISH", "Slow", maxWaitTime=60_000)
    assert await run("FIND", "Changed", **waits)


@pytest.mark.usefixtures("short_limit")
async def test_what_a_slow_frame_begins_to_show_has_not_vanished(tab: Tab, run: Callable[..., Any]):
    """Opening a popover changes nothing in the document that a script could be told of."""
    popover = "<div id=menu popover><button>New</button></div>"
    await tab.show(page=frame("shop"), shop=popover + GO + MANY)
    assert await run("VANISH", "New", maxWaitTime=60_000)
    await tab.ask("shop", "document.querySelector('#menu').showPopover()")
    assert await run("VANISH", "New", maxWaitTime=300) is False
    assert await run("FIND", "New", searchOptions={"timeout": 60_000})
    assert await run("VANISH", "New", maxWaitTime=300) is False


@pytest.mark.usefixtures("short_limit")
async def test_a_button_of_a_slow_frame_is_not_clicked_by_an_old_name(
    tab: Tab, run: Callable[..., Any]
):
    await tab.show(page=frame("shop"), shop=f"<button id=go>Open Alice</button>{MANY}")
    assert await run("CLICK", "Open Alice") is False  # not read in time
    await tab.ask("shop", "document.querySelector('#go').textContent = 'Open Bob'")
    await asyncio.sleep(1)
    for _ in range(5):
        assert await run("CLICK", "Open Alice") is False
        await asyncio.sleep(0.2)
    assert await tab.clicked("shop") == []
    assert await run("FIND", "Open Bob", searchOptions={"timeout": 60_000})


@pytest.mark.usefixtures("short_limit")
async def test_a_slow_frame_is_read_again_by_each_capture(tab: Tab):
    await tab.show(page=frame("shop"), shop=GO + MANY)
    for name in ("Go", "Second", "Third"):
        await tab.ask("shop", f"document.querySelector('#go').textContent = '{name}'")
        await tab.wait_for(name)
        assert not tab.capture.is_partial


async def test_a_frame_that_was_only_just_read_in_time_gets_more_time(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
):
    await tab.show(page=frame("shop"), shop=GO)
    connection = tab.capture._cdp
    [shop] = connection.frame_sessions
    send, limit = connection.send, shop.read_limit

    async def slowly(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        if method == "Accessibility.getFullAXTree" and options.get("session") is shop:
            await asyncio.sleep(0.55 * limit)
        return await send(method, params, **options)

    monkeypatch.setattr(connection, "send", slowly)
    await tab.wait_for()
    assert shop.read_limit > limit


def while_waiting(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[], Any], after: str = "shop"
) -> None:
    """Make a change once a site was read for the first time, and hold its answer up."""
    from qontinui.hal.implementations.accessibility import cdp_connection
    from qontinui.hal.implementations.accessibility.cdp_connection import CdpConnection

    # A slow computer must not make it a frame that is too slow
    monkeypatch.setattr(cdp_connection, "_READ_S", 20.0)
    send = CdpConnection.send
    waiting = iter([change])
    start = None
    of_test = asyncio.get_running_loop()  # an action has a loop of its own

    async def slowly(self: Any, method: str, params: Any = None, **options: Any) -> Any:
        nonlocal start
        start = start or time.monotonic()
        answer = await send(self, method, params, **options)
        session = options.get("session") or self.page
        if method == "Accessibility.getFullAXTree" and (session is self.page) == (after == "page"):
            if any(n.get("name", {}).get("value") == f"{after} text" for n in answer["nodes"]):
                if found := next(waiting, None):
                    changing = asyncio.run_coroutine_threadsafe(found(), of_test)
                    await asyncio.wrap_future(changing)
                    # Longer than the quick ones took
                    await asyncio.sleep(max(0.8, 2 * (time.monotonic() - start)))
        return answer

    monkeypatch.setattr(CdpConnection, "send", slowly)


ALICE = "<button id=go>Open Alice</button>"
TO_BOB = "document.querySelector('#go').textContent = 'Open Bob'"


@pytest.mark.parametrize(
    "slow, name", [("shop", "page"), ("shop", "bank"), ("page", "page"), ("shop", "shop")]
)
async def test_a_button_renamed_while_something_is_read_is_not_clicked(
    tab: Tab,
    run: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    slow: str,
    name: str,
):
    """Neither beside what is slow, nor in it."""
    pages = {"page": "<p>page text</p>" + frame("shop") + frame("bank")}
    pages |= {"shop": "<p>shop text</p>", "bank": "x"}
    await tab.show(**{**pages, name: ALICE + pages[name]})
    while_waiting(monkeypatch, lambda: tab.ask(name, TO_BOB), after=slow)
    assert await run("CLICK", "Open Alice") is False
    assert await tab.ask(name, "document.querySelector('#go').textContent") == "Open Bob"
    assert await tab.clicked(name) == []
    assert await run("CLICK", "Open Bob")
    assert await tab.clicked(name) == ["go"]


async def test_a_button_renamed_beside_a_dead_frame_is_not_clicked(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
):
    await tab.show(page=ALICE + frame("shop"), shop="x")
    await tab.halt("shop")
    from qontinui.hal.implementations.accessibility.cdp_connection import CdpConnection

    wait_until_ready = CdpConnection.wait_until_ready
    of_test = asyncio.get_running_loop()
    renamed = []

    async def in_vain(self: Any, session: Any, timeout: float | None) -> None:
        try:
            await wait_until_ready(self, session, timeout)
        except RuntimeError:
            renaming = asyncio.run_coroutine_threadsafe(tab.ask("page", TO_BOB), of_test)
            renamed.append(await asyncio.wrap_future(renaming))
            raise

    monkeypatch.setattr(CdpConnection, "wait_until_ready", in_vain)
    assert await run("CLICK", "Open Alice") is False
    assert renamed
    assert await tab.clicked("page") == []


async def test_a_button_renamed_while_the_mouse_is_on_its_way_is_not_clicked(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
):
    await tab.show(page=ALICE)
    ref = await tab.wait_for("Open Alice")
    connection = tab.capture._cdp
    send = connection.send

    async def slowly(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        if method == "Input.dispatchMouseEvent":
            await tab.ask("page", TO_BOB)
            await asyncio.sleep(0.6)
        return await send(method, params, **options)

    monkeypatch.setattr(connection, "send", slowly)
    assert await tab.capture.click_by_ref(ref) is False
    assert await tab.clicked("page") == []


@pytest.mark.parametrize("name", ["page", "bank"])
async def test_a_button_shown_while_a_slow_frame_is_read_has_not_vanished(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, name: str
):
    pages = {"page": frame("shop") + frame("bank"), "shop": "<p>shop text</p>", "bank": "x"}
    await tab.show(**{**pages, name: "<button id=new hidden>New</button>" + pages[name]})
    show_it = "document.querySelector('#new').hidden = false"
    while_waiting(monkeypatch, lambda: tab.ask(name, show_it))
    assert await run("VANISH", "New", maxWaitTime=300) is False


NAMED = [
    "<button id=go>  Odd \n <b>white</b>&nbsp;&nbsp; space </button>",
    "<button id=go aria-label=' By  label '>x</button>",
    "<button id=go title=Title><img alt='pic '></button>",
    "<button id=go></button>",
    "<style>#go::before {content: 'before '}</style><button id=go>Text</button>",
    "<span id=a>First</span><b id=b>last</b><button id=go aria-labelledby='b a'>x</button>",
    "<label>Name <input id=go type=checkbox></label>",
    "<input id=go placeholder=Search value=now>",
    "<select id=go aria-label=Which><option>One<option selected>Two</select>",
    "<button id=go onpointermove='this.textContent = `Unfollow`'>Following</button>",
]


@pytest.mark.parametrize("name", ["page", "shop"])
async def test_an_element_that_is_still_the_same_is_clicked(tab: Tab, name: str):
    clock = "<p id=t>0</p><script>setInterval(() => ++t.textContent, 5)</script>"
    clock += "<style>#go * {pointer-events: none}</style>"  # clicked() names the innermost
    roles = {"button", "checkbox", "textbox", "combobox"}
    for html in NAMED:
        pages = {"page": frame("shop"), "shop": "<p>x</p>"}
        await tab.show(**{**pages, name: html + clock + pages[name]})
        refs: list[str] = []
        async with asyncio.timeout(20):
            while not refs:
                refs = [node.ref for node in await tab.nodes() if node.role.value in roles]
        assert await tab.capture.click_by_ref(refs[0]), html
        assert await tab.clicked(name) == ["go"], html


@pytest.mark.parametrize("top, waits", [("4000px", 1), ("300px", 0)])
async def test_the_mouse_waits_until_what_was_scrolled_to_is_drawn(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, top: str, waits: int
):
    """Before, the browser may send it to a frame that was there."""
    button = f"<div style='position:absolute; top:{top}; height:3000px'>{GO}</div>"
    await tab.show(page=frame("shop") + button, shop="x")
    ref = await tab.wait_for()
    connection = tab.capture._cdp
    send = connection.send
    answered: list[str] = []

    async def noted(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        answer = await send(method, params, **options)
        drawn = "requestAnimationFrame" in (params or {}).get("expression", "")
        answered.append("drawn" if drawn else method)
        return answer

    monkeypatch.setattr(connection, "send", noted)
    assert await tab.capture.click_by_ref(ref)
    assert await tab.clicked("page") == ["go"]
    assert answered[: answered.index("Input.dispatchMouseEvent")].count("drawn") == waits


async def test_a_page_with_a_clock_of_its_own_does_not_hold_up_a_click(tab: Tab):
    clock = "<script>window.requestAnimationFrame = window.setTimeout = () => 0</script>"
    button = f"<div style='position:absolute; top:4000px; height:3000px'>{GO}</div>"
    await tab.show(page=clock + frame("shop") + button, shop="x")
    ref = await tab.wait_for()
    assert await tab.capture.click_by_ref(ref)  # and is not given up
    assert await tab.clicked("page") == ["go"]


COUNTS = """<button id=go onclick="++n">Pay (0)</button><script>
  let n = 0;
  setInterval(() => { document.querySelector('#go').textContent = `Pay (${++n})`; }, 5);
</script>"""


@pytest.mark.parametrize("wanted", [{"role": "button"}, {"nameContains": "Pay"}])
async def test_a_button_that_counts_is_clicked_when_its_name_was_not_asked_for(
    tab: Tab, run: Callable[..., Any], wanted: dict[str, str]
):
    await tab.show(page=COUNTS)
    assert await run("CLICK", None, wanted=wanted)
    assert await tab.clicked("page") == ["go"]


@pytest.mark.parametrize(
    "wanted, clicks", [({"role": "button"}, 2), ({"role": "button", "name": "Play"}, 1)]
)
async def test_what_was_found_last_is_clicked_while_it_is_what_was_asked_for(
    tab: Tab, run: Callable[..., Any], wanted: dict[str, str], clicks: int
):
    toggles = "this.textContent = this.textContent === 'Play' ? 'Pause' : 'Play'"
    await tab.show(page=f'<button id=go onclick="{toggles}">Play</button>')
    assert await run("FIND", None, wanted=wanted)
    assert await run("CLICK", None, last=True)
    assert await run("CLICK", None, last=True) is (clicks == 2)
    assert await tab.clicked("page") == ["go"] * clicks


COUNT = """<style>#go * { pointer-events: none }</style><script>
  let n = 0;
  setInterval(() => { document.querySelector('#go b').textContent = ++n; }, 5);
</script>"""


@pytest.mark.parametrize(
    "control",
    [
        "<button id=go>Pay (<b>0</b>)</button>",
        "<a id=go href='#x' onclick='return false'><h2>Pay (<b>0</b>)</h2></a>",
        "<button id=go><img alt=Pay> <b>0</b></button>",
    ],
    ids=["text", "heading", "image"],
)
async def test_what_is_inside_a_control_is_not_another_match(
    tab: Tab, run: Callable[..., Any], control: str
):
    await tab.show(page=control + COUNT)
    assert await run("CLICK", None, wanted={"nameContains": "Pay"})
    assert await tab.ask("page", "n") > 0
    assert await tab.clicked("page") == ["go"]


# Plain texts that the page handles the clicks on, inside an element of that role
TEXTS = """<div role=%s>
  <p>Delete Alice</p><p>Delete Bob</p><p>Delete Carol</p>
</div><script>
  var deleted = [];
  const all = document.querySelectorAll("p");
  for (const text of all) text.onclick = () => {
    deleted.push(text.textContent.slice(7));
    all[0].firstChild.data = "Delete Bob";
    all[1].firstChild.data = "Delete Carol";
    all[2].remove();
  };
</script>"""


@pytest.mark.parametrize("role", ["button", "option", "link"])
async def test_a_text_used_again_inside_a_control_is_not_clicked(
    tab: Tab, run: Callable[..., Any], role: str
):
    await tab.show(page=TEXTS % role)
    assert await run("FIND", None, wanted={"nameContains": "Delete"})
    assert await run("CLICK", None, index=1)
    assert await run("CLICK", None, index=2) is False
    assert await tab.ask("page", "deleted.join()") == "Alice"


@pytest.mark.parametrize("role, inside", [("group", "<p>"), ("link", "<p role=button>")])
async def test_what_is_around_several_matches_is_not_the_only_one(
    tab: Tab, run: Callable[..., Any], role: str, inside: str
):
    """Only a control is one with what is inside it, and not with other controls."""
    around = TEXTS % f"'{role}' aria-label='Delete one of 3'"
    await tab.show(page=around.replace("<p>", inside))
    assert await run("FIND", None, wanted={"nameContains": "Delete"})
    await tab.ask("page", "document.querySelector('div').ariaLabel = 'Delete one of 2'")
    assert await run("CLICK", None, index=0) is False
    assert await tab.ask("page", "deleted.join()") == ""


# When a row is deleted, the buttons are used again for the rows that are left
ROWS = """<main></main><script>
  var names = ["Alice", "Bob", "Carol", "Dan"];
  const main = document.querySelector("main");
  var draw = () => {
    while (main.children.length > names.length) main.lastChild.remove();
    names.forEach((name, i) => { main.children[i].textContent = `Delete ${name}`; });
  };
  for (const name of names) {
    const button = main.appendChild(document.createElement("button"));
    button.onclick = () => {
      names.splice([...main.children].indexOf(button), 1);
      draw();
    };
  }
  draw();
</script>"""
LEFT = "[...document.querySelectorAll('button')].map(b => b.textContent.slice(7)).join()"
DELETE = [{"nameContains": "Delete"}, {"role": "button"}]


@pytest.mark.parametrize("wanted", DELETE)
async def test_a_button_used_again_for_another_row_is_not_clicked(
    tab: Tab, run: Callable[..., Any], wanted: dict[str, str]
):
    await tab.show(page=ROWS)
    assert await run("FIND", None, wanted=wanted)
    assert await run("CLICK", None, index=0)
    assert await tab.ask("page", LEFT) == "Bob,Carol,Dan"
    assert await run("CLICK", None, index=1) is False
    assert await run("CLICK", None, index=0) is False
    assert await tab.ask("page", LEFT) == "Bob,Carol,Dan"


async def test_a_loop_does_not_click_a_button_used_again_for_another_row(
    tab: Tab, run: Callable[..., Any]
):
    await tab.show(page=ROWS)
    find = {"type": "accessibility", "cdpPort": tab.port, "role": "button"}
    assert not await run.loop(find, Action(id="c", type="CLICK", config={}))  # type: ignore[attr-defined]
    assert await tab.ask("page", LEFT) == "Bob,Carol,Dan"


@pytest.mark.parametrize("options", [{}, {"searchOptions": {"maxMatches": 1}}])
async def test_the_first_of_several_is_not_clicked_once_it_is_another(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
):
    await tab.show(page=ROWS + "<p>page text</p>")
    while_waiting(
        monkeypatch, lambda: tab.ask("page", "names.shift(); draw()"), after="page"
    )
    assert await run("CLICK", None, wanted={"role": "button", **options}) is False
    assert await tab.ask("page", LEFT) == "Bob,Carol,Dan"


@pytest.mark.parametrize("by", ["ref", "role"])
async def test_an_element_that_got_another_role_is_not_clicked(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, by: str
):
    await tab.show(page=GO + "<p>page text</p>")
    change = "document.querySelector('#go').setAttribute('role', 'link')"
    if by == "ref":
        ref = await tab.wait_for()
        await tab.ask("page", change)
        assert await tab.capture.click_by_ref(ref) is False
    else:
        while_waiting(monkeypatch, lambda: tab.ask("page", change), after="page")
        assert await run("CLICK", "Go", wanted={"role": "button"}) is False
    assert await tab.clicked("page") == []


async def test_a_quick_frame_beside_a_slow_one_is_in_the_tree(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
):
    pages = {"shop": ALICE + "<p>shop text</p>", "bank": GO}
    await tab.show(page=frame("shop") + frame("bank"), **pages)
    await tab.wait_for()
    await tab.wait_for("Open Alice")

    async def rename() -> None:
        await tab.ask("bank", "document.querySelector('#go').textContent = 'New'")

    while_waiting(monkeypatch, rename)
    assert len(await tab.refs("New")) == 1
    assert not tab.capture.is_partial


def make_old(frames: Any) -> None:
    """Let the trees that were read be a minute old."""
    read_at = frames._read_at.items()
    frames._read_at = {session: (began - 60, ended - 60) for session, (began, ended) in read_at}


def slow_to_nest(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[], Any], fails: str = ""
) -> None:
    """Make a change once all is read, and use the trees late, as for a large frame.

    The next read of the page or of a frame of another site can fail.
    """
    from qontinui.hal.implementations.accessibility.cdp_frames import PageFrames

    read, read_process = PageFrames.read, PageFrames._read_process
    of_test = asyncio.get_running_loop()
    is_read = False

    async def slowly(self: Any, depth: int | None = None) -> Any:
        nonlocal is_read
        trees = await read(self, depth)
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(change(), of_test))
        make_old(self)
        is_read = True
        return trees

    async def failing(self: Any, session: Any, depth: int | None) -> Any:
        if is_read and fails == ("page" if session is self._connection.page else "shop"):
            raise RuntimeError("No answer")
        trees = await read_process(self, session, depth)
        if is_read and fails == "shop.inner" and len(trees) > 1:
            self.unread.add(trees.pop().frame.owner)
        return trees

    monkeypatch.setattr(PageFrames, "read", slowly)
    monkeypatch.setattr(PageFrames, "_read_process", failing)


NEW = "<button id=new hidden>New</button>"
SHOW_NEW = "document.querySelector('#new').hidden = false"


@pytest.mark.parametrize("place", ["page", "shop", "bank", "shop.inner"])
async def test_a_button_shown_while_the_tree_is_put_together_has_not_vanished(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, place: str
):
    pages = {
        "page": "x" + frame("shop"),
        "shop": "x" + frame("shop.inner") + frame("bank"),
        "shop.inner": "x",
        "bank": "x",
    }
    pages[place] += NEW
    await show(tab, place, pages, pages[place])
    assert await run("VANISH", "New", maxWaitTime=20_000)
    slow_to_nest(monkeypatch, lambda: tab.ask(place, SHOW_NEW))
    assert await run("VANISH", "New", maxWaitTime=0) is False


@pytest.mark.parametrize("size, is_seen", [("300px", True), ("0", False)])
async def test_a_frame_added_while_the_tree_is_put_together_is_noticed(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, size: str, is_seen: bool
):
    await tab.show(page="x" + frame("shop"), shop="x", bank="<button>New</button>")
    assert await run("VANISH", "New", maxWaitTime=20_000)
    added = frame("bank", f"width:{size}; height:{size}; border:0")
    added = json.dumps(added.replace("bank://", tab.web.url("bank")))
    add_it = f"document.body.insertAdjacentHTML('beforeend', {added})"

    async def add() -> None:
        await tab.ask("page", add_it)
        await tab.ask("bank", "1")  # it is loaded

    slow_to_nest(monkeypatch, add)
    assert await run("VANISH", "New", maxWaitTime=0) is not is_seen


async def test_a_button_in_a_frame_kept_from_the_tree_has_vanished(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
):
    hidden = f"<div aria-hidden=true>{frame('shop')}</div>"
    await tab.show(page=hidden + frame("bank"), shop=NEW, bank="x")
    assert await run("VANISH", "New", maxWaitTime=20_000)
    slow_to_nest(monkeypatch, lambda: tab.ask("shop", SHOW_NEW))
    assert await run("VANISH", "New", maxWaitTime=0)


@pytest.mark.parametrize("fails", ["page", "shop", "shop.inner"])
async def test_nothing_has_vanished_when_the_second_read_fails(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, fails: str
):
    pages = {"page": NEW + frame("shop"), "shop": frame("shop.inner")}
    await show(tab, "shop.inner", pages, "x")
    assert await run("VANISH", "New", maxWaitTime=20_000)
    slow_to_nest(monkeypatch, lambda: asyncio.sleep(0), fails)
    assert await run("VANISH", "New", maxWaitTime=0) is False


async def test_vanish_reads_once_when_nothing_was_waited_for(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
):
    from qontinui.hal.implementations.accessibility import cdp_frames
    from qontinui.hal.implementations.accessibility.cdp_frames import PageFrames

    monkeypatch.setattr(cdp_frames, "_OLD_S", 60.0)
    await tab.show(page="x" + frame("shop"), shop="x")
    assert await run("VANISH", "New", maxWaitTime=20_000)
    read_process, reads = PageFrames._read_process, []

    async def counted(self: Any, session: Any, depth: int | None) -> Any:
        reads.append(session)
        return await read_process(self, session, depth)

    monkeypatch.setattr(PageFrames, "_read_process", counted)
    assert await run("VANISH", "New", maxWaitTime=0)
    assert len(reads) == 2


async def test_refs_stay_those_of_the_last_tree_after_a_second_read(tab: Tab):
    """An element of the document that came since can have the number of an old one."""
    await tab.show(page=GO + frame("shop"), shop=ALICE)
    await tab.wait_for("Open Alice")
    await tab.ask("page", "document.body.append(document.createElement('button'))")
    known = dict(tab.capture._page_frames.document_of)
    make_old(tab.capture._page_frames)
    assert len(await tab.capture.read_again()) == 2
    assert tab.capture._page_frames.document_of == known


async def test_only_a_page_with_frames_to_wait_for_is_read_again(tab: Tab):
    """And then only as deep as the tree is that it completes."""

    async def names() -> list[str | None]:
        config = AccessibilityConfig(max_depth=2)
        await tab.capture.capture_tree(AccessibilityCaptureOptions(config=config))
        make_old(tab.capture._page_frames)
        nodes = await tab.capture.read_again()
        for node in nodes:
            nodes.extend(node.children)
        return [node.name for node in nodes]

    deep = f"<main><ul><li><ul><li>{GO}</ul></ul></main><h1>Top</h1>"
    await tab.show(page=deep)
    await tab.wait_for()
    assert await names() == []
    await tab.show(page=deep + frame("shop"), shop=ALICE)
    await tab.wait_for("Open Alice")
    found = await names()
    assert "Top" in found
    assert "Go" not in found


async def test_no_other_tab_is_open(tab: Tab):
    async with aiohttp.ClientSession() as session:
        assert len(await pages_of(session, f"http://127.0.0.1:{tab.port}/json")) == 1


async def test_a_frame_that_answers_just_too_late_gets_more_time(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
):
    await tab.show(page=frame("shop"), shop=GO)
    connection = tab.capture._cdp
    [shop] = connection.frame_sessions
    send, limit = connection.send, shop.read_limit

    async def slowly(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        answer = await send(method, params, **options)
        if method == "Accessibility.getFullAXTree" and options.get("session") is shop:
            await asyncio.sleep(limit)
        return answer

    monkeypatch.setattr(connection, "send", slowly)
    assert await tab.refs() == []
    assert tab.capture.is_partial
    assert shop.is_answering
    assert shop.read_limit == 2 * limit
    assert len(await tab.refs()) == 1


async def test_a_wide_edge_of_a_frame_is_scrolled_past(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
):
    edge = "padding:2000px 0 0 50px; border:solid; border-width:1000px 0 0 30px; height:100px"
    await tab.show(page=frame("shop", edge), shop=f"<style>body {{margin:0}}</style>{GO}")
    [ref] = await tab.refs()
    connection = tab.capture._cdp
    send = connection.send
    areas: list[dict[str, float]] = []

    async def noted(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        if "rect" in (params or {}):
            areas.append(params["rect"])
        return await send(method, params, **options)

    monkeypatch.setattr(connection, "send", noted)
    assert await tab.capture.click_by_ref(ref)
    assert await tab.clicked("shop") == ["go"]
    assert 80 < areas[0]["x"] < 180 and 3000 < areas[0]["y"] < 3100


async def listeners_of_the_library(tab: Tab, process: str | None) -> int:
    """Count what listens in the library's own world of the top frame of a process."""
    command = tab.devtools.command
    top = (await command("Page.getFrameTree", process=process))["frameTree"]["frame"]["id"]
    world = {"frameId": top, "worldName": "qontinui"}
    context = await command("Page.createIsolatedWorld", world, process)
    window = await command(
        "Runtime.evaluate",
        {"expression": "window", "contextId": context["executionContextId"]},
        process,
    )
    window_id = {"objectId": window["result"]["objectId"]}
    return len((await command("DOMDebugger.getEventListeners", window_id, process))["listeners"])


def send_the_mouse_elsewhere(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, x: int, y: int, until_move: float
) -> list[dict[str, Any]]:
    """Let the browser take the mouse to another point until it was moved so often.

    So it does for a moment after something scrolled. Returns the events as sent.
    """
    connection = tab.capture._cdp
    send = connection.send
    sent: list[dict[str, Any]] = []

    async def astray(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        if method == "Input.dispatchMouseEvent":
            sent.append(params)
            if sum(event["type"] == "mouseMoved" for event in sent) < until_move:
                params = {**params, "x": x, "y": y}
        return await send(method, params, **options)

    monkeypatch.setattr(connection, "send", astray)
    return sent


WRONG = "<button id=wrong style='position:fixed; inset:0 auto auto 0'>Wrong</button>"
BESIDE = "position:absolute; left:20px; top:120px; width:500px; height:300px; border:0"


@pytest.mark.parametrize("name", ["bank", "page"])
async def test_a_press_waits_until_the_mouse_reaches_the_element(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, name: str
):
    from qontinui.hal.implementations.accessibility import cdp_capture

    monkeypatch.setattr(cdp_capture, "_MOUSE_ARRIVES_IN_PAGE_S", 20.0)
    pages = {
        "page": frame("shop", "position:absolute; left:0; top:0; width:700px; height:500px"),
        "shop": WRONG + frame("bank", BESIDE),
        "bank": "x",
    }
    button = "<button id=go style='position:absolute; left:50px; top:80px'>Go</button>"
    if name == "page":
        button = f"<div style='position:fixed; left:800px; top:9px'>{GO}</div>"
    await tab.show(**{**pages, name: pages[name] + button})
    ref = await tab.wait_for()
    sent = send_the_mouse_elsewhere(tab, monkeypatch, 12, 12, until_move=3)
    assert await tab.capture.click_by_ref(ref)
    assert await tab.clicked("shop") == []
    assert await tab.clicked(name) == ["go"]
    kinds = [event["type"] for event in sent]
    # Once more after the frame was drawn
    assert kinds == ["mouseMoved"] * 4 + ["mousePressed", "mouseReleased"]
    assert len({(event["x"], event["y"]) for event in sent}) == 1


@pytest.mark.parametrize("is_cancelled", [False, True], ids=["time is up", "cancelled"])
async def test_a_mouse_that_never_arrives_does_not_press(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, is_cancelled: bool
):
    from qontinui.hal.implementations.accessibility import cdp_capture

    limit = 60 if is_cancelled else 0.5
    monkeypatch.setattr(cdp_capture, "_MOUSE_ARRIVES_S", limit, raising=False)
    await tab.show(page=frame("shop"), shop=GO + WRONG.replace("0 auto auto 0", "60px auto auto 0"))
    ref = await tab.wait_for()
    [process] = tab.devtools.processes[1:]
    sent = send_the_mouse_elsewhere(tab, monkeypatch, 20, 80, until_move=float("inf"))
    clicking = asyncio.create_task(tab.capture.click_by_ref(ref))
    if is_cancelled:
        async with asyncio.timeout(20):
            while len(sent) < 3:
                await asyncio.sleep(0.01)
        assert await listeners_of_the_library(tab, process) == 3
        clicking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await clicking
    else:
        assert await clicking is False
    assert {event["type"] for event in sent} == {"mouseMoved"}
    assert await tab.clicked("shop") == []
    async with asyncio.timeout(20):
        while await listeners_of_the_library(tab, process):
            await asyncio.sleep(0.05)


KEEPS_MOVES = """<script>
for (const name of ["pointermove", "mousemove"]) {
  addEventListener(name, event => event.stopImmediatePropagation(), true);
}
</script>"""
KEEPS_ALL_MOVES = KEEPS_MOVES.replace("[", "['pointerrawupdate', ")
COVERS = """<script>
addEventListener("mousemove", () => {
  document.body.insertAdjacentHTML("beforeend", "<div style='position:fixed; inset:0'></div>");
}, {once: true});
</script>"""


@pytest.mark.parametrize(
    "more, attributes, is_clicked",
    [(KEEPS_MOVES, {}, True), ("", {"sandbox": ""}, True), (COVERS, {}, False)],
    ids=["keeps the moves", "without scripts", "covers the element"],
)
async def test_a_page_may_react_to_the_mouse(
    tab: Tab, more: str, attributes: dict[str, str], is_clicked: bool
):
    link = "<a href='#yes'>Go</a>"  # shows a press also where no script runs
    await tab.show(page=frame("shop", **attributes), shop=link + more)
    ref = await tab.wait_for()
    [process] = tab.devtools.processes[1:]
    assert await tab.capture.click_by_ref(ref) is is_clicked
    address = {"expression": "location.hash", "returnByValue": True}
    async with asyncio.timeout(20):
        while True:
            shown = await tab.devtools.command("Runtime.evaluate", address, process)
            if shown["result"]["value"] == ("#yes" if is_clicked else ""):
                break
            await asyncio.sleep(0.05)
    async with asyncio.timeout(20):
        while await listeners_of_the_library(tab, process):
            await asyncio.sleep(0.05)


@pytest.mark.parametrize("beside", ["", frame("shop")], ids=["alone", "beside a frame"])
async def test_a_page_that_keeps_all_moves_is_clicked(tab: Tab, beside: str):
    await tab.show(page=GO + beside + KEEPS_ALL_MOVES, shop="x")
    assert await tab.capture.click_by_ref(await tab.wait_for())
    assert await tab.clicked("page") == ["go"]


async def test_a_frame_that_keeps_all_moves_is_not_clicked(tab: Tab):
    """Nothing tells then that the press would reach it."""
    await tab.show(page=frame("shop"), shop=GO + KEEPS_ALL_MOVES)
    assert await tab.capture.click_by_ref(await tab.wait_for()) is False
    assert await tab.clicked("shop") == []


@pytest.mark.parametrize("name", ["page", "shop"])
async def test_a_page_that_is_busy_when_the_mouse_comes_is_clicked(tab: Tab, name: str):
    busy = """<script>addEventListener("pointermove", () => {
      for (const end = Date.now() + 6000; Date.now() < end;);
    }, {once: true, capture: true})</script>"""
    pages = {"page": frame("shop"), "shop": "x"}
    await tab.show(**{**pages, name: GO + busy + pages[name]})
    assert await tab.capture.click_by_ref(await tab.wait_for())
    assert await tab.clicked(name) == ["go"]


async def test_a_frame_itself_can_be_clicked(tab: Tab):
    await tab.show(page=frame("shop", title="Go"), shop="<p style='height:100px'>x</p>")
    assert await tab.capture.click_by_ref(await tab.wait_for())
    assert len(await tab.clicked("shop")) == 1
    assert await tab.clicked("page") == []


FULL = "position:fixed; inset:0; width:100%; height:100%; border:0"
AROUND = "<div role=button aria-label=Go style='position:absolute; left:20px; top:120px'>"
SHOWN = {
    "iframe": frame("shop", BESIDE, title="Go"),
    "object": f"<object title=Go type=text/html data='shop://' style='{BESIDE}'></object>",
    "embed": f"<embed title=Go type=text/html src='shop://' style='{BESIDE}'>",
    "in a control": f"{AROUND}{frame('shop', 'width:500px; height:300px')}</div>",
}


@pytest.mark.parametrize(
    "shown, inside, at",
    [
        *((kind, "shop", (12, 12)) for kind in SHOWN),
        # The outer frame is displayed before the one inside it
        ("iframe", "bank", (30, 410)),
        ("iframe", "page.inner", (30, 410)),
    ],
)
async def test_a_press_waits_until_the_browser_displays_the_frame(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, shown: str, inside: str, at: tuple[int, int]
):
    """Until then what is around the frame gets the mouse."""
    from qontinui.hal.implementations.accessibility import cdp_capture

    monkeypatch.setattr(cdp_capture, "_MOUSE_ARRIVES_IN_PAGE_S", 20.0)
    inner = {} if inside == "shop" else {inside: "<p>x</p>"}
    shop = frame(inside, FULL.replace("100%; border", "250px; border")) if inner else "<p>x</p>"
    await tab.show(**{"page": WRONG + SHOWN[shown], "shop": shop, **inner})
    ref = await tab.wait_for()
    sent = send_the_mouse_elsewhere(tab, monkeypatch, *at, until_move=3)
    assert await tab.capture.click_by_ref(ref)
    assert len(await tab.clicked(inside)) == 1
    for name in {"page", "shop"} - {inside}:
        assert await tab.clicked(name) == []
    kinds = [event["type"] for event in sent]
    # Once more after the frame was displayed
    assert kinds == ["mouseMoved"] * 4 + ["mousePressed", "mouseReleased"]


async def test_a_frame_that_the_mouse_never_reaches_is_pressed_at_last(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from qontinui.hal.implementations.accessibility import cdp_capture

    monkeypatch.setattr(cdp_capture, "_MOUSE_ARRIVES_S", 0.5)
    await tab.show(page=WRONG + SHOWN["iframe"], shop="x")
    ref = await tab.wait_for()
    sent = send_the_mouse_elsewhere(tab, monkeypatch, 12, 12, until_move=float("inf"))
    assert await tab.capture.click_by_ref(ref)
    kinds = [event["type"] for event in sent]
    assert kinds == ["mouseMoved"] * (len(kinds) - 2) + ["mousePressed", "mouseReleased"]
    assert caplog.text.count("Nothing shows where the mouse is") == 1
    [process] = tab.devtools.processes[1:]
    async with asyncio.timeout(20):
        while await listeners_of_the_library(tab, process):
            await asyncio.sleep(0.05)


@pytest.mark.parametrize("site", ["page.inner", "shop"])
@pytest.mark.parametrize(
    "on, does",
    [
        ("pointerdown", "style.display = 'none'"),
        ("mousedown", "remove()"),
        ("pointerdown", "style.left = '700px'"),
    ],
)
async def test_a_frame_may_go_away_when_it_is_pressed(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, site: str, on: str, does: str
):
    """The release then goes to what is around it."""
    around = f"""<script>
    window.told = 0;
    window.away = () => {{ told++; document.querySelector("iframe").{does}; }};
    addEventListener("message", away);
    </script>"""
    # A page can reach only into a frame of its own site
    goes = "parent.away()" if site == "page.inner" else "parent.postMessage('', '*')"
    goes = f"<script>go.addEventListener('{on}', () => {goes})</script>"
    await tab.show(**{
        "page": frame(site, BESIDE) + around + frame("bank", "width:9px; height:9px"),
        site: GO + goes,
        "bank": "x",
    })
    ref = await tab.wait_for()
    connection = tab.capture._cdp
    send = connection.send

    async def late(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        if (params or {}).get("type") == "mouseReleased":
            async with asyncio.timeout(20):
                while not await tab.ask("page", "told"):
                    await asyncio.sleep(0.01)
            await asyncio.sleep(0.4)  # until the browser shows the page without the frame
        return await send(method, params, **options)

    monkeypatch.setattr(connection, "send", late)
    assert await tab.capture.click_by_ref(ref)
    assert await tab.ask("page", "told") == 1


HOVERED = """<script>
addEventListener("pointermove", () => parent.postMessage("", "*"), {once: true});
</script>"""


def when_hovered(does: str) -> str:
    """Let a page do something to its first frame, once that says that the mouse came."""
    return f"""<script>
    addEventListener("message", () => {{
      const inner = document.querySelector("iframe");
      {does};
    }}, {{once: true}});
    </script>"""


@pytest.mark.parametrize("delay", [0, 0.05, 0.4])
@pytest.mark.parametrize(
    "does", ["inner.style.display = 'none'", "inner.style.pointerEvents = 'none'", "inner.remove()"]
)
async def test_a_button_whose_preview_goes_away_for_the_mouse_is_clicked(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, does: str, delay: float
):
    preview = frame("shop", "width:480px; height:280px; border:0")
    button = f"<button id=go aria-label=Go style='{BESIDE}'>{preview}</button>"
    await tab.show(page=button + when_hovered(does) + frame("bank"), shop=HOVERED + "x", bank="x")
    ref = await tab.wait_for()
    connection = tab.capture._cdp
    send = connection.send

    async def late(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        if (params or {}).get("type") == "mousePressed":
            await asyncio.sleep(delay)
        return await send(method, params, **options)

    monkeypatch.setattr(connection, "send", late)
    assert await tab.capture.click_by_ref(ref)
    assert await tab.clicked("page") == ["go"]


@pytest.mark.parametrize("site", ["bank", "shop.inner"])
@pytest.mark.parametrize("does", ["inner.remove()", "inner.replaceWith(inner.cloneNode())"])
async def test_a_frame_in_a_frame_may_go_away_for_the_mouse(tab: Tab, site: str, does: str):
    shop = frame(site, FULL) + when_hovered(does)
    await tab.show(**{"page": SHOWN["iframe"], "shop": shop, site: HOVERED + "x"})
    ref = await tab.wait_for()
    await tab.ask(site, "1")
    assert await tab.capture.click_by_ref(ref)
    gets_it = "shop" if "remove" in does else site
    assert len(await tab.clicked(gets_it)) == 1
    assert await tab.clicked("page") == []


HOLDS_THE_PRESS = """<script>go.addEventListener("pointerdown", () => {
  const held = new XMLHttpRequest();
  held.open("GET", "/held", false);
  held.send();
})</script>"""


async def test_the_mouse_is_released_when_the_click_is_cancelled(tab: Tab):
    await tab.show(page=frame("shop"), shop=GO + HOLDS_THE_PRESS)
    ref = await tab.wait_for()
    clicking = asyncio.create_task(tab.capture.click_by_ref(ref))
    async with asyncio.timeout(20):
        await tab.web.is_held.wait()
        clicking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await clicking
        tab.web.go_on.set()
        while await tab.clicked("shop") != ["go"]:
            await asyncio.sleep(0.05)


async def test_a_frame_that_crashes_elsewhere_does_not_fail_a_click(tab: Tab):
    """The browser does not say which frame has an event that is not answered yet."""
    await tab.show(page=GO + HOLDS_THE_PRESS + frame("dead"), dead="x")
    ref = await tab.wait_for()
    [session] = tab.devtools.processes[1:]
    assert session
    process = await process_of(tab, session)
    clicking = asyncio.create_task(tab.capture.click_by_ref(ref))
    async with asyncio.timeout(20):
        await tab.web.is_held.wait()
        await crash_the_frame(tab, process)
        tab.web.go_on.set()
        assert await clicking is True
    assert await tab.clicked("page") == ["go"]


async def test_a_frame_that_the_mouse_reached_is_clicked_however_slowly_it_draws(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
):
    from qontinui.hal.implementations.accessibility import cdp_capture

    await tab.show(page=frame("shop"), shop=GO)
    ref = await tab.wait_for()
    drawn = tab.capture._wait_until_drawn
    waited = 0

    async def draw_slowly(*args: Any) -> None:
        nonlocal waited
        waited += 1
        await drawn(*args)
        if waited > 1:  # the first is before the mouse is moved
            await asyncio.sleep(1)

    monkeypatch.setattr(tab.capture, "_wait_until_drawn", draw_slowly)
    monkeypatch.setattr(cdp_capture, "_MOUSE_ARRIVES_S", 1)
    send_the_mouse_elsewhere(tab, monkeypatch, 20, 80, until_move=2)
    assert await tab.capture.click_by_ref(ref) is True
    assert waited > 1
    assert await tab.clicked("shop") == ["go"]


@pytest.mark.parametrize("beside", ["", "shop"], ids=["alone", "beside a frame"])
@pytest.mark.parametrize("on", ["pointerdown", "click"])
async def test_a_tab_that_closes_itself_on_a_click_was_clicked(tab: Tab, on: str, beside: str):
    """The browser often answers the click no more then."""
    popup = f"<button on{on}='window.close()'>Go</button>" + (frame(beside) if beside else "")
    await tab.show(page="x", page__popup=popup, shop="x")
    opens = f"!!window.open({json.dumps(tab.web.url('page.popup'))})"
    refs = tab.capture._persistence_dir

    async def tabs() -> list[str]:
        async with session.get(f"http://127.0.0.1:{tab.port}/json") as listed:
            return [target["url"] for target in await listed.json() if target["type"] == "page"]

    async with aiohttp.ClientSession() as session:
        for _ in range(20):
            opening = {"expression": opens, "userGesture": True, "returnByValue": True}
            answer = await tab.devtools.command("Runtime.evaluate", opening)
            assert answer["result"]["value"]
            async with asyncio.timeout(20):
                while not any(url.endswith("/popup") for url in await tabs()):
                    await asyncio.sleep(0.02)
            await tab.capture.disconnect()
            tab.capture = CDPAccessibilityCapture()
            tab.capture._persistence_dir = refs
            assert await tab.capture.connect("/popup", port=tab.port)
            assert await tab.capture.click_by_ref(await tab.wait_for())
            async with asyncio.timeout(20):
                while len(await tabs()) > 1:
                    await asyncio.sleep(0.02)


CLOSED = """<div id=host></div><script>
host.attachShadow({mode: "closed"}).innerHTML =
  `<iframe src="${INNER}" style="position:fixed; inset:0; width:100%; height:100%"></iframe>`;
</script>"""


@pytest.mark.parametrize(
    "inside, shop", [("shop", KEEPS_ALL_MOVES), ("bank", CLOSED)], ids=["keeps moves", "closed"]
)
async def test_a_frame_that_does_not_tell_of_the_mouse_is_clicked_at_last(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, inside: str, shop: str
):
    from qontinui.hal.implementations.accessibility import cdp_capture

    monkeypatch.setattr(cdp_capture, "_MOUSE_ARRIVES_S", 0.5)
    shop = shop.replace("${INNER}", tab.web.url("bank"))
    await tab.show(page=SHOWN["iframe"], shop="<p>x</p>" + shop, bank="<p>x</p>")
    await tab.ask(inside, "1")
    assert await tab.capture.click_by_ref(await tab.wait_for())
    assert len(await tab.clicked(inside)) == 1
    assert await tab.clicked("page") == []


@pytest.mark.parametrize("name", ["page", "shop"])
async def test_the_border_and_padding_of_a_frame_are_around_it(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, name: str
):
    from qontinui.hal.implementations.accessibility import cdp_capture

    monkeypatch.setattr(cdp_capture, "_MOUSE_ARRIVES_S", 60.0)
    monkeypatch.setattr(cdp_capture, "_MOUSE_ARRIVES_IN_PAGE_S", 60.0)
    padded = frame("bank", "padding-top:200px; height:50px; width:400px; border:9px solid")
    pages = {"page": f"{AROUND}{padded}</div>"}
    if name == "shop":
        pages = {"page": SHOWN["iframe"], "shop": f"<body style='margin:0'>{padded}"}
    await tab.show(**pages, bank="<p>x</p>")
    async with asyncio.timeout(20):
        assert await tab.capture.click_by_ref(await tab.wait_for())
    assert await tab.clicked(name) == ["IFRAME"]
    assert await tab.clicked("bank") == []


async def test_moves_that_the_browser_accepts_late_come_to_an_end(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
):
    from qontinui.hal.implementations.accessibility import cdp_capture

    monkeypatch.setattr(cdp_capture, "_MOUSE_MOVES_S", 1.0)
    await tab.show(page=WRONG + SHOWN["iframe"], shop="x")
    ref = await tab.wait_for()
    sent = send_the_mouse_elsewhere(tab, monkeypatch, 12, 12, until_move=float("inf"))
    connection = tab.capture._cdp
    send = connection.send

    async def late(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        if method == "Input.dispatchMouseEvent":
            await asyncio.sleep(0.6)
        return await send(method, params, **options)

    monkeypatch.setattr(connection, "send", late)
    assert await tab.capture.click_by_ref(ref)
    kinds = [event["type"] for event in sent]
    assert kinds[-2:] == ["mousePressed", "mouseReleased"]
    assert len(kinds) <= 4


PICTURE = "data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22/%3E"
PIXEL = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"


@pytest.mark.parametrize(
    "shown",
    [
        f"<object aria-label=Go role=button data='{PIXEL}' style='width:90px; height:90px'></object>",
        f"<embed aria-label=Go role=button src='{PIXEL}' style='width:90px; height:90px'>",
        f"<iframe title=Go src='{PICTURE}'></iframe>",
        "<iframe title=Go srcdoc='<p>x</p>'></iframe>",
        "<iframe title=Go sandbox srcdoc='<p>x</p>'></iframe>",
        frame("shop", "transform:rotate(30deg)", title="Go"),
        frame("closed", title="Go"),
    ],
    ids=["object", "embed", "svg", "same site", "sandbox", "turned", "refused"],
)
async def test_what_a_frame_shows_does_not_keep_it_from_being_clicked(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, shown: str
):
    from qontinui.hal.implementations.accessibility import cdp_capture

    monkeypatch.setattr(cdp_capture, "_MOUSE_ARRIVES_IN_PAGE_S", 60.0)
    await tab.show(page=shown + frame("bank"), shop="<p>x</p>", bank="x", closed="x")
    async with asyncio.timeout(20):
        assert await tab.capture.click_by_ref(await tab.wait_for())


async def test_a_frame_that_crashed_can_be_clicked(tab: Tab):
    await tab.show(page=frame("dead", title="Go"), dead="x")
    ref = await tab.wait_for()
    await crash_the_frame(tab)
    assert await tab.capture.click_by_ref(ref)
    assert await tab.clicked("page") == ["IFRAME"]


async def test_a_frame_can_forget_elements_that_were_found(tab: Tab):
    # A site that no other test uses, as the browser counts the nodes of a process
    await tab.show(page=frame("memory"), memory="<input aria-label=Go><p></p>")
    [process] = tab.devtools.processes[1:]
    counts = []
    for _ in range(3):
        await tab.ask(
            "memory",
            "document.querySelector('p').replaceChildren("
            "...Array.from({length: 100}, () => document.createElement('button')))",
        )
        for node in await tab.nodes():
            await tab.capture.focus_by_ref(node.ref)
        [ref] = await tab.refs()
        assert await tab.capture.type_by_ref(ref, "x")
        await tab.devtools.command("HeapProfiler.collectGarbage", process=process)
        counters = await tab.devtools.command("Memory.getDOMCounters", process=process)
        counts.append(counters["nodes"])
    assert counts[2] - counts[1] < 50, counts


async def test_vanish_ends_beside_a_frame_that_refuses_to_be_framed(
    tab: Tab, run: Callable[..., Any]
):
    await tab.show(page=f"<p>Text</p>{frame('closed')}", closed="x")
    assert await run("VANISH", "Go", maxWaitTime=20_000)
