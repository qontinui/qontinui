"""Frames of other sites, which Chromium runs in processes of their own.

The pages come from a local server under several host names, each a site to the browser.
Playwright only names the browser, as it halts new frames of other sites for a moment.
The tab is driven without the library's own code, which could hide its faults.
"""

import asyncio
import base64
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
import pytest
import pytest_asyncio
from aiohttp import web
from PIL import Image, ImageChops
from playwright.async_api import async_playwright
from qontinui_schemas.accessibility import AccessibilityNode, AccessibilityRole

from qontinui.action_executors import DelegatingActionExecutor
from qontinui.config import Action
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.hal import config as hal_config
from qontinui.hal.config import HALConfig
from qontinui.hal.implementations.accessibility.cdp_capture import CDPAccessibilityCapture
from qontinui.mock.mock_mode_manager import MockModeManager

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

    def url(self, name: str) -> str:
        site, _, path = name.partition(".")
        return f"http://{site}.localhost:{self._port}/{path}"

    async def answer(self, request: web.Request) -> web.Response:
        if request.path == "/held":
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
    chosen = profile / "DevToolsActivePort"
    try:
        async with asyncio.timeout(60):
            while not (chosen.exists() and "\n" in chosen.read_text()):
                assert process.returncode is None, "The browser did not start"
                await asyncio.sleep(0.1)
        yield int(chosen.read_text().splitlines()[0])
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


@pytest_asyncio.fixture(loop_scope="module")
async def tab(chromium: int, served: Web, tmp_path: Path) -> AsyncIterator[Tab]:
    tabs = f"http://127.0.0.1:{chromium}/json"
    async with aiohttp.ClientSession() as session:
        async with session.put(f"{tabs}/new") as answer:
            opened = await answer.json()
        devtools = DevTools(
            await session.ws_connect(opened["webSocketDebuggerUrl"], max_msg_size=0)
        )
        await devtools.begin()
        served.go_on.clear()
        tab = Tab(devtools, chromium, served, tmp_path)
        try:
            yield tab
        finally:
            served.go_on.set()
            await tab.capture.disconnect()
            await devtools.end()
            async with session.get(f"{tabs}/close/{opened['id']}"):
                pass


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
    """Make a change after so many answers to a command; the page is asked first."""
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


async def test_a_frame_that_changes_its_process_while_the_page_is_read_counts(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
):
    await tab.show(page=f"<p>Text</p>{frame('shop')}", shop=GO, page__inner=GO)
    while_reading(tab, monkeypatch, lambda: tab.go_to("page.inner"))
    assert await tab.refs() == []
    assert tab.capture.is_partial
    await tab.wait_for()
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

    async def run(action_type: str, name: str, **config: Any) -> bool:
        target = {"type": "accessibility", "name": name, "cdpPort": tab.port}
        action = Action(id="a", type=action_type, config={"target": target, **config})
        return await asyncio.to_thread(
            lambda: asyncio.run(executor.run_action(action)).success
        )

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
    "crashed": (["dead"], {"page": frame("dead")}),
}


@pytest.mark.parametrize("how", DEAD)
async def test_a_frame_that_died_does_not_hold_up_the_page(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, how: str
):
    from qontinui.hal.implementations.accessibility import cdp_frames

    monkeypatch.setattr(cdp_frames, "_FRAMES_ANSWER_S", 6.0, raising=False)
    dying, pages = DEAD[how]
    await tab.show(**{"dead": "x", **pages, "page": GO + pages["page"]})
    assert await run("CLICK", "Go")

    if how == "crashed":
        for process in tab.devtools.processes[1:]:
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(1):
                    await tab.devtools.command("Page.crash", process=process)
    else:
        for name in dying:
            await tab.halt(name)

    async def seconds(action: str, name: str, succeeds: bool, **config: Any) -> float:
        start = time.monotonic()
        assert await run(action, name, **config) is succeeds
        return time.monotonic() - start

    # The first one waits for the frame, but for a crashed one; the others know
    assert await seconds("CLICK", "Go", True) < (6 if how == "crashed" else 15)
    assert await seconds("CLICK", "Go", True) < 6
    assert await seconds("FIND", "Go", True) < 6
    assert await seconds("VANISH", "Nowhere", False, maxWaitTime=300) < 6
    assert await tab.clicked("page") == ["go"] * 3

    tab.web.go_on.set()
    if how == "crashed":
        await tab.go_to("dead")
    assert await run("VANISH", "Nowhere", maxWaitTime=30_000)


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
    "start, to", [("", "shop"), ("shop", "page.inner"), ("page.inner", "shop"), ("shop", "bank")]
)
async def test_a_frame_that_moves_while_the_page_is_read_is_missed_by_no_one(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, kind: str, start: str, to: str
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

    while_reading(tab, monkeypatch, move, after="Page.getFrameTree")
    found = await tab.refs()
    assert found or tab.capture.is_partial
    await tab.wait_for()
    assert not tab.capture.is_partial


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


# More than a frame can tell of in the limits below, on any computer
MANY = "".join(f"<p>{i}</p>" for i in range(8000))


@pytest.fixture
def short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from qontinui.hal.implementations.accessibility import cdp_frames

    monkeypatch.setattr(cdp_frames, "_FRAMES_ANSWER_S", 0.05)


@pytest.mark.usefixtures("short_limit")
async def test_a_frame_slower_than_the_limit_is_found_in_the_end(tab: Tab, run: Callable[..., Any]):
    await tab.show(page=GO + frame("shop"), shop=f"<button id=slow>Slow</button>{MANY}")
    assert await run("VANISH", "Slow", maxWaitTime=300) is False
    waits = {"searchOptions": {"timeout": 60_000}}
    assert await run("FIND", "Slow", **waits)
    assert await run("CLICK", "Slow")  # looks once
    assert await tab.clicked("shop") == ["slow"]
    assert await run("VANISH", "Nowhere", maxWaitTime=60_000)
    await tab.ask("shop", "document.querySelector('#slow').textContent = 'Changed'")
    assert await run("VANISH", "Changed", maxWaitTime=300) is False
    assert await run("VANISH", "Slow", maxWaitTime=60_000)
    assert await run("FIND", "Changed", **waits)


@pytest.mark.usefixtures("short_limit")
@pytest.mark.parametrize(
    "change",
    [
        "document.querySelector('#slow').setAttribute('aria-label', 'New')",
        "document.querySelector('#host').shadowRoot.append(new Text('New'))",
        "document.querySelector('p').attachShadow({mode: 'open'}).innerHTML = 'New'",
        "document.querySelector('iframe').contentDocument.body.append('New')",
        "document.querySelector('iframe').src += '#x'; location.hash = 'New';"
        "document.body.append('New')",
    ],
    ids=["attribute", "in a component", "new component", "in a frame", "address"],
)
async def test_what_was_read_of_a_slow_frame_is_used_until_it_changes(tab: Tab, change: str):
    html = (
        "<button id=slow>Slow</button><div id=host></div><script>"
        "document.querySelector('#host').attachShadow({mode: 'open'}).innerHTML = '<p>x</p>'"
        f"</script>{frame('shop.inner')}{MANY}"
    )
    await tab.show(page=frame("shop"), shop=html, shop__inner="<p>y</p>")
    reads = 0
    connection = tab.capture._cdp
    send = connection.send

    async def counted(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        nonlocal reads
        is_of_frame = options.get("session") not in (None, connection.page)
        reads += method == "Accessibility.getFullAXTree" and is_of_frame
        return await send(method, params, **options)

    connection.send = counted  # type: ignore[method-assign]

    async def complete() -> list[AccessibilityNode]:
        async with asyncio.timeout(60):
            while True:
                nodes = await tab.nodes()
                if not tab.capture.is_partial:
                    return nodes
                await asyncio.sleep(0.05)

    await complete()
    before = reads
    names = [node.name for node in await tab.nodes()]
    assert "Slow" in names and "New" not in names
    assert (reads, tab.capture.is_partial) == (before, False)
    await tab.ask("shop", change)
    names = [node.name for node in await complete()]
    assert "New" in names


@pytest.mark.parametrize("was_quick", [False, True], ids=["first read", "quick before"])
async def test_a_late_read_of_a_frame_that_changed_is_not_the_whole(
    tab: Tab, monkeypatch: pytest.MonkeyPatch, was_quick: bool
):
    from qontinui.hal.implementations.accessibility import cdp_frames

    await tab.show(page=f"<p>Text</p>{frame('shop')}", shop=GO)
    if was_quick:
        await tab.wait_for()
    monkeypatch.setattr(cdp_frames, "_FRAMES_ANSWER_S", 4.0)
    connection = tab.capture._cdp
    send = connection.send
    may_arrive = asyncio.Event()
    arrived = asyncio.Event()

    async def held(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        answer = await send(method, params, **options)
        if method == "Accessibility.getFullAXTree" and options["session"] is not connection.page:
            await may_arrive.wait()
            arrived.set()
        return answer

    async def look() -> tuple[list[str | None], bool, float]:
        start = time.monotonic()
        async with asyncio.timeout(20):
            names = [node.name for node in await tab.nodes()]
        return names, tab.capture.is_partial, time.monotonic() - start

    monkeypatch.setattr(connection, "send", held)
    names, is_partial, seconds = await look()
    assert "Go" not in names and is_partial and seconds >= 4
    await tab.ask("shop", "document.body.append('New')")
    may_arrive.set()
    async with asyncio.timeout(20):
        await arrived.wait()
    await asyncio.sleep(0.5)
    may_arrive.clear()
    names, is_partial, _ = await look()
    assert "Go" in names and "New" not in names and is_partial

    # It is read again, but no capture waits for it as long as the first one did
    names, is_partial, seconds = await look()
    assert "Go" not in names and is_partial and seconds < 4
    may_arrive.set()
    async with asyncio.timeout(20):
        while is_partial:
            names, is_partial, _ = await look()
            await asyncio.sleep(0.05)
    assert "New" in names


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
    assert kinds == ["mouseMoved"] * 3 + ["mousePressed", "mouseReleased"]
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


async def test_a_frame_itself_can_be_clicked(tab: Tab):
    await tab.show(page=frame("shop", title="Go"), shop="<p style='height:100px'>x</p>")
    assert await tab.capture.click_by_ref(await tab.wait_for())
    assert len(await tab.clicked("shop")) == 1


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
