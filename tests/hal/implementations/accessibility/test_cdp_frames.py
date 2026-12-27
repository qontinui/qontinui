"""Frames of other sites, which Chromium runs in processes of their own.

The pages come from a local server under several host names, each a site to the browser.
Playwright only names the browser: it halts new frames of other sites for a moment, and
with a second client attached they sometimes never go on.
"""

import asyncio
import base64
import io
import json
import socket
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
from qontinui.hal.implementations.accessibility import cdp_frames
from qontinui.hal.implementations.accessibility.cdp_capture import CDPAccessibilityCapture
from qontinui.hal.implementations.accessibility.cdp_connection import CdpConnection
from qontinui.mock.mock_mode_manager import MockModeManager

# One browser serves all tests, as starting and closing it is slow
pytestmark = pytest.mark.asyncio(loop_scope="module")

GO = "<button id=go>Go</button>"
FAR = "<div style='height:3000px'></div>"
RECORD = """<!doctype html><script>
window.clicked = [];
addEventListener("click", e => clicked.push(e.target.id || e.target.nodeName), true);
</script>"""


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


class Web:
    """Serves one page per name. The part of a name before the dot is its site."""

    def __init__(self, port: int) -> None:
        self.pages: dict[str, str] = {}
        self._port = port

    def url(self, name: str) -> str:
        site, _, path = name.partition(".")
        return f"http://{site}.localhost:{self._port}/{path}"

    async def answer(self, request: web.Request) -> web.Response:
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


class Tab:
    """A tab, driven over a connection of its own beside that of the capture."""

    def __init__(self, page: CdpConnection, port: int, served: Web, refs: Path) -> None:
        self.page = page
        self.port = port
        self.web = served
        self.capture = CDPAccessibilityCapture()
        self.capture._persistence_dir = refs

    async def show(self, **pages: str) -> None:
        """Go to the page of that name, with the others for its frames."""
        self.web.pages = {name.replace("__", "."): html for name, html in pages.items()}
        await self.page.send("Page.navigate", {"url": self.web.url("page")})
        await self.ask("page", "1")
        assert await self.capture.connect(port=self.port)

    async def go_to(self, name: str) -> None:
        """Let the frame of the page show another page."""
        address = json.dumps(self.web.url(name))
        await self.ask("page", f"document.querySelector('iframe').src = {address}")
        await self.ask(name, "1")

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
                await self.page.wait_for_frames(20)
                for session in [self.page.page, *self.page.frame_sessions]:
                    try:
                        answer = await self.page.send(
                            "Runtime.evaluate",
                            {"expression": expression, "returnByValue": True},
                            session=session,
                        )
                    except RuntimeError:
                        continue  # the frame is being replaced
                    assert "exceptionDetails" not in answer, answer
                    if value := answer["result"].get("value"):
                        return value[0]
                await asyncio.sleep(0.05)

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
        page = CdpConnection(
            await session.ws_connect(opened["webSocketDebuggerUrl"], max_msg_size=0)
        )
        await page.start()
        tab = Tab(page, chromium, served, tmp_path)
        try:
            yield tab
        finally:
            await tab.capture.disconnect()
            await page.close()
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
        {"page": "<object type=text/html data='shop://' style='width:400px'></object>"},
    ),
    "in an embed element": (
        "shop",
        {"page": "<embed type=text/html src='shop://' style='width:400px'>"},
    ),
    "in a frame without a role": ("shop", {"page": frame("shop", role="presentation")}),
}
AT = pytest.mark.parametrize("name, around", PLACES.values(), ids=PLACES)


def show(tab: Tab, name: str, around: dict[str, str], html: str) -> Any:
    pages = {**around, name: html}
    return tab.show(**{key.replace(".", "__"): value for key, value in pages.items()})


@AT
async def test_an_element_is_clicked(tab: Tab, name: str, around: dict[str, str]):
    await show(tab, name, around, f"{FAR}{GO}<button id=other>Other</button>{FAR}")
    [ref] = await tab.refs()
    assert not tab.capture.is_partial
    # Pressing in a turned frame is refused, as in one of the page's own site
    is_turned = "rotate" in around["page"]
    assert await tab.capture.click_by_ref(ref) is not is_turned
    assert await tab.clicked(name) == ([] if is_turned else ["go"])
    assert await tab.clicked("page") == []


@AT
async def test_bounds_are_those_in_the_page(tab: Tab, name: str, around: dict[str, str]):
    style = "background:rgb(255,0,255); color:transparent; border:0; padding:0; width:60px"
    await show(tab, name, around, f"<button id=go style='{style}; height:30px'>Go</button>")
    [ref] = await tab.refs()
    await tab.capture.click_by_ref(ref)  # scrolls to it
    bounds = await tab.capture.get_bounds_by_ref(ref)
    assert bounds
    data = (await tab.page.send("Page.captureScreenshot"))["data"]
    picture = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    red, green, blue = picture.split()
    seen = ImageChops.multiply(ImageChops.multiply(red, blue), ImageChops.invert(green))
    box = seen.point(lambda value: 255 * (value > 200)).getbbox()
    assert box
    mine = (bounds.x, bounds.y, bounds.x + bounds.width, bounds.y + bounds.height)
    assert mine == pytest.approx(box, abs=2)


@AT
async def test_a_field_gets_the_text_and_enter(tab: Tab, name: str, around: dict[str, str]):
    field = "<input aria-label=Go value=old onkeydown='window.key = event.key'>"
    await show(tab, name, around, field)
    [ref] = await tab.refs()
    assert await tab.capture.type_by_ref(ref, "new", clear_first=True)
    assert await tab.capture.insert_text("er")
    assert await tab.capture.press_enter()
    held = await tab.ask(name, "[document.querySelector('input').value, window.key]")
    assert held == ["newer", "Enter"]


async def test_equal_node_numbers_are_told_apart(tab: Tab):
    def buttons(name: str) -> str:
        return "".join(f"<button id={name}{i} aria-label={name}{i}></button>" for i in range(300))

    # A site that no other test uses, so that its process starts to count anew
    await tab.show(page=frame("fresh") + buttons("p"), fresh=buttons("f"))
    by_name = {node.name: node for node in await tab.nodes() if node.role.value == "button"}
    numbers: dict[str, dict[int, str]] = {"p": {}, "f": {}}
    for name, node in by_name.items():
        assert name and node.automation_id
        dom_node = cdp_frames.DomNode.parse(node.automation_id)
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
    tab: Tab, monkeypatch: pytest.MonkeyPatch, change: Callable[[], Any]
) -> None:
    """Make a change to the page after its own tree was read, before that of its frames."""
    connection = tab.capture._cdp
    send = connection.send

    async def changed(method: str, params: Any = None, **options: Any) -> dict[str, Any]:
        answer = await send(method, params, **options)
        if method == "Accessibility.getFullAXTree":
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


@pytest.mark.parametrize("name, around", [PLACES["in a frame"], PLACES["two sites deep"]])
async def test_vanish_sees_an_element_in_a_cross_site_frame(
    tab: Tab, run: Callable[..., Any], name: str, around: dict[str, str]
):
    await show(tab, name, around, GO)
    assert await run("VANISH", "Go", maxWaitTime=300) is False
    assert await run("CLICK", "Go")
    assert await tab.clicked(name) == ["go"]
    await tab.ask(name, "document.querySelector('#go').remove()")
    assert await run("VANISH", "Go", maxWaitTime=20_000)


@pytest.mark.parametrize("place", ["in a frame", "in an object element"])
async def test_vanish_waits_for_a_frame_that_does_not_answer(
    tab: Tab, run: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, place: str
):
    monkeypatch.setattr(cdp_frames, "_FRAMES_READY_S", 0.5)
    await show(tab, *PLACES[place], "<p>Text</p>")
    await tab.ask(
        "shop", "setTimeout(() => { const end = Date.now() + 6000; while (Date.now() < end); })"
    )
    assert await run("VANISH", "Go", maxWaitTime=300) is False
    assert await run("VANISH", "Go", maxWaitTime=30_000)


async def test_vanish_ends_beside_a_frame_that_refuses_to_be_framed(
    tab: Tab, run: Callable[..., Any]
):
    await tab.show(page=f"<p>Text</p>{frame('closed')}", closed="x")
    assert await run("VANISH", "Go", maxWaitTime=20_000)
