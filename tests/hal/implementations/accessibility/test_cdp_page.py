"""The browser capture against a real page: what it clicks and what gets the text."""

import socket
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from playwright.async_api import Browser as Chromium
from playwright.async_api import Page, async_playwright
from qontinui_schemas.accessibility import AccessibilityNode, AccessibilityRole

from qontinui.hal.implementations.accessibility.cdp_capture import CDPAccessibilityCapture

# One browser serves all tests, as starting and closing it is slow
pytestmark = pytest.mark.asyncio(loop_scope="module")

COVER = "position:fixed;inset:0"
SHADOW = """<script>
customElements.define("x-button", class extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({mode: "open"}).innerHTML = "<button><slot></slot></button>";
  }
});
customElements.define("x-input", class extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({mode: "open", delegatesFocus: true}).innerHTML = "<input>";
  }
});
</script>"""
# Each one-character field passes the focus on
CODE = """<input aria-label=Go maxlength=1 oninput="b.focus()">
<input id=b maxlength=1 oninput="next.focus()">"""

SILENT = "<script>addEventListener('input', e => e.stopImmediatePropagation(), true)</script>"
SWITCH = "<style>input {position:absolute;left:400px;width:0;height:0;opacity:0;margin:0}</style>"
SR_ONLY = (
    "<style>input, .hidden {position:absolute;width:1px;height:1px;margin:-1px;overflow:hidden;"
    "clip:rect(0,0,0,0);white-space:nowrap;border:0;padding:0}</style>"
)


class Browser:
    def __init__(self, page: Page, port: int, refs: Path) -> None:
        self.page = page
        self.capture = CDPAccessibilityCapture()
        self.capture._persistence_dir = refs
        self._port = port

    async def show(self, html: str) -> str:
        """Show a page, and get the ref of its element that is named Go."""
        await self.page.set_content(html)
        await self.page.evaluate(
            """() => {
              window.clicked = [];
              document.addEventListener(
                "click", e => clicked.push(e.target.id || e.target.nodeName), true
              );
            }"""
        )
        assert await self.capture.connect(port=self._port)
        nodes = [(await self.capture.capture_tree()).root]
        for node in nodes:
            nodes.extend(node.children)
        return next(ref for ref in map(self._ref_of_go, nodes) if ref)

    @staticmethod
    def _ref_of_go(node: AccessibilityNode) -> str | None:
        return node.ref if node.name == "Go" else None

    async def values(self) -> list[Any]:
        return list(
            await self.page.evaluate(
                "() => [...document.querySelectorAll('input')].map(i => i.value)"
            )
        )


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def chromium() -> AsyncIterator[tuple[Chromium, int]]:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    async with async_playwright() as playwright:
        chromium = await playwright.chromium.launch(
            args=[f"--remote-debugging-port={port}"]
        )
        yield chromium, port
        await chromium.close()


@pytest_asyncio.fixture(loop_scope="module")
async def browser(
    chromium: tuple[Chromium, int], tmp_path: Path
) -> AsyncIterator[Browser]:
    process, port = chromium
    page = await process.new_page()
    browser = Browser(page, port, tmp_path)
    try:
        yield browser
    finally:
        await browser.capture.disconnect()
        await page.close()


@pytest.mark.parametrize(
    "html, clicked",
    [
        ("<button id=go>Go</button>", ["go"]),
        ("<div style='height:3000px'></div><button id=go>Go</button>", ["go"]),
        (f"{SHADOW}<x-button id=go>Go</x-button>", ["go"]),
        (f"{SHADOW}<x-button id=go><b id=label>Go</b></x-button>", ["label"]),
        ("<label><input id=go type=checkbox style='opacity:0'>Go</label>", ["go"]),
        # A switch: its checkbox has no size and lies outside the label that draws it
        (
            f"{SWITCH}<label id=switch><input id=go type=checkbox>Go</label>",
            ["switch", "go"],
        ),
        # The same, but its label has a link in the middle
        (
            f"{SWITCH}<label id=switch style='display:block;width:300px;text-align:center'>"
            "<input id=go type=checkbox aria-label=Go><a href='#'>terms and conditions</a>"
            "</label>",
            ["switch", "go"],
        ),
        (f"{SWITCH}<label><input type=checkbox aria-label=Go><button>Delete</button></label>", []),
        # Hidden but for screen readers, with a label before or around it
        (f"{SR_ONLY}<label id=box for=go>Go</label><input id=go type=checkbox>", ["box", "go"]),
        (f"{SR_ONLY}<label id=box><input id=go type=radio>Go</label>", ["box", "go"]),
        (
            f"{SR_ONLY}<label class=hidden for=go>Go</label><input id=go type=checkbox"
            " aria-label=Go><label id=box for=go>x</label>",
            ["box", "go"],
        ),
        (f"<button id=go>Go</button><div style='{COVER}'></div>", []),
        ("<div id=go contenteditable role=textbox aria-label=Go style='height:4000px'></div>", ["go"]),
        # Scrolled under a fixed header
        (
            "<div style='position:fixed;top:0;width:100%;height:100px;background:red'></div>"
            "<button id=go style='margin:1000px 0 3000px'>Go</button>"
            "<img src='data:,' onerror='scrollTo(0, 980)'>",
            ["go"],
        ),
        (f"{SHADOW}<x-button>Go</x-button><div style='{COVER}'></div>", []),
        ("<div><button style='pointer-events:none'>Go</button></div>", []),
        # Another part of the link is over its picture
        (
            f"<a href='#' aria-label=Card><img alt=Go width=20 height=20 src='data:,'>"
            f"<p style='{COVER}'></p></a>",
            [],
        ),
        # Something that opens over the button when the mouse gets there
        (
            f"<style>#menu {{{COVER};display:none}} div:hover > #menu {{display:block}}"
            "</style><div><button>Go</button><p id=menu></p></div>",
            [],
        ),
    ],
)
async def test_only_the_element_itself_is_clicked(
    browser: Browser, html: str, clicked: list[str]
):
    ref = await browser.show(html)
    assert await browser.capture.get_bounds_by_ref(ref)
    assert await browser.capture.click_by_ref(ref) is bool(clicked)
    assert await browser.page.evaluate("clicked") == clicked


async def test_a_button_in_a_scaled_frame_is_clicked(browser: Browser):
    ref = await browser.show(
        """<iframe style="transform:scale(.5);border:5px solid;padding:7px"
        srcdoc="<button onclick='parent.clicked.push(1)'>Go</button>"></iframe>"""
    )
    assert await browser.capture.click_by_ref(ref)
    assert await browser.page.evaluate("clicked") == [1]


@pytest.mark.parametrize(
    "html, text",
    [
        ("<input id=go aria-label=Go value=old>", "document.querySelector('input').value"),
        ("<div contenteditable role=textbox aria-label=Go>old</div>", "document.querySelector('div').innerText"),
        (f"{SHADOW}<x-input role=textbox aria-label=Go></x-input>", "document.querySelector('x-input').shadowRoot.activeElement.value"),
    ],
)
async def test_a_field_gets_the_new_text_only(browser: Browser, html: str, text: str):
    ref = await browser.show(html)
    assert await browser.capture.type_by_ref(ref, "new", clear_first=True)
    assert await browser.page.evaluate(text) == "new"


@pytest.mark.parametrize(
    "field",
    [
        "<input id=go aria-label=Go value=100>",
        "<input id=go aria-label=Go type=number value=100>",
        "<input id=go aria-label=Go type=password value=100>",
        "<textarea id=go aria-label=Go>100</textarea>",
        "<div id=go aria-label=Go role=textbox contenteditable>1<b>00</b></div>",
    ],
)
async def test_a_page_that_filters_keys_gets_the_text(browser: Browser, field: str):
    ref = await browser.show(field)
    await browser.page.evaluate("addEventListener('keydown', e => e.preventDefault(), true)")
    held = []
    for text, clear_first in [("5", False), ("7", True), ("", True)]:
        assert await browser.capture.type_by_ref(ref, text, clear_first=clear_first)
        held.append(await browser.page.evaluate("go.value ?? go.textContent"))
    assert held == ["1005", "7", ""]


async def test_a_length_limit_counts_when_text_is_replaced(browser: Browser):
    ref = await browser.show("<input aria-label=Go maxlength=2 value=12>")
    assert await browser.capture.type_by_ref(ref, "34", clear_first=True)
    assert await browser.capture.type_by_ref(ref, "567", clear_first=True) is False


async def test_watching_the_text_leaves_no_errors_in_the_page(browser: Browser):
    errors: list[Any] = []
    browser.page.on("pageerror", lambda error: errors.append(error))
    ref = await browser.show(
        "<input aria-label=Go onbeforeinput='this.dispatchEvent(new Event(`input`))'>"
    )
    assert await browser.capture.type_by_ref(ref, "x")
    assert errors == []


@pytest.mark.parametrize(
    "then",
    [
        "go.disabled = true",
        "go.type = 'checkbox'",
        "go.type = 'date'; go.value = '2026-01-02'",
        "cover.showModal()",
    ],
)
async def test_a_field_that_no_longer_takes_text_gets_none(browser: Browser, then: str):
    ref = await browser.show(
        f"<input id=go aria-label=Go value=old><dialog id=cover style='{COVER}'></dialog>"
    )
    await browser.page.evaluate(then)
    before = await browser.values()
    assert await browser.capture.type_by_ref(ref, "x", clear_first=True) is False
    assert await browser.values() == before


@pytest.mark.parametrize(
    "field, text, taken",
    [
        ("<input type=number aria-label=Go>", "12", True),
        ("<input type=number aria-label=Go>", "abc", False),
        ("<input type=date aria-label=Go>", "12", False),
        ("<input aria-label=Go maxlength=1 value=1>", "2", False),
        ("<input aria-label=Go maxlength=2>", "abc", False),
        ("<input aria-label=Go>", "a\nb", True),
        ("<textarea aria-label=Go></textarea>", "a\nb\U0001f600", True),
        ("<div contenteditable role=textbox aria-label=Go></div>", "a\nb", True),
        ("<input aria-label=Go oninput='this.value = this.defaultValue'>", "x", True),
        ("<input aria-label=Go>", "x\n", True),
        ("<input aria-label=Go type=number>", "x\n", False),
        # The page keeps its input events to itself
        (f"{SILENT}<input aria-label=Go>", "abc", True),
        (f"{SILENT}<input aria-label=Go value=abc maxlength=4>", "abc", False),
        # Fields that refuse letters, and one that writes them in capitals
        ("<input aria-label=Go onbeforeinput='/[a-z]/.test(event.data) && event.preventDefault()'>", "1a", False),
        (
            "<input aria-label=Go onbeforeinput="
            "'event.preventDefault(); this.value += event.data.toUpperCase()'>",
            "a",
            True,
        ),
        # An editor that inserts the text itself
        (
            "<div contenteditable role=textbox aria-label=Go onbeforeinput="
            "'event.preventDefault(); this.textContent += event.data'></div>",
            "x",
            True,
        ),
    ],
)
async def test_typing_tells_whether_the_field_took_the_text(
    browser: Browser, field: str, text: str, taken: bool
):
    ref = await browser.show(field)
    assert await browser.capture.type_by_ref(ref, text) is taken


async def test_a_page_is_a_document(browser: Browser):
    await browser.show("<title>Shop</title><button>Go</button>")
    root = (await browser.capture.capture_tree()).root
    assert (root.role, root.name) == (AccessibilityRole.DOCUMENT, "Shop")


async def test_the_page_can_forget_elements_that_were_found(browser: Browser):
    ref = await browser.show("<input aria-label=Go><p></p>")
    devtools = await browser.page.context.new_cdp_session(browser.page)
    counts = []
    for _ in range(3):
        await browser.page.evaluate(
            """() => {
              const buttons = Array.from({length: 100}, () => document.createElement("button"));
              document.querySelector("p").replaceChildren(...buttons);
            }"""
        )
        nodes = [(await browser.capture.capture_tree()).root]
        for node in nodes:
            nodes.extend(node.children)
            await browser.capture.get_bounds_by_ref(node.ref)
        ref = next(node.ref for node in nodes if node.name == "Go")
        assert await browser.capture.type_by_ref(ref, "x")
        await devtools.send("HeapProfiler.collectGarbage")
        counts.append((await devtools.send("Memory.getDOMCounters"))["nodes"])
    assert counts[2] - counts[1] < 50, counts


async def test_a_field_that_keeps_its_text_was_not_cleared(browser: Browser):
    ref = await browser.show(
        "<input aria-label=Go value=old onbeforeinput='event.preventDefault()'>"
    )
    assert await browser.capture.type_by_ref(ref, "", clear_first=True) is False


async def test_typing_may_open_an_alert(browser: Browser):
    browser.page.on("dialog", lambda _dialog: None)
    ref = await browser.show("<input aria-label=Go oninput='alert(1)'>")
    assert await browser.capture.type_by_ref(ref, "x")


@pytest.mark.parametrize(
    "last, typed, values",
    [
        ("<input id=next aria-label=Last>", [True, True], ["1", "2", "34"]),
        ("<input id=next type=submit value=Send>", [False], ["1", "2", "Send"]),
        ("<input id=next type=checkbox value=on>", [False], ["1", "2", "on"]),
        ("<input id=next type=date>", [False], ["1", "2", ""]),
    ],
)
async def test_text_goes_on_in_the_field_that_got_the_focus(
    browser: Browser, last: str, typed: list[bool], values: list[str]
):
    ref = await browser.show(CODE + last)
    assert await browser.capture.type_by_ref(ref, "1")
    assert await browser.capture.insert_text("2")
    assert [await browser.capture.insert_text(c) for c in "34"[: len(typed)]] == typed
    assert await browser.values() == values


async def test_a_page_with_a_large_tree_is_read(browser: Browser):
    assert await browser.show(f"<p>{'x' * 5_000_000}</p><button>Go</button>")
