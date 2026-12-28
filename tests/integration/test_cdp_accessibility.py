"""The browser capture as its callers use it: connect, read the tree, look for elements.

What it clicks and types is tested in tests/hal/implementations/accessibility.
"""

import socket
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from playwright.async_api import async_playwright
from qontinui_schemas.accessibility import (
    AccessibilityBackend,
    AccessibilityCaptureOptions,
    AccessibilityConfig,
    AccessibilityNode,
    AccessibilityRole,
    AccessibilitySelector,
)

from qontinui.hal.implementations.accessibility.cdp_capture import CDPAccessibilityCapture

# One browser serves all tests, as starting and closing it is slow
pytestmark = pytest.mark.asyncio(loop_scope="module")

PAGE = """<title>Shop</title>
<h1>Cart</h1>
<button>Buy</button>
<button disabled>Sell</button>
<a href="#">Help</a>
<input aria-label="Email" value="a@b.c">"""


@pytest.fixture(scope="module")
def free_port() -> int:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return int(free.getsockname()[1])


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def browser(free_port: int) -> AsyncIterator[int]:
    """Show the page in a browser of our own, and get its port."""
    async with async_playwright() as playwright:
        chromium = await playwright.chromium.launch(args=[f"--remote-debugging-port={free_port}"])
        page = await chromium.new_page()
        await page.set_content(PAGE)
        yield free_port
        await chromium.close()


@pytest_asyncio.fixture(loop_scope="module")
async def capture(tmp_path: Path) -> AsyncIterator[CDPAccessibilityCapture]:
    capture = CDPAccessibilityCapture(AccessibilityConfig(backend=AccessibilityBackend.CDP))
    capture._persistence_dir = tmp_path
    yield capture
    await capture.disconnect()


@pytest_asyncio.fixture(loop_scope="module")
async def connected(capture: CDPAccessibilityCapture, browser: int) -> CDPAccessibilityCapture:
    assert await capture.connect(port=browser)
    return capture


def nodes_of(root: AccessibilityNode) -> list[AccessibilityNode]:
    nodes = [root]
    for node in nodes:
        nodes.extend(node.children)
    return nodes


# The connection


async def test_it_is_connected_until_it_disconnects(connected: CDPAccessibilityCapture):
    assert connected.is_connected() is True
    await connected.disconnect()
    assert connected.is_connected() is False
    await connected.disconnect()


async def test_a_port_that_nothing_listens_on_is_no_connection(
    capture: CDPAccessibilityCapture,
):
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
        assert await capture.connect(port=port, timeout=5.0) is False
    assert capture.is_connected() is False


async def test_there_is_no_tree_without_a_connection(capture: CDPAccessibilityCapture):
    with pytest.raises(RuntimeError, match="Not connected"):
        await capture.capture_tree()


async def test_the_backend_is_named(capture: CDPAccessibilityCapture):
    assert capture.get_backend_name() == "cdp"


# The tree


async def test_the_snapshot_describes_the_page(connected: CDPAccessibilityCapture):
    snapshot = await connected.capture_tree()
    assert snapshot.backend == AccessibilityBackend.CDP
    assert (snapshot.url, snapshot.title) == ("about:blank", "Shop")
    assert snapshot.root.role == AccessibilityRole.DOCUMENT
    assert snapshot.timestamp > 0
    assert snapshot.total_nodes == len(nodes_of(snapshot.root))
    assert 0 < snapshot.interactive_nodes <= snapshot.total_nodes


async def test_every_node_has_a_ref_of_its_own(connected: CDPAccessibilityCapture):
    nodes = nodes_of((await connected.capture_tree()).root)
    refs = {node.ref for node in nodes}
    assert len(refs) == len(nodes) > 5
    assert all(ref.startswith("@e") for ref in refs)


async def test_only_what_is_interactive_gets_a_ref_if_asked(connected: CDPAccessibilityCapture):
    config = AccessibilityConfig(interactive_only=True)
    options = AccessibilityCaptureOptions(config=config)
    nodes = nodes_of((await connected.capture_tree(options)).root)
    with_ref = {node.name for node in nodes if node.ref}
    assert {"Buy", "Help", "Email"} <= with_ref
    assert "Cart" not in with_ref


async def test_a_node_is_found_by_its_ref(connected: CDPAccessibilityCapture):
    root = (await connected.capture_tree()).root
    [buy] = [node for node in nodes_of(root) if node.name == "Buy" and node.is_interactive]
    found = await connected.get_node_by_ref(buy.ref)
    assert found is not None
    assert (found.role, found.name) == (AccessibilityRole.BUTTON, "Buy")
    assert await connected.get_node_by_ref("@e99999") is None


# Selectors


@pytest.mark.parametrize(
    "selector, names",
    [
        ({"role": AccessibilityRole.DOCUMENT}, ["Shop"]),
        ({"role": AccessibilityRole.LINK}, ["Help"]),
        (
            {"role": [AccessibilityRole.BUTTON, AccessibilityRole.LINK]},
            ["Buy", "Sell", "Help"],
        ),
        ({"role": AccessibilityRole.BUTTON, "name": "buy", "case_sensitive": False}, ["Buy"]),
        ({"name": "ThisNameDoesNotExistAnywhere"}, []),
    ],
)
async def test_nodes_are_found_by_a_selector(
    connected: CDPAccessibilityCapture, selector: dict[str, object], names: list[str]
):
    await connected.capture_tree()
    found = await connected.find_nodes(AccessibilitySelector.model_validate(selector))
    assert [node.name for node in found] == names


async def test_interactive_nodes_are_found(connected: CDPAccessibilityCapture):
    await connected.capture_tree()
    found = await connected.find_nodes(AccessibilitySelector(is_interactive=True))
    assert {"Buy", "Help", "Email"} <= {node.name for node in found}
    assert "Cart" not in {node.name for node in found}


# The text for an AI


async def test_the_text_for_an_ai_lists_the_elements(connected: CDPAccessibilityCapture):
    snapshot = await connected.capture_tree()
    lines = connected.to_ai_context(snapshot).splitlines()
    assert lines[:5] == [
        "## Accessibility Tree",
        "URL: about:blank",
        "Title: Shop",
        "",
        "### Interactive Elements",
    ]
    elements = [line.partition(": ")[2] for line in lines[5:]]
    assert 'button "Buy"' in elements
    assert 'link "Help"' in elements
    assert 'textbox "Email" = a@b.c' in elements
    # It is disabled
    assert not [element for element in elements if "Sell" in element]


async def test_the_text_for_an_ai_has_a_limit(connected: CDPAccessibilityCapture):
    snapshot = await connected.capture_tree()
    text = connected.to_ai_context(snapshot, max_elements=2)
    assert len([line for line in text.splitlines() if line.startswith("- @e")]) == 2
