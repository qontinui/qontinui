"""Chrome DevTools Protocol (CDP) accessibility capture implementation.

This module provides accessibility tree capture via CDP, supporting:
- Chrome/Chromium browsers
- Edge browser
- Electron applications
- Tauri applications (Windows only, via WebView2)

CDP provides access to the browser's accessibility tree, which is a semantic
representation of the DOM optimized for assistive technologies. This tree
is much smaller than the DOM and ideal for AI-driven automation.
"""

import asyncio
import logging
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

from qontinui_schemas.accessibility import (
    AccessibilityBackend,
    AccessibilityBounds,
    AccessibilityCaptureOptions,
    AccessibilityConfig,
    AccessibilityNode,
    AccessibilityRole,
    AccessibilitySelector,
    AccessibilitySnapshot,
    AccessibilityState,
)

from qontinui.hal.implementations.accessibility.cdp_connection import (
    CdpConnection,
    CdpSession,
)
from qontinui.hal.implementations.accessibility.cdp_frames import (
    Document,
    DomNode,
    FrameTree,
    PageFrames,
    Point,
)
from qontinui.hal.implementations.accessibility.cdp_pages import (
    UnclearTabError,
    choose_tab,
    shown,
)
from qontinui.hal.implementations.accessibility.ref_manager import RefManager
from qontinui.hal.interfaces.accessibility_capture import IAccessibilityCapture

logger = logging.getLogger(__name__)


# Chromium's names for roles that have another name here
_CDP_ROLES = {
    "StaticText": AccessibilityRole.STATIC_TEXT.value,
    "image": AccessibilityRole.IMG.value,
    "RootWebArea": AccessibilityRole.DOCUMENT.value,
}

# Chromium's roles for <iframe> elements
_FRAME_ROLES = {"Iframe", "IframePresentational"}

# Groups of handles of the page: those used with one snapshot, and those of the field
# that was typed into last
_OF_SNAPSHOT = "qontinui snapshot"
_OF_TYPING = "qontinui typing"


# Where a point of the viewport is inside a frame; null when a press misses the
# frame, or meets only its border or padding. A rotated, skewed or zoomed frame is not
# converted, so its elements count as covered.
_INTO_FRAME_JS = """function(x, y) {
  if (this.getRootNode().elementFromPoint(x, y) !== this) return null;
  const box = this.getBoundingClientRect(), style = getComputedStyle(this);
  x = (x - box.left) * (this.offsetWidth / box.width);
  y = (y - box.top) * (this.offsetHeight / box.height);
  const left = parseFloat(style.paddingLeft), top = parseFloat(style.paddingTop);
  x -= this.clientLeft + left;
  y -= this.clientTop + top;
  const width = this.clientWidth - left - parseFloat(style.paddingRight);
  const height = this.clientHeight - top - parseFloat(style.paddingBottom);
  return x >= 0 && y >= 0 && x < width && y < height ? [x, y] : null;
}"""

_HAS_ARRIVED_JS = "function(...at) { return this.hasArrived(...at); }"

# Whether a press at a point of its frame reaches the element, or the control it is
# a part of
_IS_HIT_JS = """function(x, y) {
  const element = this.nodeType === Node.ELEMENT_NODE ? this : this.parentElement;
  if (!element) return false;
  const root = element.getRootNode(), hit = root.elementFromPoint(x, y);
  if (!hit) return false;
  // As displayed: what a component is given to show is inside it
  const contains = (outer, inner) => {
    while (inner && inner !== outer) {
      inner = inner.assignedSlot || inner.parentNode || inner.host;
    }
    return !!inner;
  };
  if (contains(element, hit)) return true;
  // A press on bare text given to a component is reported for the component
  if (hit === root.host) {
    for (const slot of element.querySelectorAll("slot")) {
      for (const node of slot.assignedNodes({flatten: true})) {
        if (node.nodeType !== Node.TEXT_NODE) continue;
        const range = document.createRange();
        range.selectNode(node);
        for (const box of range.getClientRects()) {
          if (box.left <= x && x <= box.right && box.top <= y && y <= box.bottom) {
            return true;
          }
        }
      }
    }
  }
  const label = hit.closest("label");
  if (label && label.control === element) {
    // A link in the label gets the press itself
    const other = hit.closest(
      "a[href], audio, button, details, embed, iframe, input, object, select, textarea,"
      + "video, [contenteditable], [tabindex]"
    );
    return !other || other === label || !label.contains(other);
  }
  if (getComputedStyle(element).pointerEvents !== "none") return false;
  const control = element.closest(
    "a, button, input, label, select, summary, textarea, [role=button], [role=link],"
    + "[role=checkbox], [role=menuitem], [role=option], [role=radio], [role=switch],"
    + "[role=tab]"
  );
  return control ? contains(control, hit) : contains(hit, element);
}"""

# How long the mouse may take to arrive in the document of an element: in a process of
# its own, and in that of the page, which is pressed after that even without a sign of it
_MOUSE_ARRIVES_S = 5.0
_MOUSE_ARRIVES_IN_PAGE_S = 0.5
# As long at most with the time that the browser takes to accept the moves, which is not
# counted above: it can be seconds for each while nothing is displayed
_MOUSE_MOVES_S = 30.0
# When it took longer than this, the element may have become another one meanwhile
_MOUSE_IS_QUICK_S = 0.5
# How long to wait before it is moved there again
_MOVE_AGAIN_S = 0.02

# Notes the moves of the mouse that reach a document. Runs in a world of its own, so the
# page does not see it, but a page can keep all of these events from it. Ends by itself
# should no one be left to end it.
_WATCH_MOUSE_JS = """(() => {
  const names = ["pointerrawupdate", "pointermove", "mousemove"];
  let last = null;
  const note = event => {
    if (event.isTrusted) last = [event.clientX, event.clientY];
  };
  const stop = () => {
    for (const name of names) removeEventListener(name, note, true);
  };
  for (const name of names) {
    addEventListener(name, note, {capture: true, passive: true});
  }
  setTimeout(stop, 60000);
  return {
    stop,
    // At a point, or anywhere
    hasArrived: (x, y) => {
      const there = last && (x === undefined
        || Math.abs(last[0] - x) <= 2 && Math.abs(last[1] - y) <= 2);
      last = null;
      return !!there;
    },
  };
})()"""

# Ends when what the page looks like now was drawn: the first animation frame may have
# begun before. A page in the background draws none. Runs in a world of its own, as a
# page can replace both functions.
_DRAWN_JS = """new Promise(done => {
  setTimeout(done, 500);
  requestAnimationFrame(() => requestAnimationFrame(done));
}).then(() => true)"""

# The frame at a point of a document: that of an element, or that of a watch of the mouse
_FRAME_AT_JS = """function(x, y) {
  let root = this.getRootNode ? this.getRootNode() : document, hit = null;
  while (root) {
    const inner = root.elementFromPoint(x, y);
    if (!inner || inner === hit) break;
    hit = inner;
    root = hit.shadowRoot;
  }
  return hit && ["IFRAME", "FRAME", "OBJECT", "EMBED"].includes(hit.nodeName) ? hit : null;
}"""

# DOM.focus refuses a component that passes the focus on to a field inside it
_FOCUS_JS = """function() {
  this.focus();
  const focused = this.getRootNode().activeElement;
  return !!focused && this.contains(focused);
}"""

# Whether text that is inserted now goes into the element or, once the page may
# have moved the focus on, into any field of its document
_TAKES_TEXT_JS = """function(anywhere) {
  let focused = (anywhere ? this.ownerDocument : this.getRootNode()).activeElement;
  if (!focused || !(anywhere || this.contains(focused))) return false;
  while (focused.shadowRoot && focused.shadowRoot.activeElement) {
    focused = focused.shadowRoot.activeElement;
  }
  if (focused.isContentEditable) return true;
  const noText = [
    "button", "checkbox", "color", "date", "datetime-local", "file", "image", "month",
    "radio", "range", "reset", "submit", "time", "week"
  ];
  return ["INPUT", "TEXTAREA"].includes(focused.nodeName)
    && !noText.includes(focused.type) && !focused.disabled && !focused.readOnly;
}"""

# Selects all that the field with the focus holds, or puts the caret after it
_SELECT_JS = """function(all) {
  let field = this.getRootNode().activeElement;
  while (field.shadowRoot && field.shadowRoot.activeElement) {
    field = field.shadowRoot.activeElement;
  }
  const selection = this.ownerDocument.getSelection();
  if (field.isContentEditable) selection.selectAllChildren(field);
  else field.select();
  // Number fields refuse setSelectionRange
  if (!all) selection.modify("move", "forward", "documentboundary");
}"""

# Notes whether the document of a node takes all of the text that is sent next. An
# input event tells which part was inserted, a line break as null.
_WATCH_INPUT_JS = r"""function() {
  const view = this.ownerDocument.defaultView, asked = [];
  let taken = 0, field = this.ownerDocument.activeElement;
  while (field && field.shadowRoot && field.shadowRoot.activeElement) {
    field = field.shadowRoot.activeElement;
  }
  const before = field && field.value;
  const ask = event => { asked.push(event); };
  const count = event => {
    if (event.isTrusted) taken += event.data === null ? 1 : event.data.length;
  };
  view.addEventListener("beforeinput", ask, true);
  view.addEventListener("input", count, true);
  return {took: text => {
    view.removeEventListener("beforeinput", ask, true);
    view.removeEventListener("input", count, true);
    // An editor puts the text in by itself; an input field that stays as it was
    // refused it
    if (asked.some(event => event.defaultPrevented)) {
      return before === undefined || field.value !== before || field.value === text;
    }
    // One line takes no line break at its end
    if (field instanceof view.HTMLInputElement) text = text.replace(/[\r\n]+$/, "");
    text = text.replace(/\r\n/g, "\n");
    if (taken >= text.length) return true;
    // The page may have kept its input events from us: look for the text itself
    const times = value => value.split(text).length;
    return typeof before === "string" && times(field.value) > times(before);
  }};
}"""

_TOOK_JS = "function(text) { return this.took(text); }"

# The label of a control that is often hidden and operated through its label. A label
# for screen readers only is as small as 1 pixel.
_LABEL_JS = """function() {
  if (!["checkbox", "file", "radio"].includes(this.type)) return null;
  return [...this.labels || []].find(label => {
    const box = label.getBoundingClientRect();
    return box.width > 1 && box.height > 1;
  }) || null;
}"""

_CENTER_JS = """function() {
  const element = this.nodeType === Node.ELEMENT_NODE ? this : this.parentElement;
  element?.scrollIntoView({behavior: "instant", block: "center", inline: "center"});
}"""

# Where to press a label, which can have a link in its middle
_ALONG_LABEL = (0.5, 0.1, 0.9, 0.25, 0.75)


class _Handle(NamedTuple):
    """A page's handle of one of its objects, known only in the session that made it."""

    id: str
    session: CdpSession


class CDPAccessibilityCapture(IAccessibilityCapture):
    """CDP-based accessibility capture implementation.

    Uses Chrome DevTools Protocol to capture accessibility trees from
    web browsers and Chromium-based applications.

    Example:
        >>> capture = CDPAccessibilityCapture()
        >>> await capture.connect(port=9222)
        >>> snapshot = await capture.capture_tree()
        >>> print(capture.to_ai_context(snapshot))
        >>> await capture.click_by_ref("@e3")
        >>> await capture.disconnect()
    """

    def __init__(
        self, config: AccessibilityConfig | None = None, *, page_url: str | None = None
    ) -> None:
        """Initialize CDP capture.

        Args:
            config: Accessibility configuration. If None, uses defaults.
            page_url: The tab to use when connect() names none, by its address or a text
                in the address of only that tab
        """
        self._config = config or AccessibilityConfig()
        self._page_url = page_url
        # What the last connection was asked for, or None for a tab_id that was set, and
        # the id of its tab
        self._last_tab: tuple[tuple[str | int | None, str, int] | None, str] | None = None
        # Whether connect() may choose again when that tab was closed
        self.may_replace_tab = False
        # How the last tree was read, the names of the DOM nodes in it, and the elements
        # whose frames are in it
        self._read_with = self._config
        self._dom_names: set[str] = set()
        self._frames_read: set[DomNode] = set()
        self._session: Any = None  # aiohttp ClientSession
        self._ws_url: str | None = None
        self._connection: CdpConnection | None = None
        self._frames: PageFrames | None = None
        # Processes that hold handles for a group
        self._holding: dict[str, set[CdpSession]] = {}
        # The page's handle of the element typed into last; it outlives the element
        self._typed_into: _Handle | None = None
        self._ref_manager = RefManager()
        self._current_snapshot: AccessibilitySnapshot | None = None
        # Map ref -> DOM node for bounds retrieval and interaction
        self._ref_to_backend_node_id: dict[str, DomNode] = {}
        self._persistence_dir = Path.home() / ".qontinui" / "cdp_refs"

    @property
    def tab_id(self) -> str | None:
        """The browser's id of the tab that was connected to last.

        Set before connect(), as to the id that another capture chose, it makes connect()
        go to that tab as if this capture had used it before. It then overrules an
        address, whatever that tab shows, but an index overrules it. Until connect() has
        succeeded, this is an id that was only set. disconnect() forgets it.
        """
        return self._last_tab[1] if self._last_tab else None

    @tab_id.setter
    def tab_id(self, tab_id: str | None) -> None:
        self._last_tab = None if tab_id is None else (None, tab_id)

    async def connect(
        self,
        target: str | int | None = None,
        *,
        host: str = "localhost",
        port: int = 9222,
        timeout: float = 30.0,
    ) -> bool:
        """Connect to a tab of a browser via CDP.

        The same call after a lost connection comes back to the same tab, also when that
        shows another page by now. When it was closed, may_replace_tab decides.

        Args:
            target: The address of the tab, or a text in the address of only that tab;
                its index; or None for the page_url of this capture, and without one for
                the only open tab
            host: CDP host
            port: CDP port
            timeout: Connection timeout

        Returns:
            True if connected successfully

        Raises:
            UnclearTabError: If the open tabs do not tell which one is meant
            ClosedTabError: If the tab of the last connection was closed
        """
        import aiohttp

        async def list_targets() -> list[dict[str, Any]]:
            async with asyncio.timeout(timeout):
                async with self._session.get(f"http://{host}:{port}/json") as resp:
                    if resp.status != 200:
                        raise ConnectionError(f"/json answered {resp.status}")
                    targets: list[dict[str, Any]] = await resp.json()
                    return targets

        def choose(targets: list[dict[str, Any]]) -> dict[str, Any]:
            tab = choose_tab(targets, target, known_id, may_replace=self.may_replace_tab)
            if tab is None:
                raise ConnectionError("No browser tab is open")
            return tab

        # Also releases what is left of a connection that was lost
        await self._close()
        if target is None:
            target = self._page_url
        asked = (target, host, port)
        known_id = None
        if self._last_tab and self._last_tab[0] in (None, asked):
            known_id = self._last_tab[1]

        try:
            self._session = aiohttp.ClientSession()

            tab = choose(await list_targets())
            try:
                await self._attach(tab, timeout)
            except TimeoutError:
                raise
            except Exception:
                # The tab may have closed just now
                targets = await list_targets()
                if tab["id"] in [listed["id"] for listed in targets]:
                    raise
                tab = choose(targets)
                await self._attach(tab, timeout)

            if known_id not in (None, tab["id"]) and not isinstance(target, int):
                logger.warning(
                    "The browser tab that was used is closed; going on in "
                    f"{shown(tab.get('url', 'unknown'))}"
                )
            self._last_tab = (asked, tab["id"])
            logger.info(f"Connected to CDP: {shown(tab.get('url', 'unknown'))}")
            return True

        except UnclearTabError:
            await self._close()
            raise
        except TimeoutError:
            logger.error(f"Connection timeout after {timeout}s")
            await self._close()
            return False
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            await self._close()
            return False

    async def _attach(self, tab: dict[str, Any], timeout: float) -> None:
        """Connect to one tab, in place of one where that failed."""
        if self._connection:
            await self._connection.close()
        self._ws_url = tab.get("webSocketDebuggerUrl")
        if not self._ws_url:
            raise ConnectionError("No WebSocket URL for target")
        async with asyncio.timeout(timeout):
            # The tree of a large page is larger than the default limit
            socket = await self._session.ws_connect(self._ws_url, max_msg_size=0)
        self._connection = CdpConnection(socket)
        self._frames = PageFrames(self._connection)
        await self._connection.start()

    async def disconnect(self) -> None:
        """Disconnect from CDP.

        Saves ref fingerprints to disk before clearing state so they can
        be re-resolved on the next connect. The next connect chooses its tab anew.
        """
        self._last_tab = None
        await self._close()

    async def _close(self) -> None:
        # Persist refs before clearing
        if self._ref_manager.count > 0:
            path = self._ref_persistence_path()
            if path is not None:
                try:
                    self._ref_manager.save(path)
                except Exception as e:
                    logger.debug("Failed to persist CDP refs: %s", e)

        try:
            if self._connection:
                await self._connection.close()
        finally:
            self._connection = None
            self._frames = None
            self._holding.clear()
            self._typed_into = None
            self._ws_url = None
            self._ref_to_backend_node_id.clear()
            if self._session:
                await self._session.close()
                self._session = None

    def is_connected(self) -> bool:
        """Check if connected to CDP.

        Returns:
            True if connected
        """
        return self._connection is not None and self._connection.is_open

    def _ref_persistence_path(self) -> Path | None:
        """Get the persistence file path for the current target's refs."""
        if not self.saves_refs or self._ws_url is None:
            return None
        # Sanitise URL into a safe filename
        safe = "".join(
            c if c.isalnum() or c in " -_" else "_" for c in self._ws_url
        ).strip()[:80]
        return self._persistence_dir / f"{safe}.json"

    @property
    def _cdp(self) -> CdpConnection:
        if self._connection is None:
            raise RuntimeError("Not connected to CDP")
        return self._connection

    @property
    def _page_frames(self) -> PageFrames:
        if self._frames is None:
            raise RuntimeError("Not connected to CDP")
        return self._frames

    async def capture_tree(
        self,
        options: AccessibilityCaptureOptions | None = None,
    ) -> AccessibilitySnapshot:
        """Capture the accessibility tree via CDP.

        Args:
            options: Capture options

        Returns:
            AccessibilitySnapshot with the captured tree
        """
        if not self.is_connected():
            raise RuntimeError("Not connected to CDP")

        opts = options or AccessibilityCaptureOptions()
        config = opts.config

        # Clear ref to backend node ID mapping for new capture
        self._ref_to_backend_node_id.clear()
        self.is_partial = False
        await self._release(_OF_SNAPSHOT)

        root_node = await self._capture_frames(config)

        # Assign refs
        total_refs = self._ref_manager.assign_refs(
            root_node,
            interactive_only=config.interactive_only,
        )

        # Get page info
        page_info = await self._cdp.send("Page.getNavigationHistory")
        current_entry = None
        entries = page_info.get("entries", [])
        current_index = page_info.get("currentIndex", 0)
        if 0 <= current_index < len(entries):
            current_entry = entries[current_index]

        # Count interactive nodes
        interactive_count = len(self._ref_manager.get_interactive_nodes())

        # Create snapshot
        snapshot = AccessibilitySnapshot(
            root=root_node,
            timestamp=time.time(),
            backend=AccessibilityBackend.CDP,
            url=current_entry.get("url") if current_entry else None,
            title=current_entry.get("title") if current_entry else None,
            total_nodes=total_refs,
            interactive_nodes=interactive_count,
        )

        self._current_snapshot = snapshot

        # Attempt to re-resolve persisted ref fingerprints against the
        # new tree so that refs from previous sessions stay valid.
        self._try_restore_persisted_refs(snapshot)

        # After the refs are final
        self._build_ref_to_backend_node_mapping(root_node)

        return snapshot

    async def _capture_frames(self, config: AccessibilityConfig) -> AccessibilityNode:
        """Read the tree of the page, with those of its frames inside it."""
        self._read_with = config
        page, *frames = await self._page_frames.read(config.max_depth)
        root, frame_elements = self._convert_frame(page, config)
        by_name = {n.automation_id: n for n in _walk(root) if n.automation_id}
        read: set[DomNode] = set()
        for tree in frames:
            owner = tree.frame.owner
            assert owner is not None
            parent = by_name.get(str(owner))
            if parent is None:
                continue  # the page keeps the frame from its accessibility tree
            frame_root, inside = self._convert_frame(tree, config)
            parent.children.append(frame_root)
            by_name.update(
                {n.automation_id: n for n in _walk(frame_root) if n.automation_id}
            )
            read.add(owner)
            frame_elements |= inside
        self._dom_names, self._frames_read = set(by_name), read
        # An element that is not in the tree was added later, or is kept from it
        missing = (frame_elements - read) | self._page_frames.unread
        missing = {element for element in missing if str(element) in by_name}
        if self._page_frames.is_incomplete or (
            missing and await self._page_frames.are_shown(missing)
        ):
            logger.debug("A frame of the page could not be read")
            self.is_partial = True
        return root

    async def read_again(self) -> list[AccessibilityNode]:
        """Read the page and the quick frames again that became old meanwhile."""
        frames = self._page_frames
        known = frames.document_of.copy()
        try:
            trees = await frames.read_again(self._read_with.max_depth)
            read = {tree.frame.root for tree in trees}
            names = {n for n in self._dom_names if DomNode.parse(n).root not in read}
            frame_elements: set[DomNode] = set()
            roots = []
            for tree in trees:
                owner = tree.frame.owner
                if owner is None or str(owner) in names:
                    root, inside = self._convert_frame(tree, self._read_with)
                    frame_elements |= inside
                    names |= {n.automation_id for n in _walk(root) if n.automation_id}
                    roots.append(root)
            has_tree = self._frames_read | {tree.frame.owner for tree in trees}
            missing = (frame_elements - has_tree) | frames.unread
            missing = {element for element in missing if str(element) in names}
            if missing and await frames.are_shown(missing):
                raise RuntimeError("A frame inside them was added or could not be read")
            return roots
        finally:
            frames.document_of = known  # refs are those of the last tree

    def _convert_frame(
        self, tree: FrameTree, config: AccessibilityConfig
    ) -> tuple[AccessibilityNode, set[DomNode]]:
        """Convert one frame's tree; also returns the elements in it that show frames."""
        frame, ax_nodes = tree.frame, tree.ax_nodes
        node_index = {n["nodeId"]: n for n in ax_nodes if n.get("nodeId")}
        frame_elements = set()
        for ax_node in ax_nodes:
            if number := ax_node.get("backendDOMNodeId"):
                node = DomNode(number, frame.root)
                self._page_frames.document_of[node] = frame.document
                if ax_node.get("role", {}).get("value") in _FRAME_ROLES:
                    frame_elements.add(node)
        root = self._convert_ax_node(ax_nodes[0], node_index, config, frame.root)
        return root, frame_elements

    def _try_restore_persisted_refs(self, snapshot: AccessibilitySnapshot) -> None:
        """Try to re-resolve persisted ref fingerprints against a new tree.

        Loads fingerprints saved during a prior ``disconnect()`` and matches
        them against the current tree by automation_id, then role+name.
        Successfully re-resolved refs are registered in the ref manager so
        callers can continue using the same ref IDs across sessions.
        """
        path = self._ref_persistence_path()
        if path is None:
            return

        fingerprints = self._ref_manager.load(path)
        if not fingerprints:
            return

        restored = self._ref_manager.match_saved(fingerprints, snapshot.root)
        for ref, node in restored:
            self._ref_manager.restore_ref(ref, node)
        if restored:
            logger.info(
                "Restored %d/%d persisted refs", len(restored), len(fingerprints)
            )

    def _convert_ax_node(
        self,
        ax_node: dict[str, Any],
        node_index: dict[str, dict[str, Any]],
        config: AccessibilityConfig,
        root: str | None,
    ) -> AccessibilityNode:
        """Convert CDP AX node to our model.

        Args:
            ax_node: CDP accessibility node
            node_index: Index of all nodes by ID
            config: Capture configuration
            root: Frame at the top of the node's process, as in DomNode

        Returns:
            AccessibilityNode
        """
        # Extract role
        role_info = ax_node.get("role", {})
        role_value = role_info.get("value", "generic")
        try:
            role = AccessibilityRole(_CDP_ROLES.get(role_value, role_value))
        except ValueError:
            role = AccessibilityRole.GENERIC

        # Extract name
        name_info = ax_node.get("name", {})
        name = name_info.get("value") if name_info.get("value") else None

        # Extract value
        value_info = ax_node.get("value", {})
        value = value_info.get("value")
        if value is not None:
            value = str(value) or None  # a number for a slider or number field

        # Extract description
        desc_info = ax_node.get("description", {})
        description = desc_info.get("value") if desc_info.get("value") else None

        # Extract state properties
        properties = ax_node.get("properties", [])
        state = self._extract_state(properties)

        # Determine if interactive
        is_interactive = self._is_interactive(role, state, properties)

        # Names the DOM node, for bounds and interaction
        number = ax_node.get("backendDOMNodeId")
        automation_id = str(DomNode(number, root)) if number else None

        # Process children
        children: list[AccessibilityNode] = []
        child_ids = ax_node.get("childIds", [])
        for child_id in child_ids:
            child_ax = node_index.get(child_id)
            if child_ax:
                # Lines of a text node: its name again, and no DOM node of their own
                if child_ax.get("role", {}).get("value") == "InlineTextBox":
                    continue
                # Skip hidden nodes if not configured to include them
                if not config.include_hidden:
                    child_props = child_ax.get("properties", [])
                    if self._is_hidden(child_props):
                        continue
                children.append(
                    self._convert_ax_node(child_ax, node_index, config, root)
                )

        return AccessibilityNode(
            ref="",  # Will be assigned by RefManager
            role=role,
            name=name,
            value=value if config.include_value else None,
            description=description,
            bounds=None,  # Bounds will be fetched on-demand via _get_bounds_for_node
            state=state,
            is_interactive=is_interactive,
            automation_id=automation_id,
            children=children,
        )

    def _extract_state(self, properties: list[dict[str, Any]]) -> AccessibilityState:
        """Extract state flags from CDP properties.

        Args:
            properties: CDP property list

        Returns:
            AccessibilityState
        """
        state = AccessibilityState()

        for prop in properties:
            name = prop.get("name")
            value = prop.get("value", {}).get("value")

            if name == "focused":
                state.is_focused = bool(value)
            elif name == "disabled":
                state.is_disabled = bool(value)
            elif name == "hidden":
                state.is_hidden = bool(value)
            elif name == "expanded":
                state.is_expanded = bool(value)
            elif name == "selected":
                state.is_selected = bool(value)
            elif name == "checked":
                if value == "true":
                    state.is_checked = True
                elif value == "false":
                    state.is_checked = False
                elif value == "mixed":
                    state.is_checked = None  # Indeterminate
            elif name == "pressed":
                state.is_pressed = bool(value)
            elif name == "readonly":
                state.is_readonly = bool(value)
            elif name == "required":
                state.is_required = bool(value)
            elif name == "multiselectable":
                state.is_multiselectable = bool(value)
            elif name == "editable":
                state.is_editable = bool(value)
            elif name == "focusable":
                state.is_focusable = bool(value)
            elif name == "modal":
                state.is_modal = bool(value)

        return state

    def _is_interactive(
        self,
        role: AccessibilityRole,
        state: AccessibilityState,
        properties: list[dict[str, Any]],
    ) -> bool:
        """Determine if a node is interactive.

        Args:
            role: Node role
            state: Node state
            properties: CDP properties

        Returns:
            True if interactive
        """
        # Disabled elements are not interactive
        if state.is_disabled:
            return False

        # Interactive roles
        interactive_roles = {
            AccessibilityRole.BUTTON,
            AccessibilityRole.CHECKBOX,
            AccessibilityRole.COMBOBOX,
            AccessibilityRole.LINK,
            AccessibilityRole.LISTBOX,
            AccessibilityRole.MENU,
            AccessibilityRole.MENUITEM,
            AccessibilityRole.MENUITEMCHECKBOX,
            AccessibilityRole.MENUITEMRADIO,
            AccessibilityRole.OPTION,
            AccessibilityRole.RADIO,
            AccessibilityRole.SEARCHBOX,
            AccessibilityRole.SLIDER,
            AccessibilityRole.SPINBUTTON,
            AccessibilityRole.SWITCH,
            AccessibilityRole.TAB,
            AccessibilityRole.TEXTBOX,
            AccessibilityRole.TREEITEM,
        }

        if role in interactive_roles:
            return True

        # Check for focusable property
        if state.is_focusable:
            return True

        return False

    def _is_hidden(self, properties: list[dict[str, Any]]) -> bool:
        """Check if node is hidden.

        Args:
            properties: CDP properties

        Returns:
            True if hidden
        """
        for prop in properties:
            if prop.get("name") == "hidden":
                return bool(prop.get("value", {}).get("value"))
        return False

    def _build_ref_to_backend_node_mapping(self, node: AccessibilityNode) -> None:
        """Build mapping from ref to DOM node by walking the tree.

        Args:
            node: Current node to process

        Raises:
            ValueError: If a node has a name that this capture did not give it
        """
        if node.ref and node.automation_id:
            self._ref_to_backend_node_id[node.ref] = DomNode.parse(node.automation_id)

        # Process children
        for child in node.children:
            self._build_ref_to_backend_node_mapping(child)

    async def _get_bounds_of(
        self, node: dict[str, Any], root: str | None
    ) -> AccessibilityBounds | None:
        """Get the bounds of a node in the page using CDP DOM.getBoxModel.

        Args:
            node: What names the DOM node in a CDP command
            root: Frame at the top of the node's process, as in DomNode

        Returns:
            AccessibilityBounds if available, None otherwise
        """
        if not self.is_connected():
            return None

        try:
            # Use DOM.getBoxModel to get the element's bounding box
            result = await self._cdp.send(
                "DOM.getBoxModel", node, session=self._cdp.session_of(root)
            )

            model = result.get("model")
            if not model:
                return None

            # A button made of padding has no content
            for quad in (model.get("content"), model.get("border")):
                if not quad or len(quad) < 8:
                    continue
                # The 4 corners: [x1, y1, x2, y2, x3, y3, x4, y4]
                corners = await self._page_frames.to_page(
                    list(zip(quad[0::2], quad[1::2], strict=True)), root
                )
                xs, ys = zip(*corners, strict=True)
                x = int(min(xs))
                y = int(min(ys))
                width = int(max(xs) - x)
                height = int(max(ys) - y)
                if width > 0 and height > 0:
                    return AccessibilityBounds(x=x, y=y, width=width, height=height)

            return None

        except Exception as e:
            logger.debug(f"Failed to get bounds for {node}: {e}")
            return None

    async def get_bounds_by_ref(self, ref: str) -> AccessibilityBounds | None:
        """Get bounds for a node by its ref.

        Args:
            ref: Reference ID

        Returns:
            AccessibilityBounds in the page if available, None otherwise
        """
        node = self._ref_to_backend_node_id.get(ref)
        if node is None:
            return None

        bounds = await self._get_bounds_of({"backendNodeId": node.number}, node.root)
        if bounds is not None:
            return bounds
        try:
            label = await self._label_of(await self._handle_of(node))
        except RuntimeError as e:
            logger.debug(f"{node} is gone: {e}")
            return None
        if label is None:
            return None
        return await self._get_bounds_of({"objectId": label.id}, node.root)

    async def get_identity_by_ref(self, ref: str) -> str | None:
        """Name an element by its DOM node, which outlives a snapshot."""
        dom_node = self._ref_to_backend_node_id.get(ref)
        node = await self.get_node_by_ref(ref)
        if dom_node is None or node is None:
            return None
        document = tuple(self._page_frames.document_of[dom_node])
        return f"{dom_node} {node.role.value} {node.name} {document}"

    async def _hold(
        self, dom_node: DomNode, group: str = _OF_SNAPSHOT
    ) -> tuple[_Handle, list[DomNode]]:
        """Get a handle of the element that was captured as a DOM node.

        Returns:
            The handle, and the elements that show the frames from the page down to it

        Raises:
            RuntimeError: If the element is gone
        """
        # In this order: when its document is still shown after the handle was made, the
        # handle is not of a later document that uses the same number
        handle = await self._handle_of(dom_node, group)
        owners = await self._page_frames.owners_to(dom_node)
        if owners is None:
            raise RuntimeError("The page has left the document of the element")
        return handle, owners

    async def get_node_by_ref(self, ref: str) -> AccessibilityNode | None:
        """Get a node by its ref ID.

        Args:
            ref: Reference ID

        Returns:
            Node if found
        """
        return self._ref_manager.get_node_by_ref(ref)

    async def find_nodes(
        self,
        selector: AccessibilitySelector,
    ) -> list[AccessibilityNode]:
        """Find nodes matching a selector.

        Args:
            selector: Selection criteria

        Returns:
            List of matching nodes
        """
        if not self._current_snapshot:
            return []

        matches: list[AccessibilityNode] = []
        self._find_nodes_recursive(self._current_snapshot.root, selector, matches)
        return matches

    def _find_nodes_recursive(
        self,
        node: AccessibilityNode,
        selector: AccessibilitySelector,
        matches: list[AccessibilityNode],
    ) -> None:
        """Recursively find matching nodes.

        Args:
            node: Current node
            selector: Selection criteria
            matches: List to append matches to
        """
        if self._matches_selector(node, selector):
            matches.append(node)

        for child in node.children:
            self._find_nodes_recursive(child, selector, matches)

    def _matches_selector(
        self,
        node: AccessibilityNode,
        selector: AccessibilitySelector,
    ) -> bool:
        """Check if node matches selector.

        Args:
            node: Node to check
            selector: Selection criteria

        Returns:
            True if matches
        """
        # Role match
        if selector.role is not None:
            if isinstance(selector.role, list):
                if node.role not in selector.role:
                    return False
            elif node.role != selector.role:
                return False

        # Name matches
        if selector.name is not None:
            if node.name is None:
                return False
            if selector.case_sensitive:
                if node.name != selector.name:
                    return False
            else:
                if node.name.lower() != selector.name.lower():
                    return False

        if selector.name_contains is not None:
            if node.name is None:
                return False
            name = node.name if selector.case_sensitive else node.name.lower()
            contains = (
                selector.name_contains
                if selector.case_sensitive
                else selector.name_contains.lower()
            )
            if contains not in name:
                return False

        if selector.name_pattern is not None:
            if node.name is None:
                return False
            flags = 0 if selector.case_sensitive else re.IGNORECASE
            if not re.search(selector.name_pattern, node.name, flags):
                return False

        # Value matches
        if selector.value is not None:
            if node.value != selector.value:
                return False

        if selector.value_contains is not None:
            if node.value is None:
                return False
            if selector.value_contains not in node.value:
                return False

        # ID matches
        if selector.automation_id is not None:
            if node.automation_id != selector.automation_id:
                return False

        if selector.class_name is not None:
            if node.class_name != selector.class_name:
                return False

        if selector.html_tag is not None:
            if node.html_tag != selector.html_tag:
                return False

        # Interactive filter
        if selector.is_interactive is not None:
            if node.is_interactive != selector.is_interactive:
                return False

        return True

    async def click_by_ref(self, ref: str) -> bool:
        """Click the middle of an element with the page's mouse.

        Nothing is clicked when something else covers it there, or when it is no longer
        what is_meant asks for. Without is_meant it must have the role and the name it
        was captured with: a ref alone does not say which of them matters.

        Args:
            ref: Reference ID

        Returns:
            True if clicked successfully
        """
        node = await self.get_node_by_ref(ref)
        if not node:
            logger.warning(f"Node not found for ref: {ref}")
            return False

        # A press outside the viewport reaches nothing
        dom_node = self._ref_to_backend_node_id.get(ref)
        if dom_node is None:
            logger.warning(f"No backend node ID for ref: {ref}")
            return False
        has_other_processes = bool(self._cdp.frame_sessions)
        try:
            before = await self.get_bounds_by_ref(ref) if has_other_processes else None
            element, owners = await self._hold(dom_node)
            point = await self._point_on(element, dom_node.root, owners)
        except RuntimeError as e:
            logger.error(f"Could not get the position of {ref}: {e}")
            return False
        if point is None:
            logger.error(f"{ref} is not shown, or another element of the page covers it")
            return False
        center_x, center_y = point

        try:
            # Just after a frame was first displayed, a press can go to what is around it
            if has_other_processes and (
                owners or before is None or before != await self.get_bounds_by_ref(ref)
            ):
                await self._wait_until_drawn([*owners, dom_node])

            # Before the mouse is there, as the page may answer that with another name
            looked = time.monotonic()
            if not await self._is_still_meant(node, dom_node, element):
                return False
            if not await self._move_onto(element, dom_node, owners, center_x, center_y):
                logger.error(f"The mouse did not reach {ref}")
                return False

            # The page may have shown something for the mouse
            if not await self._is_hit(element, owners, center_x, center_y):
                logger.error(f"{ref} was covered when the mouse came to it")
                return False
            if (
                time.monotonic() - looked > _MOUSE_IS_QUICK_S
                and not await self._is_still_meant(node, dom_node, element)
            ):
                return False

            await self._press(center_x, center_y)
            logger.info(f"Clicked {ref} at ({center_x}, {center_y})")
            return True

        except Exception as e:
            logger.error(f"Click failed for {ref}: {e}")
            return False

    async def _press(self, x: int, y: int) -> None:
        """Press the mouse at a point of the page and release it, also when cancelled.

        The press counts when the connection ends after it was sent: a tab can close
        itself on a click.
        """
        event = {"x": x, "y": y, "button": "left", "clickCount": 1}
        release = {"type": "mouseReleased", **event}
        try:
            await self._cdp.send("Input.dispatchMouseEvent", {"type": "mousePressed", **event})
        except BaseException:
            self._cdp.tell("Input.dispatchMouseEvent", release, self._cdp.page)
            raise
        try:
            await self._cdp.send("Input.dispatchMouseEvent", release)
        except RuntimeError:
            if self._cdp.is_open:
                raise

    async def _wait_until_drawn(
        self, nodes: list[DomNode], frames_at: dict[str, _Handle] | None = None
    ) -> None:
        """Wait until the browser shows an element where it was scrolled to.

        Until then it can send the mouse to the process that was there before, even
        after a move has reached the right one.

        Args:
            nodes: The elements that show the frames down to it, and itself
            frames_at: Watches of the frames that it shows, by the frame
        """
        frames = self._page_frames
        by_process = {
            self._cdp.session_of(node.root): document
            for node in nodes
            if (document := frames.document_of.get(node))
        }
        for frame_id, watch in (frames_at or {}).items():
            by_process.setdefault(watch.session, Document(frame_id, ""))

        async def wait(session: CdpSession, document: Document) -> None:
            world = await frames.world_of(document, session)
            await self._cdp.send(
                "Runtime.evaluate",
                {"expression": _DRAWN_JS, "contextId": world, "awaitPromise": True},
                session=session,
            )

        await asyncio.gather(*(wait(*process) for process in by_process.items()))

    async def _is_still_meant(
        self, node: AccessibilityNode, dom_node: DomNode, element: _Handle
    ) -> bool:
        """Check that a page did not use an element again for something else.

        It is asked of the browser and converted as for the tree, so its role and name
        are equal unless the page changed them.
        """
        answer = await self._cdp.send(
            "Accessibility.getPartialAXTree",
            {"objectId": element.id, "fetchRelatives": False},
            session=element.session,
        )
        for ax_node in answer["nodes"]:
            if ax_node.get("backendDOMNodeId") == dom_node.number:
                now = self._convert_ax_node(ax_node, {}, AccessibilityConfig(), None)
                if self.is_meant:
                    if self.is_meant(now):
                        return True
                elif (now.role, now.name) == (node.role, node.name):
                    return True
                logger.error(
                    f"The {node.role.value} '{node.name or ''}' has become the "
                    f"{now.role.value} '{now.name or ''}'"
                )
                return False
        logger.error(f"The {node.role.value} '{node.name or ''}' is gone")
        return False

    async def _move_onto(
        self, element: _Handle, dom_node: DomNode, owners: list[DomNode], x: int, y: int
    ) -> bool:
        """Move the mouse to a point of an element, and see that it arrives there.

        For a moment after something scrolled, the browser sends the mouse to the process
        that was at the point before. A press would then reach that one. A frame that it
        has not displayed yet gets nothing: what is around the frame gets it instead. So
        when a frame is at the point, the mouse has to arrive inside that frame.

        A frame can hide the mouse, or go away when it comes. So waiting for one only
        delays the press and never forbids it. A press that goes elsewhere although the
        mouse had arrived is not noticed.

        Returns:
            False if the element must not be pressed
        """
        move = {"type": "mouseMoved", "x": x, "y": y}
        session = element.session
        if not self._cdp.frame_sessions:
            await self._cdp.send("Input.dispatchMouseEvent", move)
            return True
        document = self._page_frames.document_of[dom_node]
        watch = await self._watch_mouse(document, session)
        inner: dict[str, _Handle] = {}
        shown: _Handle | None = None
        was_on_frame = False
        is_direct = True  # the first move came to the element, with no frame there
        spent, began = 0.0, time.monotonic()
        try:
            while time.monotonic() - began < _MOUSE_MOVES_S:
                is_in_page = all(w.session is self._cdp.page for w in (watch, *inner.values()))
                if spent >= (_MOUSE_ARRIVES_IN_PAGE_S if is_in_page else _MOUSE_ARRIVES_S):
                    break
                # A busy page answers late, which says nothing about where the mouse is
                await self._cdp.send("Input.dispatchMouseEvent", move)
                start = time.monotonic()
                inside = await self._inside_frame(owners, x, y)
                if inside is None:
                    return False
                frame = await self._call_for_handle(element, _FRAME_AT_JS, *inside)
                goal = watch
                at: tuple[float, ...] = inside
                try:
                    if frame is None:
                        self._stop_watching(*inner.values())
                        inner.clear()
                    else:
                        was_on_frame, is_direct = True, False
                        goal = await self._watch_inside(frame, inside, watch, inner)
                        at = inside if goal is watch else ()
                    if await self._call(goal, _HAS_ARRIVED_JS, *at):
                        if is_direct or goal is shown:
                            return True
                        # A frame may have just been displayed, or be going away now that
                        # the mouse is there. So it has to arrive once more after that.
                        shown = goal
                        await self._wait_until_drawn([*owners, dom_node], inner)
                except RuntimeError as e:
                    if frame is None:
                        raise
                    logger.debug(f"A frame at the point is gone or silent: {e}")
                    self._stop_watching(*inner.values())
                    inner.clear()
                is_direct = False
                await asyncio.sleep(_MOVE_AGAIN_S)
                spent += time.monotonic() - start
            if shown is None and not was_on_frame and session is not self._cdp.page:
                return False
            logger.warning("Nothing shows where the mouse is, so it is pressed regardless")
            return True
        finally:
            self._stop_watching(watch, *inner.values())

    def _stop_watching(self, *watches: _Handle) -> None:
        """Remove the listeners of watches; one of a frame that is gone needs nothing."""
        for watch in watches:
            stop = {"objectId": watch.id, "functionDeclaration": "function() { this.stop(); }"}
            self._cdp.tell("Runtime.callFunctionOn", stop, watch.session)

    async def _watch_mouse(self, document: Document, session: CdpSession) -> _Handle:
        """Begin to note the moves of the mouse that reach a document."""
        self._holding.setdefault(_OF_SNAPSHOT, set()).add(session)
        answer = await self._cdp.send(
            "Runtime.evaluate",
            {
                "expression": _WATCH_MOUSE_JS,
                "contextId": await self._page_frames.world_of(document, session),
                "objectGroup": _OF_SNAPSHOT,
            },
            session=session,
        )
        return _Handle(str(answer["result"]["objectId"]), session)

    async def _watch_inside(
        self, frame: _Handle, at: Point, around: _Handle, inner: dict[str, _Handle]
    ) -> _Handle:
        """Get the watch of the innermost frame at a point, where the mouse has to come.

        Args:
            frame: The element that shows a frame at the point
            at: The point in the document of that element
            around: The watch of that document, which gets the mouse where the element
                shows a picture, or its border
            inner: The watches of frames that were begun, by the frame; gets the new ones

        Raises:
            RuntimeError: If a frame there is gone or does not answer
        """
        owner: _Handle | None = frame
        while owner:
            described = await self._cdp.send(
                "DOM.describeNode", {"objectId": owner.id}, session=owner.session
            )
            frame_id = described["node"].get("frameId")
            inside = await self._call(owner, _INTO_FRAME_JS, *at)
            if frame_id is None or inside is None:
                break
            at = inside
            session = self._page_frames.session_showing(frame_id, owner.session)
            if frame_id not in inner or inner[frame_id].session is not session:
                inner[frame_id] = await self._watch_mouse(Document(frame_id, ""), session)
            around = inner[frame_id]
            owner = await self._call_for_handle(around, _FRAME_AT_JS, *at)
        return around

    async def _release(self, group: str) -> None:
        """Let the page and its frames forget what a group of handles stands for."""
        params = {"objectGroup": group}
        for session in self._holding.pop(group, set()) - {self._cdp.page}:
            self._cdp.tell("Runtime.releaseObjectGroup", params, session)
        await self._cdp.send("Runtime.releaseObjectGroup", params)

    async def _label_of(self, element: _Handle) -> _Handle | None:
        """Get the page's handle of the label that operates an element, if one does."""
        try:
            return await self._call_for_handle(element, _LABEL_JS)
        except RuntimeError as e:
            logger.debug(f"Could not look for a label: {e}")
            return None

    async def _point_on(
        self, element: _Handle, root: str | None, owners: list[DomNode]
    ) -> tuple[int, int] | None:
        """Scroll to an element, and get a point where a press reaches it.

        Args:
            element: The page's handle of the element
            root: Frame at the top of the element's process, as in DomNode
            owners: Elements that show the frames from the page down to the element
        """
        nodes: list[tuple[_Handle, tuple[float, ...]]] = [(element, (0.5,))]
        if label := await self._label_of(element):
            nodes.append((label, _ALONG_LABEL))
        # Scrolling only if needed leaves an element under a fixed header, and the
        # middle of a tall one out of view
        for center in (False, True):
            for handle, along in nodes:
                if center:
                    await self._call(handle, _CENTER_JS)
                point = await self._hit_along(handle, along, element, root, owners)
                if point is not None:
                    return point
        return None

    async def _hit_along(
        self,
        handle: _Handle,
        along: tuple[float, ...],
        element: _Handle,
        root: str | None,
        owners: list[DomNode],
    ) -> tuple[int, int] | None:
        """Get a point on an element or its label where a press reaches the element.

        Args:
            handle: The page's handle of the element or its label
            along: Where to try, as parts of the width
            element: The page's handle of the element
            root: Frame at the top of the element's process, as in DomNode
            owners: Elements that show the frames from the page down to the element

        Returns:
            The point in the page
        """
        node = {"objectId": handle.id}
        try:
            await self._cdp.send(
                "DOM.scrollIntoViewIfNeeded", node, session=handle.session
            )
            # One quad per line of a link that wraps, where the middle is not the link
            quads = await self._cdp.send(
                "DOM.getContentQuads", node, session=handle.session
            )
        except RuntimeError as e:
            logger.debug(f"The element has no position: {e}")
            return None
        for x1, y1, x2, y2, x3, y3, x4, y4 in quads.get("quads", []):
            for part in along:
                inside: Point = (
                    (x1 + x4) / 2 * (1 - part) + (x2 + x3) / 2 * part,
                    (y1 + y4) / 2 * (1 - part) + (y2 + y3) / 2 * part,
                )
                at = await self._page_frames.scroll_to(inside, root)
                x, y = int(at[0]), int(at[1])
                if await self._is_hit(element, owners, x, y):
                    return x, y
        return None

    async def _handle_of(
        self, dom_node: DomNode, group: str = _OF_SNAPSHOT
    ) -> _Handle:
        """Get the page's handle of a DOM node.

        The page keeps the node, and all that is asked for with the handle, until
        the group is released.
        """
        session = self._cdp.session_of(dom_node.root)
        self._holding.setdefault(group, set()).add(session)
        resolved = await self._cdp.send(
            "DOM.resolveNode",
            {"backendNodeId": dom_node.number, "objectGroup": group},
            session=session,
        )
        return _Handle(str(resolved["object"]["objectId"]), session)

    async def _call_for_handle(
        self, handle: _Handle, function: str, *arguments: float
    ) -> _Handle | None:
        """Like _call, but get a handle of the answer, or None for null."""
        answer = await self._cdp.send(
            "Runtime.callFunctionOn",
            {
                "objectId": handle.id,
                "functionDeclaration": function,
                "arguments": [{"value": argument} for argument in arguments],
            },
            session=handle.session,
        )
        object_id = answer["result"].get("objectId")
        return None if object_id is None else _Handle(object_id, handle.session)

    async def _insert(self, text: str, field: _Handle) -> bool:
        """Send text to the selection, and tell whether the document of a field took it.

        A number field takes no letters, for example, and a field with a length
        limit only the start. The text counts as taken when the page can no longer
        tell, as it was left or opened a dialog.
        """
        watch = await self._call_for_handle(field, _WATCH_INPUT_JS)
        assert watch is not None
        # The page passes it on to the frame that has the focus
        await self._cdp.send("Input.insertText", {"text": text})
        try:
            taken = await self._call(watch, _TOOK_JS, text)
        except RuntimeError as e:
            logger.debug(f"Could not ask whether the text was taken: {e}")
            return True
        if not taken:
            logger.error("The field of the page did not take all of the text")
        return bool(taken)

    async def _call(
        self, handle: _Handle, function: str, *arguments: float | str
    ) -> Any:
        """Call a function of the page on what a handle stands for."""
        answer = await self._cdp.send(
            "Runtime.callFunctionOn",
            {
                "objectId": handle.id,
                "functionDeclaration": function,
                "arguments": [{"value": argument} for argument in arguments],
                "returnByValue": True,
            },
            session=handle.session,
        )
        return answer["result"].get("value")

    async def _is_hit(
        self, element: _Handle, owners: list[DomNode], x: float, y: float
    ) -> bool:
        """Check that a press at a point of the page reaches an element."""
        try:
            inside = await self._inside_frame(owners, x, y)
            return (
                inside is not None
                and await self._call(element, _IS_HIT_JS, *inside) is True
            )
        except (RuntimeError, KeyError) as e:
            logger.error(f"Could not check what is at ({x}, {y}): {e}")
            return False

    async def _inside_frame(
        self, owners: list[DomNode], x: float, y: float
    ) -> Point | None:
        """Convert a point of the page to one in a frame, or None if that is covered."""
        # One by one: a script cannot look out of a frame of another origin
        for owner in owners:
            point = await self._call(await self._handle_of(owner), _INTO_FRAME_JS, x, y)
            if point is None:
                return None
            x, y = point
        return x, y

    async def type_by_ref(
        self,
        ref: str,
        text: str,
        *,
        clear_first: bool = False,
    ) -> bool:
        """Type text into an element by ref.

        Focuses the element, clears it if asked, and inserts the text after what
        it holds.

        Args:
            ref: Reference ID
            text: Text to type
            clear_first: Clear existing content first

        Returns:
            True if typed successfully
        """
        node = await self.get_node_by_ref(ref)
        if not node:
            logger.warning(f"Node not found for ref: {ref}")
            return False

        if not await self.focus_by_ref(ref):
            logger.warning(f"Could not focus element: {ref}")
            return False

        # Small delay after focus
        await asyncio.sleep(0.05)

        try:
            self._typed_into = None
            await self._release(_OF_TYPING)
            field, _ = await self._hold(self._ref_to_backend_node_id[ref], _OF_TYPING)
            if await self._call(field, _TAKES_TEXT_JS, False) is not True:
                logger.error(f"{ref} takes no text")
                return False

            # In the page, as it can cancel the keys that select. What is inserted
            # takes the place of what is selected.
            await self._call(field, _SELECT_JS, clear_first)
            if not await self._insert(text, field):
                return False
            self._typed_into = field
            logger.info(f"Typed {len(text)} characters into {ref}")
            return True

        except Exception as e:
            logger.error(f"Type failed for {ref}: {e}")
            return False

    async def insert_text(self, text: str) -> bool:
        """Type where the focus is, in the document that was typed into last."""
        try:
            if self._typed_into is None or not await self._call(
                self._typed_into, _TAKES_TEXT_JS, True
            ):
                logger.error("No field of the page has the focus")
                return False
            return await self._insert(text, self._typed_into)
        except Exception as e:
            logger.error(f"Typing into the page failed: {e}")
            return False

    async def press_enter(self) -> bool:
        """Press Enter where the focus of the page is."""
        key = {"key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13}
        try:
            await self._cdp.send(
                "Input.dispatchKeyEvent", {"type": "keyDown", "text": "\r", **key}
            )
            await self._cdp.send("Input.dispatchKeyEvent", {"type": "keyUp", **key})
        except Exception as e:
            logger.error(f"Pressing Enter in the page failed: {e}")
            return False
        return True

    async def focus_by_ref(self, ref: str) -> bool:
        """Focus an element by ref.

        Args:
            ref: Reference ID

        Returns:
            True if focused successfully; False for an element that cannot take
            the focus, such as one behind a modal dialog
        """
        dom_node = self._ref_to_backend_node_id.get(ref)
        if dom_node is None:
            logger.warning(f"No backend node ID for ref: {ref}")
            return False
        try:
            element, _ = await self._hold(dom_node)
            return await self._call(element, _FOCUS_JS) is True
        except Exception as e:
            logger.error(f"Could not focus {ref}: {e}")
            return False

    def get_backend_name(self) -> str:
        """Get backend name.

        Returns:
            "cdp"
        """
        return "cdp"


def _walk(node: AccessibilityNode) -> Iterator[AccessibilityNode]:
    yield node
    for child in node.children:
        yield from _walk(child)
