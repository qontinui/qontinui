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
import json
import logging
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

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

from qontinui.hal.implementations.accessibility.ref_manager import RefManager
from qontinui.hal.interfaces.accessibility_capture import IAccessibilityCapture

logger = logging.getLogger(__name__)


# Chromium's names for roles that have another name here
_CDP_ROLES = {
    "StaticText": AccessibilityRole.STATIC_TEXT.value,
    "image": AccessibilityRole.IMG.value,
    "RootWebArea": AccessibilityRole.DOCUMENT.value,
}

# Groups of handles of the page: those used with one snapshot, and those of the field
# that was typed into last
_OF_SNAPSHOT = "qontinui snapshot"
_OF_TYPING = "qontinui typing"


# Where a point of the viewport is inside a frame; null when a press misses the
# frame. A rotated, skewed or zoomed frame is not converted, so its elements count as
# covered.
_INTO_FRAME_JS = """function(x, y) {
  if (this.getRootNode().elementFromPoint(x, y) !== this) return null;
  const box = this.getBoundingClientRect(), style = getComputedStyle(this);
  x = (x - box.left) * (this.offsetWidth / box.width);
  y = (y - box.top) * (this.offsetHeight / box.height);
  return [
    x - this.clientLeft - parseFloat(style.paddingLeft),
    y - this.clientTop - parseFloat(style.paddingTop),
  ];
}"""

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

    def __init__(self, config: AccessibilityConfig | None = None) -> None:
        """Initialize CDP capture.

        Args:
            config: Accessibility configuration. If None, uses defaults.
        """
        self._config = config or AccessibilityConfig()
        self._ws: Any = None  # aiohttp WebSocket connection
        self._session: Any = None  # aiohttp ClientSession
        self._ws_url: str | None = None
        self._message_id: int = 0
        self._pending_responses: dict[int, asyncio.Future[dict[str, Any]]] = {}
        # Mouse and key events the page has not answered. It answers one that
        # opened an alert only when the alert closes.
        self._pending_input: set[int] = set()
        self._dialog_is_open = False
        # The page's handle of the element typed into last; it outlives the element
        self._typed_into: str | None = None
        self._ref_manager = RefManager()
        self._current_snapshot: AccessibilitySnapshot | None = None
        self._receive_task: asyncio.Task[None] | None = None
        # Map ref -> backendDOMNodeId for bounds retrieval and interaction
        self._ref_to_backend_node_id: dict[str, int] = {}
        # DOM node id -> its frame and the document the frame showed. A later
        # document may use the same id for another element.
        self._document_of: dict[str, tuple[str, str]] = {}
        self._persistence_dir = Path.home() / ".qontinui" / "cdp_refs"

    async def connect(
        self,
        target: str | int | None = None,
        *,
        host: str = "localhost",
        port: int = 9222,
        timeout: float = 30.0,
    ) -> bool:
        """Connect to a browser via CDP.

        Args:
            target: Target page URL, index, or None for first available
            host: CDP host
            port: CDP port
            timeout: Connection timeout

        Returns:
            True if connected successfully
        """
        import aiohttp

        # Also releases what is left of a connection that was lost
        await self.disconnect()

        try:
            self._session = aiohttp.ClientSession()

            # Get list of available targets
            targets_url = f"http://{host}:{port}/json"
            async with asyncio.timeout(timeout):
                async with self._session.get(targets_url) as resp:
                    if resp.status != 200:
                        logger.error(f"Failed to get targets: {resp.status}")
                        await self.disconnect()
                        return False
                    targets = await resp.json()

            # Filter to page targets
            page_targets = [t for t in targets if t.get("type") == "page"]
            if not page_targets:
                logger.error("No page targets available")
                await self.disconnect()
                return False

            # Select target
            selected_target = None
            if target is None:
                selected_target = page_targets[0]
            elif isinstance(target, int):
                if 0 <= target < len(page_targets):
                    selected_target = page_targets[target]
            elif isinstance(target, str):
                # Match by URL
                for t in page_targets:
                    if target in t.get("url", ""):
                        selected_target = t
                        break

            if not selected_target:
                logger.error(f"Target not found: {target}")
                await self.disconnect()
                return False

            # Connect to WebSocket
            self._ws_url = selected_target.get("webSocketDebuggerUrl")
            if not self._ws_url:
                logger.error("No WebSocket URL for target")
                await self.disconnect()
                return False

            async with asyncio.timeout(timeout):
                # The tree of a large page is larger than the default limit
                self._ws = await self._session.ws_connect(self._ws_url, max_msg_size=0)

            # Start message receive task
            self._receive_task = asyncio.create_task(self._receive_messages())

            # Enable required CDP domains
            await self._send_command("Accessibility.enable")
            await self._send_command("DOM.enable")
            await self._send_command("Page.enable")

            logger.info(f"Connected to CDP: {selected_target.get('url', 'unknown')}")
            return True

        except TimeoutError:
            logger.error(f"Connection timeout after {timeout}s")
            await self.disconnect()
            return False
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            await self.disconnect()
            return False

    async def disconnect(self) -> None:
        """Disconnect from CDP.

        Saves ref fingerprints to disk before clearing state so they can
        be re-resolved on the next connect.
        """
        # Persist refs before clearing
        if self._ref_manager.count > 0:
            path = self._ref_persistence_path()
            if path is not None:
                try:
                    self._ref_manager.save(path)
                except Exception as e:
                    logger.debug("Failed to persist CDP refs: %s", e)

        if self._receive_task:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
            self._receive_task = None

        if self._ws:
            await self._ws.close()
            self._ws = None

        if self._session:
            await self._session.close()
            self._session = None

        self._ws_url = None
        self._pending_responses.clear()
        self._dialog_is_open = False
        self._ref_to_backend_node_id.clear()

    def is_connected(self) -> bool:
        """Check if connected to CDP.

        Returns:
            True if connected
        """
        return self._ws is not None and not self._ws.closed

    def _ref_persistence_path(self) -> Path | None:
        """Get the persistence file path for the current target's refs."""
        if not self.saves_refs or self._ws_url is None:
            return None
        # Sanitise URL into a safe filename
        safe = "".join(
            c if c.isalnum() or c in " -_" else "_" for c in self._ws_url
        ).strip()[:80]
        return self._persistence_dir / f"{safe}.json"

    async def _send_command(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Send CDP command and wait for response.

        Args:
            method: CDP method name
            params: Method parameters
            timeout: Response timeout

        Returns:
            Response result

        Raises:
            RuntimeError: If not connected or command fails
        """
        if not self.is_connected():
            raise RuntimeError("Not connected to CDP")
        if self._dialog_is_open:
            if (params or {}).get("type") in ("mouseReleased", "keyUp"):
                return {}  # the press before it was already acted on
            raise RuntimeError("The page waits for an open dialog, such as an alert")

        self._message_id += 1
        msg_id = self._message_id

        message = {"id": msg_id, "method": method}
        if params:
            message["params"] = params

        # Create future for response
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_event_loop().create_future()
        )
        self._pending_responses[msg_id] = future
        if method.startswith("Input."):
            self._pending_input.add(msg_id)

        try:
            await self._ws.send_json(message)
            async with asyncio.timeout(timeout):
                result = await future
                return result
        except TimeoutError as e:
            raise RuntimeError(f"CDP command timeout: {method}") from e
        finally:
            self._pending_responses.pop(msg_id, None)
            self._pending_input.discard(msg_id)

    async def _receive_messages(self) -> None:
        """Background task to receive CDP messages."""
        import aiohttp

        try:
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)

                    # Handle response
                    if "id" in data:
                        msg_id = data["id"]
                        future = self._pending_responses.get(msg_id)
                        if future and not future.done():
                            if "error" in data:
                                future.set_exception(
                                    RuntimeError(
                                        data["error"].get("message", "CDP error")
                                    )
                                )
                            else:
                                future.set_result(data.get("result", {}))
                    elif data.get("method") == "Page.javascriptDialogOpening":
                        self._dialog_is_open = True
                        for msg_id in self._pending_input:
                            future = self._pending_responses[msg_id]
                            if not future.done():
                                future.set_result({})
                    elif data.get("method") == "Page.javascriptDialogClosed":
                        self._dialog_is_open = False

                elif msg.type == aiohttp.WSMsgType.ERROR:
                    logger.error(f"WebSocket error: {self._ws.exception()}")
                    break

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Receive error: {e}")
        finally:
            for future in self._pending_responses.values():
                if not future.done():
                    future.set_exception(RuntimeError("The CDP connection was lost"))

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
        self._document_of.clear()
        self.is_partial = False
        await self._release(_OF_SNAPSHOT)

        root_node = await self._capture_frames(config)

        # Assign refs
        total_refs = self._ref_manager.assign_refs(
            root_node,
            interactive_only=config.interactive_only,
        )

        # Get page info
        page_info = await self._send_command("Page.getNavigationHistory")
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
        # Before the trees: an element of a document that comes later is not used
        page = (await self._send_command("Page.getFrameTree"))["frameTree"]
        root, unread = await self._capture_frame(page["frame"], config)
        by_dom_id = {n.automation_id: n for n in _walk(root) if n.automation_id}
        waiting = list(page.get("childFrames", []))
        while waiting:
            entry = waiting.pop(0)
            frame_id = entry["frame"]["id"]
            try:
                owner = await self._send_command(
                    "DOM.getFrameOwner", {"frameId": frame_id}
                )
                dom_id = str(owner["backendNodeId"])
                parent = by_dom_id.get(dom_id)
                if parent is None:
                    continue  # the frame is not shown
                frame_root, unread_inside = await self._capture_frame(
                    entry["frame"], config
                )
            except RuntimeError as e:
                if not self.is_connected():
                    raise
                logger.debug(f"Frame {frame_id} could not be read: {e}")
                self.is_partial = True
                continue
            parent.children.append(frame_root)
            by_dom_id.update(
                {n.automation_id: n for n in _walk(frame_root) if n.automation_id}
            )
            unread = (unread - {dom_id}) | unread_inside
            waiting.extend(entry.get("childFrames", []))
        if unread:
            # Frames of other sites live in processes this connection cannot read
            logger.warning(f"{len(unread)} frame(s) of the page could not be read")
        return root

    async def _capture_frame(
        self, frame: dict[str, Any], config: AccessibilityConfig
    ) -> tuple[AccessibilityNode, set[str]]:
        """Read one frame's tree; also returns the DOM ids of the frames in it."""
        params: dict[str, Any] = {"frameId": frame["id"]}
        if config.max_depth:
            params["depth"] = config.max_depth
        result = await self._send_command("Accessibility.getFullAXTree", params)
        ax_nodes = result.get("nodes", [])
        if not ax_nodes:
            raise RuntimeError("No accessibility nodes returned")
        node_index = {n["nodeId"]: n for n in ax_nodes if n.get("nodeId")}
        document = (frame["id"], frame["loaderId"])
        for ax_node in ax_nodes:
            self._document_of[str(ax_node.get("backendDOMNodeId"))] = document
        inner = {
            str(n.get("backendDOMNodeId"))
            for n in ax_nodes
            if n.get("role", {}).get("value") == "Iframe"
        }
        return self._convert_ax_node(ax_nodes[0], node_index, config), inner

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
    ) -> AccessibilityNode:
        """Convert CDP AX node to our model.

        Args:
            ax_node: CDP accessibility node
            node_index: Index of all nodes by ID
            config: Capture configuration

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

        # Store backendDOMNodeId for later interaction (bounds, click, focus, etc.)
        # We store it in automation_id field temporarily; will be moved to internal mapping
        backend_dom_node_id = ax_node.get("backendDOMNodeId")
        automation_id_str = str(backend_dom_node_id) if backend_dom_node_id else None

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
                children.append(self._convert_ax_node(child_ax, node_index, config))

        return AccessibilityNode(
            ref="",  # Will be assigned by RefManager
            role=role,
            name=name,
            value=value if config.include_value else None,
            description=description,
            bounds=None,  # Bounds will be fetched on-demand via _get_bounds_for_node
            state=state,
            is_interactive=is_interactive,
            automation_id=automation_id_str,  # Store backendDOMNodeId here temporarily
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
        """Build mapping from ref to backendDOMNodeId by walking the tree.

        Args:
            node: Current node to process
        """
        # If node has a ref and automation_id (which stores backendDOMNodeId)
        if node.ref and node.automation_id:
            try:
                backend_node_id = int(node.automation_id)
                self._ref_to_backend_node_id[node.ref] = backend_node_id
            except ValueError:
                pass  # Not a valid backend node ID

        # Process children
        for child in node.children:
            self._build_ref_to_backend_node_mapping(child)

    async def _get_bounds_of(self, node: dict[str, Any]) -> AccessibilityBounds | None:
        """Get bounds for a node using CDP DOM.getBoxModel.

        Args:
            node: What names the DOM node in a CDP command

        Returns:
            AccessibilityBounds if available, None otherwise
        """
        if not self.is_connected():
            return None

        try:
            # Use DOM.getBoxModel to get the element's bounding box
            result = await self._send_command("DOM.getBoxModel", node)

            model = result.get("model")
            if not model:
                return None

            # A button made of padding has no content
            for quad in (model.get("content"), model.get("border")):
                if not quad or len(quad) < 8:
                    continue
                # The 4 corners: [x1, y1, x2, y2, x3, y3, x4, y4]
                x = int(min(quad[0::2]))
                y = int(min(quad[1::2]))
                width = int(max(quad[0::2]) - x)
                height = int(max(quad[1::2]) - y)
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
            AccessibilityBounds if available, None otherwise
        """
        backend_node_id = self._ref_to_backend_node_id.get(ref)
        if not backend_node_id:
            return None

        bounds = await self._get_bounds_of({"backendNodeId": backend_node_id})
        if bounds is None and (label := await self._label_of(backend_node_id)):
            bounds = await self._get_bounds_of({"objectId": label})
        return bounds

    async def get_identity_by_ref(self, ref: str) -> str | None:
        """Name an element by its DOM node, which outlives a snapshot."""
        dom_id = self._ref_to_backend_node_id.get(ref)
        node = await self.get_node_by_ref(ref)
        if dom_id is None or node is None:
            return None
        document = self._document_of[str(dom_id)]
        return f"{dom_id} {node.role.value} {node.name} {document}"

    async def _frames_to(self, backend_node_id: int) -> list[str] | None:
        """Get the frames from the page down to the one that holds a DOM node.

        Returns:
            Frame ids, or None when the frame no longer shows the node's document
        """
        document = self._document_of.get(str(backend_node_id))
        page = await self._send_command("Page.getFrameTree")
        waiting: list[tuple[dict[str, Any], list[str]]] = [(page["frameTree"], [])]
        while waiting:
            entry, above = waiting.pop()
            frame = entry["frame"]
            path = [*above, frame["id"]]
            if (frame["id"], frame["loaderId"]) == document:
                return path
            waiting.extend((child, path) for child in entry.get("childFrames", []))
        logger.error("The page has left the document of the element")
        return None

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

        Nothing is clicked when something else covers it there.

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
        backend_node_id = self._ref_to_backend_node_id.get(ref)
        if not backend_node_id:
            logger.warning(f"No backend node ID for ref: {ref}")
            return False
        try:
            frames = await self._frames_to(backend_node_id)
            if frames is None:
                return False
            point = await self._point_on(backend_node_id, frames)
        except RuntimeError as e:
            logger.error(f"Could not get the position of {ref}: {e}")
            return False
        if point is None:
            logger.error(f"{ref} is not shown, or another element of the page covers it")
            return False
        center_x, center_y = point

        try:
            # Perform mouse click sequence: move -> mousePressed -> mouseReleased
            # First move to the location
            await self._send_command(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseMoved",
                    "x": center_x,
                    "y": center_y,
                },
            )

            # The page may have shown something for the mouse
            if not await self._is_hit(backend_node_id, frames, center_x, center_y):
                logger.error(f"{ref} was covered when the mouse came to it")
                return False

            # Mouse down
            await self._send_command(
                "Input.dispatchMouseEvent",
                {
                    "type": "mousePressed",
                    "x": center_x,
                    "y": center_y,
                    "button": "left",
                    "clickCount": 1,
                },
            )

            # Mouse up
            await self._send_command(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseReleased",
                    "x": center_x,
                    "y": center_y,
                    "button": "left",
                    "clickCount": 1,
                },
            )

            logger.info(f"Clicked {ref} at ({center_x}, {center_y})")
            return True

        except Exception as e:
            logger.error(f"Click failed for {ref}: {e}")
            return False

    async def _release(self, group: str) -> None:
        """Let the page forget what a group of handles stands for."""
        await self._send_command("Runtime.releaseObjectGroup", {"objectGroup": group})

    async def _label_of(self, dom_id: int) -> str | None:
        """Get the page's handle of the label that operates a DOM node, if one does."""
        try:
            return await self._call_for_handle(await self._handle_of(dom_id), _LABEL_JS)
        except RuntimeError as e:
            logger.debug(f"Could not look for a label of {dom_id}: {e}")
            return None

    async def _point_on(
        self, dom_id: int, frames: list[str]
    ) -> tuple[int, int] | None:
        """Scroll to an element, and get a point where a press reaches it.

        Args:
            dom_id: The element
            frames: Frames from the page down to the one that holds the element
        """
        nodes: list[tuple[str, tuple[float, ...]]] = [
            (await self._handle_of(dom_id), (0.5,))
        ]
        if label := await self._label_of(dom_id):
            nodes.append((label, _ALONG_LABEL))
        # Scrolling only if needed leaves an element under a fixed header, and the
        # middle of a tall one out of view
        for center in (False, True):
            for handle, along in nodes:
                if center:
                    await self._call(handle, _CENTER_JS)
                point = await self._hit_along(handle, along, dom_id, frames)
                if point is not None:
                    return point
        return None

    async def _hit_along(
        self, handle: str, along: tuple[float, ...], dom_id: int, frames: list[str]
    ) -> tuple[int, int] | None:
        """Get a point on an element or its label where a press reaches the element.

        Args:
            handle: The page's handle of the element or its label
            along: Where to try, as parts of the width
            dom_id: The element
            frames: Frames from the page down to the one that holds the element
        """
        node = {"objectId": handle}
        try:
            await self._send_command("DOM.scrollIntoViewIfNeeded", node)
            # One quad per line of a link that wraps, where the middle is not the link
            quads = await self._send_command("DOM.getContentQuads", node)
        except RuntimeError as e:
            logger.debug(f"{dom_id} has no position: {e}")
            return None
        for x1, y1, x2, y2, x3, y3, x4, y4 in quads.get("quads", []):
            for part in along:
                x = int((x1 + x4) / 2 * (1 - part) + (x2 + x3) / 2 * part)
                y = int((y1 + y4) / 2 * (1 - part) + (y2 + y3) / 2 * part)
                if await self._is_hit(dom_id, frames, x, y):
                    return x, y
        return None

    async def _handle_of(self, dom_id: int, group: str = _OF_SNAPSHOT) -> str:
        """Get the page's handle of a DOM node.

        The page keeps the node, and all that is asked for with the handle, until
        the group is released.
        """
        resolved = await self._send_command(
            "DOM.resolveNode", {"backendNodeId": dom_id, "objectGroup": group}
        )
        return str(resolved["object"]["objectId"])

    async def _ask(
        self, dom_id: int, function: str, *arguments: float | str
    ) -> Any:
        """Call a function of the page on a DOM node."""
        return await self._call(await self._handle_of(dom_id), function, *arguments)

    async def _call_for_handle(self, handle: str, function: str) -> str | None:
        """Like _call, but get a handle of the answer, or None for null."""
        answer = await self._send_command(
            "Runtime.callFunctionOn",
            {"objectId": handle, "functionDeclaration": function},
        )
        return cast(str | None, answer["result"].get("objectId"))

    async def _insert(self, text: str, field: str) -> bool:
        """Send text to the selection, and tell whether the document of a field took it.

        A number field takes no letters, for example, and a field with a length
        limit only the start. The text counts as taken when the page can no longer
        tell, as it was left or opened a dialog.
        """
        watch = await self._call_for_handle(field, _WATCH_INPUT_JS)
        assert watch is not None
        await self._send_command("Input.insertText", {"text": text})
        try:
            taken = await self._call(watch, _TOOK_JS, text)
        except RuntimeError as e:
            logger.debug(f"Could not ask whether the text was taken: {e}")
            return True
        if not taken:
            logger.error("The field of the page did not take all of the text")
        return bool(taken)

    async def _call(self, handle: str, function: str, *arguments: float | str) -> Any:
        """Call a function of the page on what a handle stands for."""
        answer = await self._send_command(
            "Runtime.callFunctionOn",
            {
                "objectId": handle,
                "functionDeclaration": function,
                "arguments": [{"value": argument} for argument in arguments],
                "returnByValue": True,
            },
        )
        return answer["result"].get("value")

    async def _is_hit(
        self, backend_node_id: int, frames: list[str], x: float, y: float
    ) -> bool:
        """Check that a press at a point of the viewport reaches an element."""
        try:
            # One by one: a script cannot look out of a frame of another origin
            for frame_id in frames[1:]:
                owner = await self._send_command(
                    "DOM.getFrameOwner", {"frameId": frame_id}
                )
                point = await self._ask(owner["backendNodeId"], _INTO_FRAME_JS, x, y)
                if point is None:
                    return False
                x, y = point
            return await self._ask(backend_node_id, _IS_HIT_JS, x, y) is True
        except (RuntimeError, KeyError) as e:
            logger.error(f"Could not check what is at ({x}, {y}): {e}")
            return False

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
            field = await self._handle_of(
                self._ref_to_backend_node_id[ref], _OF_TYPING
            )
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
            await self._send_command(
                "Input.dispatchKeyEvent", {"type": "keyDown", "text": "\r", **key}
            )
            await self._send_command(
                "Input.dispatchKeyEvent", {"type": "keyUp", **key}
            )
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
        backend_node_id = self._ref_to_backend_node_id.get(ref)
        if not backend_node_id:
            logger.warning(f"No backend node ID for ref: {ref}")
            return False
        try:
            if await self._frames_to(backend_node_id) is None:
                return False
            return await self._ask(backend_node_id, _FOCUS_JS) is True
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
