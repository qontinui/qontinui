"""Rust backend accessibility capture.

Delegates all accessibility operations to the Rust runner's native
accessibility layer via HTTP API. The runner exposes accessibility
endpoints on its MCP API server (default port 9876).

This backend provides the fastest and most capable accessibility
capture by leveraging Rust-native platform adapters (UIA on Windows,
AT-SPI on Linux, AX on macOS).

Each capture asks the runner for a connection of its own, so that other clients
cannot change what it reads or what its refs name. The runner then names the
connection by an id, which every request sends and every answer repeats. A runner
that returns no id is older and has one connection for all its clients.

Example:
    >>> capture = RustBackendCapture()
    >>> await capture.connect(target="desktop")
    >>> snapshot = await capture.capture_tree()
    >>> await capture.click_by_ref("@e3")
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, cast

import aiohttp
from qontinui_schemas.accessibility import (
    AccessibilityCaptureOptions,
    AccessibilityNode,
    AccessibilityRole,
    AccessibilitySelector,
    AccessibilitySnapshot,
    AccessibilityState,
)
from qontinui_schemas.accessibility.enums import AccessibilityBackend

from qontinui.hal.interfaces.accessibility_capture import (
    ConnectionLostError,
    IAccessibilityCapture,
)

logger = logging.getLogger(__name__)

# By address, as the runner does not listen on the IPv6 address of "localhost"
_RUNNER_URL = "http://127.0.0.1:9876"

# Error codes of the runner
_CONNECTION_UNKNOWN = "a11y_connection_unknown"
_CONNECTION_LIMIT = "a11y_connection_limit"

# Shorter than the time a closing accessibility session waits
_RELEASE_TIMEOUT_S = 3.0


class _RunnerRefusedError(RuntimeError):
    """The runner answered with an error."""

    def __init__(self, status: int, path: str, body: str) -> None:
        super().__init__(f"Runner API error {status} on POST {path}: {body}")
        try:
            fields = json.loads(body)
        except ValueError:
            fields = None
        if not isinstance(fields, dict):
            fields = {}
        self.code = fields.get("code")
        self.connection_id = fields.get("connection_id")


class _ForeignAnswerError(RuntimeError):
    """The answer is not about this client's connection.

    Unlike after ConnectionLostError, the request may have done something.
    """


class RustBackendCapture(IAccessibilityCapture):
    """Delegates accessibility to the Rust runner's native accessibility layer.

    All operations are forwarded as HTTP requests to the runner's MCP API
    server. The runner performs the actual platform-specific accessibility
    operations using its Rust-native adapters.

    Args:
        runner_url: Base URL of the runner's HTTP API (default: http://127.0.0.1:9876).
        timeout: HTTP request timeout in seconds (default: 30).
    """

    def __init__(
        self,
        runner_url: str = _RUNNER_URL,
        timeout: float = 30.0,
    ) -> None:
        self._runner_url = runner_url.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self._connected = False
        # Kept while disconnected, to move the same connection when reconnecting
        self._connection_id: str | None = None
        self._last_snapshot: AccessibilitySnapshot | None = None
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create an aiohttp session."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
        return self._session

    async def _post(
        self, path: str, json: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Make a POST request to the runner API.

        Args:
            path: API path (e.g., "/a11y/connect")
            json: Optional JSON body

        Returns:
            Response JSON dict

        Raises:
            RuntimeError: If the request fails
        """
        session = await self._get_session()
        url = f"{self._runner_url}{path}"
        try:
            async with session.post(url, json=json or {}) as resp:
                if resp.status >= 400:
                    raise _RunnerRefusedError(resp.status, path, await resp.text())
                return cast(dict[str, Any], await resp.json())
        except (aiohttp.ClientError, TimeoutError) as e:
            raise RuntimeError(f"Failed to reach runner at {url}: {e!r}") from e

    async def _request(
        self, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Make a POST request that needs a connection.

        Without the check, a request after the connection was lost would name no
        id and so reach the connection that other clients share.

        Args:
            path: API path
            body: Optional JSON body, without the connection's id

        Returns:
            Response JSON dict

        Raises:
            ConnectionLostError: If nothing is connected
            RuntimeError: If the request fails, or the answer is not about the
                connection
        """
        if not self._connected:
            raise ConnectionLostError("Not connected to an accessibility source")
        return await self._send(path, body)

    async def _send(
        self, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Make a POST request that names the connection this capture holds.

        Args:
            path: API path
            body: Optional JSON body, without the connection's id

        Returns:
            Response JSON dict

        Raises:
            ConnectionLostError: If the runner no longer has the connection
            RuntimeError: If the request fails, or the answer is not about the
                connection
        """
        held = self._connection_id
        if held is None:
            return await self._post(path, json=body)
        refused: _RunnerRefusedError | None = None
        try:
            result = await self._post(path, json={**(body or {}), "connection_id": held})
            answered = result.get("connection_id")
        except _RunnerRefusedError as e:
            if e.code == _CONNECTION_UNKNOWN:
                self._forget_connection()
                raise ConnectionLostError(
                    "The runner has ended this client's accessibility connection"
                ) from e
            if e.connection_id == held:
                raise
            refused = e
        else:
            if answered == held:
                return result
        # As when the runner was replaced by an older one, which answers for the
        # connection all its clients share
        self._forget_connection()
        raise _ForeignAnswerError(
            f"The runner's answer to {path} does not name this client's "
            "accessibility connection" + (f": {refused}" if refused else "")
        ) from refused

    def _forget_connection(self) -> None:
        self._connection_id = None
        self._connected = False

    async def _get(
        self, path: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Make a GET request to the runner API.

        Args:
            path: API path
            params: Optional query parameters

        Returns:
            Response JSON dict

        Raises:
            RuntimeError: If the request fails
        """
        session = await self._get_session()
        url = f"{self._runner_url}{path}"
        try:
            async with session.get(url, params=params) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    raise RuntimeError(
                        f"Runner API error {resp.status} on GET {path}: {body}"
                    )
                return cast(dict[str, Any], await resp.json())
        except (aiohttp.ClientError, TimeoutError) as e:
            raise RuntimeError(f"Failed to reach runner at {url}: {e!r}") from e

    # ========================================================================
    # IAccessibilityCapture implementation
    # ========================================================================

    async def connect(
        self,
        target: str | int | None = None,
        *,
        host: str = "localhost",
        port: int = 9222,
        timeout: float = 30.0,
    ) -> bool:
        """Connect to an accessibility source via the Rust runner.

        Connecting again moves this client's connection to the new target, and
        opens a new one when the runner no longer has it.

        Args:
            target: Target identifier. Accepts:
                - None or "desktop": entire desktop
                - str: window title or "pid:1234"
                - int: process ID
            host: Unused, kept for interface compatibility
            port: Unused, kept for interface compatibility
            timeout: Connection timeout in seconds

        Returns:
            True if connection succeeded

        Raises:
            RuntimeError: If the runner has no room for another connection
        """
        # Build target string for the runner
        if target is None:
            target_str = "desktop"
        elif isinstance(target, int):
            target_str = f"pid:{target}"
        else:
            target_str = str(target)

        self._connected = False
        body = {"target": target_str, "backend": "auto", "own_connection": True}
        try:
            try:
                result = await self._send("/a11y/connect", body)
            except (ConnectionLostError, _ForeignAnswerError):
                # The id is dropped, so this opens a new connection
                result = await self._send("/a11y/connect", body)
        except RuntimeError as e:
            if isinstance(e, _RunnerRefusedError) and e.code == _CONNECTION_LIMIT:
                raise
            logger.exception("Failed to connect via Rust backend")
            return False

        self._connection_id = result.get("connection_id")
        self.is_shared = self._connection_id is None
        self._connected = result.get("connected", False)
        logger.info(
            "Rust backend connected: backend=%s, shared=%s",
            result.get("backend", "unknown"),
            self.is_shared,
        )
        return self._connected

    async def disconnect(self) -> None:
        """End this client's connection. One that all clients share stays."""
        self._connected = False
        self._last_snapshot = None
        try:
            if self._connection_id is not None:
                async with asyncio.timeout(_RELEASE_TIMEOUT_S):
                    await self._send("/a11y/disconnect")
        except ConnectionLostError:
            pass  # it has ended already
        except (RuntimeError, TimeoutError) as e:
            logger.warning(
                "The runner did not confirm the end of an accessibility connection, "
                "which it ends by itself when unused: %r",
                e,
            )
        finally:
            self._connection_id = None
            if self._session and not self._session.closed:
                await self._session.close()
            self._session = None

    def is_connected(self) -> bool:
        """Check if connected to an accessibility source."""
        return self._connected

    async def capture_tree(
        self,
        options: AccessibilityCaptureOptions | None = None,
    ) -> AccessibilitySnapshot:
        """Capture the accessibility tree via the Rust runner.

        Args:
            options: Capture options (max_depth, include_hidden, etc.)

        Returns:
            AccessibilitySnapshot with the captured tree

        Raises:
            RuntimeError: If not connected or capture fails
        """
        include_hidden = False
        max_depth = None
        if options is not None:
            include_hidden = options.config.include_hidden
            max_depth = options.config.max_depth

        try:
            result = await self._request(
                "/a11y/capture",
                {
                    "include_hidden": include_hidden,
                    "max_depth": max_depth,
                },
            )
        except RuntimeError:
            # Another client can end a shared connection, and a restart any
            self._connected = False
            raise

        snapshot = _parse_snapshot(result)
        self._last_snapshot = snapshot
        return snapshot

    async def get_node_by_ref(self, ref: str) -> AccessibilityNode | None:
        """Get a node by its ref ID from the last snapshot.

        Args:
            ref: Reference ID (e.g., "@e1")

        Returns:
            The node if found, None otherwise
        """
        if self._last_snapshot is None:
            return None
        return self._last_snapshot.get_node_by_ref(ref)

    async def find_nodes(
        self,
        selector: AccessibilitySelector,
    ) -> list[AccessibilityNode]:
        """Find nodes matching a selector via the Rust runner's query engine.

        Args:
            selector: Selection criteria

        Returns:
            List of matching nodes

        Raises:
            ValueError: If the runner cannot filter by a field of the selector
            ConnectionLostError: If nothing is connected
            RuntimeError: If the request fails
        """
        _refuse_unsupported(selector)

        # Use the runner's query endpoint for server-side filtering
        params: dict[str, Any] = {
            "interactive_only": selector.is_interactive or False,
        }

        if selector.role is not None:
            role = selector.role[0] if isinstance(selector.role, list) else selector.role
            params["role"] = role.value

        if selector.name is not None:
            params["label"] = selector.name

        if selector.name_contains is not None:
            params["label_contains"] = selector.name_contains

        result = await self._request("/a11y/query", params)

        nodes_data = result.get("nodes", [])
        nodes = [_parse_query_node(n) for n in nodes_data]
        if selector.name_contains is not None and selector.case_sensitive:
            # The runner then ignores case, for the whole name too
            nodes = [
                n
                for n in nodes
                if selector.name_contains in (n.name or "")
                and selector.name in (None, n.name)
            ]
        return nodes

    async def click_by_ref(self, ref: str) -> bool:
        """Click an element by ref via the Rust runner.

        Args:
            ref: Reference ID of element to click

        Returns:
            True if click succeeded

        Raises:
            ConnectionLostError: If nothing was clicked, as nothing is connected
            RuntimeError: If the request fails
        """
        result = await self._request("/a11y/click", {"ref_id": ref})
        return bool(result.get("success", False))

    async def type_by_ref(
        self,
        ref: str,
        text: str,
        *,
        clear_first: bool = False,
    ) -> bool:
        """Type text into an element by ref via the Rust runner.

        Args:
            ref: Reference ID of element to type into
            text: Text to type
            clear_first: If True, clear existing content before typing

        Returns:
            True if typing succeeded

        Raises:
            ConnectionLostError: If nothing was typed, as nothing is connected
            RuntimeError: If the request fails
        """
        result = await self._request(
            "/a11y/type_text",
            {
                "ref_id": ref,
                "text": text,
                "clear_first": clear_first,
            },
        )
        return bool(result.get("success", False))

    async def focus_by_ref(self, ref: str) -> bool:
        """Focus an element by ref via the Rust runner.

        Args:
            ref: Reference ID of element to focus

        Returns:
            True if focus succeeded

        Raises:
            ConnectionLostError: If the element was not focused, as nothing is
                connected
            RuntimeError: If the request fails
        """
        result = await self._request("/a11y/focus", {"ref_id": ref})
        return bool(result.get("success", False))

    def get_backend_name(self) -> str:
        """Get the name of this backend implementation."""
        return "rust"

    # ========================================================================
    # Health check
    # ========================================================================

    @classmethod
    async def is_runner_available(
        cls,
        runner_url: str = _RUNNER_URL,
        timeout: float = 2.0,
    ) -> bool:
        """Check if the Rust runner is reachable and has Rust accessibility enabled.

        Performs a health check and then queries the runner's accessibility
        settings to respect the ``use_rust_accessibility`` flag. If the
        runner is reachable but ``use_rust_accessibility`` is ``false``,
        this returns ``False`` so the Python HAL falls back to native
        Python backends.

        Args:
            runner_url: Base URL of the runner
            timeout: Timeout for the health check request

        Returns:
            True if the runner is reachable, healthy, **and** has
            ``use_rust_accessibility`` enabled.
        """
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=timeout)
            ) as session:
                # 1. Health check — runner must be up
                async with session.get(f"{runner_url}/health") as resp:
                    if resp.status != 200:
                        return False

                # 2. Check use_rust_accessibility setting
                try:
                    async with session.get(
                        f"{runner_url}/settings/accessibility"
                    ) as settings_resp:
                        if settings_resp.status == 200:
                            data = await settings_resp.json()
                            # The runner wraps responses in ApiResponse with a
                            # "data" field; fall back to top-level keys for
                            # forward compatibility.
                            settings_data = data.get("data", data)
                            use_rust = settings_data.get("use_rust_accessibility", True)
                            if not use_rust:
                                logger.info(
                                    "Runner is available but use_rust_accessibility"
                                    " is disabled — skipping Rust backend"
                                )
                                return False
                except (aiohttp.ClientError, KeyError, ValueError):
                    # Settings endpoint unavailable (older runner version) —
                    # fall back to assuming Rust accessibility is enabled.
                    logger.debug(
                        "Could not query accessibility settings; "
                        "assuming use_rust_accessibility=true"
                    )

                return True
        except (aiohttp.ClientError, OSError):
            return False


# ============================================================================
# Parsing helpers
# ============================================================================


# Selector fields the runner's query can filter by
_QUERY_FIELDS = {"role", "name", "name_contains", "is_interactive", "case_sensitive"}


def _refuse_unsupported(selector: AccessibilitySelector) -> None:
    """Refuse a selector that the query would answer with too many nodes."""
    unsupported = {
        name
        for name in type(selector).model_fields
        if name not in _QUERY_FIELDS
        and getattr(selector, name) is not None
    }
    if isinstance(selector.role, list) and len(selector.role) != 1:
        unsupported.add("role (as a list)")
    if selector.is_interactive is False:
        unsupported.add("is_interactive=False")
    if selector.name is not None and not selector.case_sensitive:
        unsupported.add("name (ignoring case)")
    if unsupported:
        raise ValueError(
            "The runner's accessibility query cannot filter by "
            + ", ".join(sorted(unsupported))
        )


def _parse_snapshot(data: dict[str, Any]) -> AccessibilitySnapshot:
    """Parse a snapshot response from the Rust runner into a Pydantic model.

    The Rust runner serializes UnifiedSnapshot with snake_case fields that
    map closely to the Python AccessibilitySnapshot model, but require
    some field name translation.

    Args:
        data: Raw JSON dict from the runner

    Returns:
        AccessibilitySnapshot model
    """
    root_data = data.get("root", {})
    root_node = _parse_node(root_data)

    backend_str = data.get("source", data.get("backend", "unknown"))
    try:
        backend = AccessibilityBackend(backend_str)
    except ValueError:
        backend = AccessibilityBackend.AUTO

    return AccessibilitySnapshot(
        root=root_node,
        timestamp=data.get("timestamp", time.time()),
        backend=backend,
        url=data.get("url"),
        title=data.get("title"),
        total_nodes=data.get("total_nodes", 0),
        interactive_nodes=data.get("interactive_nodes", 0),
    )


def _parse_node(data: dict[str, Any]) -> AccessibilityNode:
    """Recursively parse a node from the Rust runner's JSON format.

    Args:
        data: Raw JSON dict for a single node

    Returns:
        AccessibilityNode model
    """
    # Parse role
    role_str = data.get("role", "unknown")
    try:
        role = AccessibilityRole(role_str)
    except ValueError:
        role = AccessibilityRole.UNKNOWN

    # Parse state
    state_data = data.get("state", {})
    state = AccessibilityState(
        is_focused=state_data.get("is_focused", False),
        is_disabled=state_data.get("is_disabled", False),
        is_hidden=state_data.get("is_hidden", False),
        is_expanded=state_data.get("is_expanded"),
        is_selected=state_data.get("is_selected"),
        is_checked=state_data.get("is_checked"),
        is_pressed=state_data.get("is_pressed"),
        is_readonly=state_data.get("is_readonly", False),
        is_required=state_data.get("is_required", False),
        is_editable=state_data.get("is_editable", False),
        is_focusable=state_data.get("is_focusable", False),
        is_modal=state_data.get("is_modal", False),
    )

    # Parse children recursively
    children = [_parse_node(c) for c in data.get("children", [])]

    return AccessibilityNode(
        ref=data.get("ref_id", data.get("ref", "")),
        role=role,
        name=data.get("name"),
        value=data.get("value"),
        description=data.get("description"),
        bounds=data.get("bounds"),
        state=state,
        is_interactive=data.get("is_interactive", False),
        level=data.get("level"),
        automation_id=data.get("automation_id"),
        class_name=data.get("class_name"),
        html_tag=data.get("html_tag"),
        url=data.get("url"),
        children=children,
    )


def _parse_query_node(data: dict[str, Any]) -> AccessibilityNode:
    """Parse a query result node (flat, no children).

    Args:
        data: Node dict from the query endpoint

    Returns:
        AccessibilityNode model (leaf node, no children)
    """
    role_str = data.get("role", "unknown")
    try:
        role = AccessibilityRole(role_str)
    except ValueError:
        role = AccessibilityRole.UNKNOWN

    return AccessibilityNode(
        ref=data.get("ref_id", data.get("ref", "")),
        role=role,
        name=data.get("name"),
        value=data.get("value"),
        is_interactive=data.get("is_interactive", False),
        bounds=data.get("bounds"),
    )
