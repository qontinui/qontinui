"""An HTTP server that answers the accessibility routes of the runner.

It follows the runner's `src/mcp/accessibility.rs`, before and after clients
could ask for a connection of their own.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Answer = tuple[int, dict[str, Any]]

MAX_OWN_CONNECTIONS = 32


@dataclass
class Element:
    """An element whose centre is (x, y)."""

    role: str
    name: str
    x: int = 0
    y: int = 0

    def as_node(self, ref: str) -> dict[str, Any]:
        bounds = {"x": self.x - 10, "y": self.y - 10, "width": 20, "height": 20}
        return {
            "ref_id": ref,
            "role": self.role,
            "name": self.name,
            "bounds": bounds,
            "state": {},
            "is_interactive": True,
            "children": [],
        }


@dataclass
class Connection:
    """What the runner reads for one client, or for all that share it."""

    target: str | None = None
    tree: dict[str, Element] | None = None


class FakeRunner:
    """A runner with some windows, by the target that a client connects to.

    Attributes:
        gives_own_connections: False for a runner from before they existed
        requests: Path and body of every request over HTTP
        acted: Every click and typed text, with the element that got it
        before: Called once, before the next request over HTTP to that path
        broken: Paths that fail
    """

    def __init__(self, windows: dict[str, list[Element]], *, old: bool = False) -> None:
        self.windows = windows
        self.gives_own_connections = not old
        self.shared = Connection()
        self.own: dict[str, Connection] = {}
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.acted: list[tuple[str, ...]] = []
        self.before: dict[str, Callable[[], Any]] = {}
        self.broken: set[str] = set()
        self._lock = threading.Lock()

        runner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                runner.requests.append((self.path, body))
                runner.before.pop(self.path, lambda: None)()
                status, fields = runner.post(self.path, **body)
                content = json.dumps(fields).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                except ConnectionError:
                    pass  # the client did not wait for the answer

            def log_message(self, *_args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def paths(self) -> list[str]:
        return [path.removeprefix("/a11y/") for path, _ in self.requests]

    def expire(self) -> None:
        """End every own connection, as after 15 minutes without a request."""
        self.own.clear()

    def become_older(self) -> None:
        """Be replaced by a runner that knows no own connections."""
        self.gives_own_connections = False
        self.own.clear()
        self.shared = Connection()

    def post(self, path: str, **body: Any) -> Answer:
        """Answer a request. Tests call this for another client of the runner."""
        with self._lock:
            if not self.gives_own_connections:
                body.pop("own_connection", None)
                body.pop("connection_id", None)
            connection_id = body.pop("connection_id", None)
            status, fields = self._answer(path, connection_id, body)
            if connection_id is not None:
                fields["connection_id"] = connection_id
            return status, fields

    def _answer(self, path: str, connection_id: str | None, body: dict[str, Any]) -> Answer:
        if connection_id is not None and connection_id not in self.own:
            return 404, {"error": "connect again", "code": "a11y_connection_unknown"}
        connection = self.own[connection_id] if connection_id else self.shared
        if path == "/a11y/disconnect":
            if connection_id is not None:
                del self.own[connection_id]
            connection.target = connection.tree = None
            return 200, {"connected": False}
        if path == "/a11y/connect":
            return self._connect(connection, connection_id, body)
        if path == "/a11y/capture":
            return self._capture(connection)
        if path == "/a11y/query":
            return self._query(connection, body)
        return self._act(path, connection, body)

    def _connect(
        self, connection: Connection, connection_id: str | None, body: dict[str, Any]
    ) -> Answer:
        opens = body.get("own_connection", False) and connection_id is None
        if opens and len(self.own) >= MAX_OWN_CONNECTIONS:
            return 429, {"error": "too many are open", "code": "a11y_connection_limit"}
        if opens:
            connection = Connection()
        connection.target = connection.tree = None
        if "/a11y/connect" in self.broken or body["target"] not in self.windows:
            return 500, {"error": "no such window"}
        connection.target = body["target"]
        answer = {"connected": True, "backend": "atspi"}
        if opens:
            answer["connection_id"] = str(uuid.uuid4())
            self.own[str(answer["connection_id"])] = connection
        return 200, answer

    def _capture(self, connection: Connection) -> Answer:
        if connection.target is None:
            return 400, {"error": "Not connected to an accessibility source"}
        if "/a11y/capture" in self.broken:
            return 500, {"error": "the window does not answer"}
        elements = self.windows[connection.target]
        connection.tree = {f"@e{i}": e for i, e in enumerate(elements, start=2)}
        children = [element.as_node(ref) for ref, element in connection.tree.items()]
        root = {"ref_id": "@e1", "role": "window", "state": {}, "children": children}
        return 200, {"root": root, "source": "atspi", "timestamp": 0}

    def _query(self, connection: Connection, body: dict[str, Any]) -> Answer:
        if connection.tree is None:
            return 400, {"error": "No accessibility tree captured yet"}
        nodes = [
            element.as_node(ref)
            for ref, element in connection.tree.items()
            if body.get("role") in (None, element.role)
            and body.get("label") in (None, element.name)
            and body.get("label_contains", "").lower() in element.name.lower()
        ]
        return 200, {"count": len(nodes), "nodes": nodes}

    def _act(self, path: str, connection: Connection, body: dict[str, Any]) -> Answer:
        element = (connection.tree or {}).get(body["ref_id"])
        if element is None:
            error = f"Element not found: {body['ref_id']}"
            return 400, {"success": False, "error": error}
        text = [body["text"]] if "text" in body else []
        self.acted.append((path.removeprefix("/a11y/"), element.name, *text))
        return 200, {"success": True, "error": None, "pattern_used": "invoke"}
