"""A stand-in llama-swap upstream that echoes what reached it.

Plan 2026-12-07-spaceship-llama-swap-serves-a-vllm-with-sixty-advisories, Phase 4. llama-swap
starts one of these per model in validation/routing-scratch.yaml, inside the scratch
container, under the image's system python3. So: standard library only, and no syntax newer
than Python 3.10.

Routes:
  GET  /health                 200, or 503 {"progress": x} for --health-progress-secs after start
                               (every other route answers 503 "loading" for that window too)
  POST /v1/images/generations  JSON; echoes --name, the received model and its fields in order;
                               a `hold_secs` field answers that late, with /hold's padding
  POST /v1/images/edits        multipart; also echoes each file's content type and sha256
  GET  /hold?secs=N            answers after N seconds, with a body of known length
  GET  /sse?secs=N             one server-sent event a second, then `data: [DONE]`
  ANY  /echo/...               passthrough: echoes method, path and the body's sha256
"""

from __future__ import annotations

import argparse
import email.parser
import email.policy
import hashlib
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

# /hold's body carries this many padding bytes, so a client can tell a complete body from a
# cut one by length alone.
HOLD_PAD_BYTES = 65536


def parse_multipart(content_type: str, body: bytes) -> list[dict[str, Any]]:
    """Split a multipart/form-data body into its parts, in the order they were sent."""
    head = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(head + body)
    if not message.is_multipart():
        raise ValueError(f"not a multipart body: {content_type!r}")
    parts: list[dict[str, Any]] = []
    for part in message.iter_parts():
        decoded = part.get_payload(decode=True)
        payload = decoded if isinstance(decoded, bytes) else b""
        filename = part.get_filename()
        entry: dict[str, Any] = {"name": part.get_param("name", header="content-disposition")}
        if filename is None:
            entry["value"] = payload.decode("utf-8", errors="replace")
        else:
            entry["filename"] = filename
            entry["content_type"] = part.get_content_type()
            entry["sha256"] = hashlib.sha256(payload).hexdigest()
            entry["size"] = len(payload)
        parts.append(entry)
    return parts


def make_handler(name: str, health_progress_secs: float, started: float) -> type:
    class Handler(BaseHTTPRequestHandler):
        server_version = "stub-upstream"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
            return

        def _body(self) -> bytes:
            if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                out = bytearray()
                while True:
                    size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                    if size == 0:
                        while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                            pass  # trailers
                        return bytes(out)
                    out += self.rfile.read(size)
                    self.rfile.readline()  # the CRLF after each chunk
            length = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(length) if length else b""

        def _loading(self) -> float | None:
            """Progress while the simulated load runs, else None (ready)."""
            elapsed = time.monotonic() - started
            if elapsed < health_progress_secs:
                return round(elapsed / health_progress_secs, 3)
            return None

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _route(self, method: str) -> None:
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            progress = self._loading()
            if url.path != "/health" and progress is not None:
                # A request that reaches a still-loading upstream is refused, so a proxy that
                # forwards before /health turns 200 is caught, not served.
                self._body()
                self._json(503, {"name": name, "error": "loading", "progress": progress})
            elif url.path.startswith("/echo/") or url.path == "/echo":
                body = self._body()
                self._json(
                    200,
                    {
                        "name": name,
                        "method": method,
                        "path": url.path,
                        "query": url.query,
                        "body_sha256": hashlib.sha256(body).hexdigest(),
                    },
                )
            elif url.path == "/health" and method == "GET":
                if progress is not None:
                    self._json(503, {"progress": progress})
                else:
                    self._json(200, {"status": "ok", "name": name})
            elif url.path == "/v1/images/generations" and method == "POST":
                received = json.loads(self._body() or b"{}")
                # hold_secs: answer late, so a held request can travel the facade's own route.
                try:
                    hold = float(received.get("hold_secs") or 0)
                except (TypeError, ValueError):
                    self._json(400, {"name": name, "error": "hold_secs must be a number"})
                    return
                time.sleep(hold)
                self._json(
                    200,
                    {
                        "name": name,
                        "path": url.path,
                        "model": received.get("model"),
                        "fields": list(received),
                        "files": [],
                        "pad": "x" * HOLD_PAD_BYTES if received.get("hold_secs") else "",
                    },
                )
            elif url.path == "/v1/images/edits" and method == "POST":
                parts = parse_multipart(self.headers.get("Content-Type", ""), self._body())
                model = next((p.get("value") for p in parts if p["name"] == "model"), None)
                self._json(
                    200,
                    {
                        "name": name,
                        "path": url.path,
                        "model": model,
                        "fields": [p["name"] for p in parts],
                        "files": [p for p in parts if "filename" in p],
                    },
                )
            elif url.path == "/hold" and method == "GET":
                secs = float(query.get("secs", ["0"])[0])
                time.sleep(secs)
                self._json(200, {"name": name, "held_secs": secs, "pad": "x" * HOLD_PAD_BYTES})
            elif url.path == "/sse" and method == "GET":
                secs = int(query.get("secs", ["0"])[0])
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for index in range(secs):
                    event = json.dumps({"name": name, "i": index})
                    self.wfile.write(f"data: {event}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(1)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True
            else:
                self._json(
                    404, {"name": name, "error": "no route", "method": method, "path": url.path}
                )

        def _serve(self, method: str) -> None:
            try:
                self._route(method)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # the client (or a proxy that cut it) went away mid-answer: nothing to send

        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            self._serve("GET")

        def do_POST(self) -> None:  # noqa: N802 - stdlib naming
            self._serve("POST")

        def do_PUT(self) -> None:  # noqa: N802 - stdlib naming
            self._serve("PUT")

        def do_DELETE(self) -> None:  # noqa: N802 - stdlib naming
            self._serve("DELETE")

    return Handler


def build_server(
    host: str, port: int, name: str, health_progress_secs: float = 0.0
) -> ThreadingHTTPServer:
    handler = make_handler(name, health_progress_secs, time.monotonic())
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--health-progress-secs", type=float, default=0.0)
    args = parser.parse_args(argv)
    build_server(args.host, args.port, args.name, args.health_progress_secs).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
