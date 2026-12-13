"""Tests for the llama-swap routing measurement under docker/llama-swap/validation.

Plan 2026-12-07-spaceship-llama-swap-serves-a-vllm-with-sixty-advisories, Phase 4. The stub
upstream and the measuring tool are scripts, loaded by path. Each test starts what it needs
on 127.0.0.1 with an ephemeral port: the stubs, and for the measuring tool a small in-process
gateway standing in for llama-swap, so each gated check is shown to PASS against a gateway
that behaves as the facade needs and to FAIL against one that does not.
"""

from __future__ import annotations

import ast
import hashlib
import http.client
import importlib.util
import json
import os
import re
import socket
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[2]
LLAMA_SWAP = REPO_ROOT / "docker" / "llama-swap"
VALIDATION = LLAMA_SWAP / "validation"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


STUB = _load("stub_upstream", VALIDATION / "stub_upstream.py")
MEASURE = _load("measure_routing", VALIDATION / "measure_routing.py")


def _serve(server: ThreadingHTTPServer) -> tuple[str, int]:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    return str(host), int(port)


@pytest.fixture
def stub() -> Iterator[tuple[str, int]]:
    server = STUB.build_server("127.0.0.1", 0, "stub-x")
    yield _serve(server)
    server.shutdown()


def _call(
    addr: tuple[str, int],
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(*addr, timeout=30)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# stub_upstream.py
# ---------------------------------------------------------------------------


def test_stub_upstream_echoes_multipart_fields_and_file_digests(stub: tuple[str, int]) -> None:
    image, mask = os.urandom(3000), os.urandom(1000)
    ctype, body = MEASURE.multipart(
        [("prompt", "edit"), ("model", "stub-x"), ("n", "2")],
        [("image", "a.png", "image/png", image), ("mask", "m.webp", "image/webp", mask)],
    )
    status, _, raw = _call(stub, "POST", "/v1/images/edits", body, {"Content-Type": ctype})
    echo = json.loads(raw)
    assert status == 200
    assert echo["name"] == "stub-x" and echo["model"] == "stub-x"
    assert echo["path"] == "/v1/images/edits"
    assert echo["fields"] == ["prompt", "model", "n", "image", "mask"]
    assert [
        (f["name"], f["filename"], f["content_type"], f["sha256"], f["size"]) for f in echo["files"]
    ] == [
        ("image", "a.png", "image/png", hashlib.sha256(image).hexdigest(), 3000),
        ("mask", "m.webp", "image/webp", hashlib.sha256(mask).hexdigest(), 1000),
    ]


def test_stub_upstream_echoes_a_json_generation_in_field_order(stub: tuple[str, int]) -> None:
    payload = {"size": "64x64", "model": "stub-x", "prompt": "p"}
    status, _, raw = _call(
        stub,
        "POST",
        "/v1/images/generations",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    assert status == 200
    assert json.loads(raw) == {
        "name": "stub-x",
        "path": "/v1/images/generations",
        "model": "stub-x",
        "fields": ["size", "model", "prompt"],
        "files": [],
    }


def test_stub_upstream_reports_health_progress_then_ready() -> None:
    server = STUB.build_server("127.0.0.1", 0, "stub-d", health_progress_secs=1.0)
    addr = _serve(server)
    try:
        status, _, raw = _call(addr, "GET", "/health")
        assert status == 503 and 0 <= json.loads(raw)["progress"] < 1
        time.sleep(1.1)
        status, _, raw = _call(addr, "GET", "/health")
        assert status == 200 and json.loads(raw)["name"] == "stub-d"
    finally:
        server.shutdown()


def test_stub_upstream_hold_sse_and_echo(stub: tuple[str, int]) -> None:
    started = time.monotonic()
    status, _, raw = _call(stub, "GET", "/hold?secs=0.3")
    assert status == 200 and time.monotonic() - started >= 0.3
    assert len(json.loads(raw)["pad"]) == STUB.HOLD_PAD_BYTES == MEASURE.HOLD_PAD_BYTES

    status, headers, raw = _call(stub, "GET", "/sse?secs=2")
    assert status == 200 and headers["content-type"] == "text/event-stream"
    assert raw.decode().split("\n\n")[:-1] == [
        'data: {"name": "stub-x", "i": 0}',
        'data: {"name": "stub-x", "i": 1}',
        "data: [DONE]",
    ]

    status, _, raw = _call(stub, "PUT", "/echo/a/b?x=1", b"payload")
    assert status == 200 and json.loads(raw) == {
        "name": "stub-x",
        "method": "PUT",
        "path": "/echo/a/b",
        "query": "x=1",
        "body_sha256": hashlib.sha256(b"payload").hexdigest(),
    }


def test_stub_upstream_needs_no_python_newer_than_310() -> None:
    """It runs under the llama-swap image's system python3, which is 3.10."""
    source = (VALIDATION / "stub_upstream.py").read_text(encoding="utf-8")
    ast.parse(source, "stub_upstream.py", feature_version=(3, 10))
    imports = set(re.findall(r"^(?:from|import) (\w+)", source, re.MULTILINE))
    assert imports <= {
        "__future__",
        "argparse",
        "email",
        "hashlib",
        "json",
        "time",
        "http",
        "typing",
        "urllib",
    }


def test_routing_scratch_config_runs_every_stub_with_the_checked_shapes() -> None:
    import yaml

    config = yaml.safe_load((VALIDATION / "routing-scratch.yaml").read_text(encoding="utf-8"))
    models = config["models"]
    assert sorted(models) == ["stub-a", "stub-b", "stub-c", "stub-d"]
    assert "groups" not in config
    for name, entry in models.items():
        assert entry["cmd"].startswith(
            f"python3 /stubs/stub_upstream.py --port ${{PORT}} --name {name}"
        )
        assert entry["proxy"] == "http://127.0.0.1:${PORT}"
        assert entry["checkEndpoint"] == "/health" and entry["ttl"] == 60
    assert models["stub-a"]["metadata"] == {"qontinui_capability": MEASURE.CAPABILITY}
    assert models["stub-c"]["concurrencyLimit"] == 1
    assert "--health-progress-secs 20" in models["stub-d"]["cmd"]


# ---------------------------------------------------------------------------
# measure_routing.py, against an in-process gateway
# ---------------------------------------------------------------------------


class _Gateway:
    """A llama-swap stand-in: routes by `model` (or /upstream/<model>/) to in-process stubs.

    `waits_for_in_flight=True` serialises every proxied request behind one lock, so a swap
    waits for an in-flight request, as R-swap requires; False forwards concurrently, so a
    second model's request overtakes the held one, as a swap that does not wait would let it.
    """

    def __init__(self, waits_for_in_flight: bool, metadata: dict[str, Any] | None) -> None:
        self.stubs = {
            name: STUB.build_server("127.0.0.1", 0, name) for name in ("stub-a", "stub-b")
        }
        self.ports = {name: _serve(server)[1] for name, server in self.stubs.items()}
        self.lock = threading.Lock() if waits_for_in_flight else None
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    data = [
                        {
                            "id": name,
                            "meta": {"llamaswap": metadata or {}} if name == "stub-a" else {},
                        }
                        for name in gateway.ports
                    ]
                    self._send(200, "application/json", json.dumps({"data": data}).encode())
                elif self.path == "/unload":
                    self._send(200, "text/plain", b"OK")
                else:
                    self._upstream("GET", b"")

            def do_POST(self) -> None:  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path.startswith("/upstream/"):
                    self._upstream("POST", body)
                    return
                ctype = self.headers.get("Content-Type", "")
                if ctype.startswith("multipart/"):
                    model = next(
                        p["value"]
                        for p in STUB.parse_multipart(ctype, body)
                        if p["name"] == "model"
                    )
                else:
                    model = json.loads(body)["model"]
                self._forward(model, "POST", self.path, body, ctype)

            def _upstream(self, method: str, body: bytes) -> None:
                _, _, model, rest = self.path.split("/", 3)
                self._forward(
                    model,
                    method,
                    "/" + rest,
                    body,
                    self.headers.get("Content-Type", "application/octet-stream"),
                )

            def _forward(self, model: str, method: str, path: str, body: bytes, ctype: str) -> None:
                if gateway.lock:
                    with gateway.lock:
                        # A margin, so the request that waited cannot overtake the one that
                        # held the lock on the way back to the client.
                        time.sleep(0.05)
                        self._relay(model, method, path, body, ctype)
                        self.connection.shutdown(socket.SHUT_WR)
                else:
                    self._relay(model, method, path, body, ctype)

            def _relay(self, model: str, method: str, path: str, body: bytes, ctype: str) -> None:
                conn = http.client.HTTPConnection("127.0.0.1", gateway.ports[model], timeout=120)
                conn.request(method, path, body=body or None, headers={"Content-Type": ctype})
                resp = conn.getresponse()
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.getheader("Content-Type", ""))
                self.end_headers()
                while chunk := resp.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
                conn.close()
                self.close_connection = True

            def _send(self, status: int, ctype: str, data: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.base_url = f"http://127.0.0.1:{_serve(self.server)[1]}"

    def close(self) -> None:
        self.server.shutdown()
        for server in self.stubs.values():
            server.shutdown()


@pytest.fixture
def fast_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MEASURE, "HOLD_SECS", 2)
    monkeypatch.setattr(MEASURE, "SSE_SECS", 2)
    monkeypatch.setattr(MEASURE, "SWAP_AT_SECS", 0.5)


@pytest.fixture
def gateway_factory() -> Iterator[Any]:
    made: list[_Gateway] = []

    def make(waits_for_in_flight: bool = True, metadata: dict[str, Any] | None = None) -> _Gateway:
        gw = _Gateway(
            waits_for_in_flight,
            metadata if metadata is not None else {"qontinui_capability": MEASURE.CAPABILITY},
        )
        made.append(gw)
        return gw

    yield make
    for gw in made:
        gw.close()


def test_route_passthrough_and_metadata_pass_through_a_routing_gateway(
    gateway_factory: Any,
) -> None:
    client = MEASURE.Client(gateway_factory().base_url)
    route, shape = MEASURE.check_route(client)
    assert route.result == "PASS", route.detail
    assert shape.detail["order_preserved"] is True
    assert shape.detail["received_content_types"] == {"image": "image/png", "mask": "image/png"}
    assert MEASURE.check_passthrough(client).result == "PASS"
    assert MEASURE.check_metadata(client).result == "PASS"


def test_metadata_fails_when_the_capability_is_not_served(gateway_factory: Any) -> None:
    client = MEASURE.Client(gateway_factory(metadata={}).base_url)
    check = MEASURE.check_metadata(client)
    assert check.result == "FAIL" and check.detail["meta.llamaswap.qontinui_capability"] is None


@pytest.mark.usefixtures("fast_swap")
def test_r_swap_passes_when_the_swap_waits_for_the_in_flight_request(gateway_factory: Any) -> None:
    client = MEASURE.Client(gateway_factory(waits_for_in_flight=True).base_url)
    hold = MEASURE.check_swap_hold(client, "none")
    sse = MEASURE.check_swap_sse(client, "none")
    assert hold.result == "PASS", hold.detail
    assert sse.result == "PASS", sse.detail
    assert sse.detail["a"]["events_received"] == 3


@pytest.mark.usefixtures("fast_swap")
def test_r_swap_fails_when_the_swap_does_not_wait(gateway_factory: Any) -> None:
    client = MEASURE.Client(gateway_factory(waits_for_in_flight=False).base_url)
    hold = MEASURE.check_swap_hold(client, "none")
    sse = MEASURE.check_swap_sse(client, "none")
    assert hold.result == "FAIL" and hold.detail["b_finished_after_a"] is False
    assert sse.result == "FAIL" and sse.detail["b_finished_after_a"] is False


def test_config_parse_follows_the_repository_config_not_a_literal(
    gateway_factory: Any, tmp_path: Path
) -> None:
    ids = MEASURE.expected_ids(LLAMA_SWAP / "config.yaml")
    assert ids and "qontinui-imagegen" in ids
    config = tmp_path / "config.yaml"
    config.write_text(
        "models:\n  stub-a: {cmd: x}\n  stub-b: {cmd: x}\n  hidden: {cmd: x, unlisted: true}\n",
        encoding="utf-8",
    )
    client = MEASURE.Client(gateway_factory().base_url)
    assert MEASURE.check_config_parse(client, config).result == "PASS"
    config.write_text("models:\n  stub-a: {cmd: x}\n  stub-z: {cmd: x}\n", encoding="utf-8")
    check = MEASURE.check_config_parse(client, config)
    assert check.result == "FAIL"
    assert check.detail["missing"] == ["stub-z"] and check.detail["unexpected"] == ["stub-b"]


def test_config_parse_only_needs_an_expected_config(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        MEASURE.main(["--out", str(tmp_path / "r.json"), "--config-parse-only"])
