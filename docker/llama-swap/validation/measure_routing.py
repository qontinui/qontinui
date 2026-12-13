"""Measure the llama-swap behaviour the image facade relies on, against a scratch instance.

Plan 2026-12-07-spaceship-llama-swap-serves-a-vllm-with-sixty-advisories, Phase 4. Run it on
the host against a scratch container serving validation/routing-scratch.yaml (stub_upstream.py
behind every model) on http://127.0.0.1:18100.

Gated checks (each PASS or FAIL; the run PASSes only when every one does):
  R-route         a JSON generation for stub-a reaches stub-a; a multipart edit with
                  model=stub-b reaches stub-b with every file's sha256 intact
  passthrough     GET and POST on /upstream/stub-a/echo/x reach /echo/x
  R-swap-hold     a 60 s request held on stub-a completes, whole, while a stub-b request
                  sent at t=10 s waits for it and completes after it
  R-swap-hold-generations
                  the same, held on the facade's own route (/v1/images/generations)
  R-swap-sse      the same with a 30 s server-sent-event stream: every event arrives
  metadata        /v1/models serves stub-a's data[].meta.llamaswap.qontinui_capability
  health-progress the first request to stub-d (503 with progress for 20 s, on every route)
                  is served, and no sooner than the load ends
  config-parse    (--expect-ids-from) /v1/models lists exactly the ids the file's models: name

Recorded only: llama-swap's own 429 on concurrencyLimit, whether two concurrent requests to a
cold model reach the upstream together or one after the other, and the multipart field order and the
files' content types as the upstream received them.

--control unload sends GET /unload while the held request is in flight. That must make
R-swap FAIL, or the check cannot fail and proves nothing: a control run prints CONTROL
EFFECTIVE and exits 0 only when an R-swap check FAILed, and exits 1 otherwise.

A check that raises is recorded as that check's FAIL; the report is always written.
Standard library only, except PyYAML for --expect-ids-from. Exit 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

HOLD_SECS = 60
SSE_SECS = 30
SWAP_AT_SECS = 10
HOLD_PAD_BYTES = 65536  # stub_upstream.HOLD_PAD_BYTES
HEALTH_PROGRESS_SECS = 20  # routing-scratch.yaml's stub-d --health-progress-secs
CAPABILITY = "image_generation"


@dataclass
class Response:
    status: int
    headers: dict[str, str]
    body: bytes
    started: float
    finished: float
    error: str | None = None

    def json(self) -> Any:
        return json.loads(self.body)


@dataclass
class Check:
    name: str
    gated: bool
    result: str  # PASS | FAIL | RECORDED
    detail: dict[str, Any] = field(default_factory=dict)


class Client:
    def __init__(self, base_url: str, timeout: float = 300.0) -> None:
        url = urlsplit(base_url)
        if url.scheme != "http" or not url.hostname:
            raise ValueError(f"--base-url must be http://host:port, got {base_url!r}")
        self.host = url.hostname
        self.port = url.port or 80
        self.timeout = timeout
        self.t0 = time.monotonic()

    def now(self) -> float:
        return round(time.monotonic() - self.t0, 3)

    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        on_chunk: Callable[[bytes], None] | None = None,
    ) -> Response:
        started = self.now()
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            chunks: list[bytes] = []
            while True:
                chunk = resp.read1(65536) if on_chunk else resp.read()
                if not chunk:
                    break
                chunks.append(chunk)
                if on_chunk:
                    on_chunk(chunk)
                else:
                    break
            return Response(
                resp.status,
                {k.lower(): v for k, v in resp.getheaders()},
                b"".join(chunks),
                started,
                self.now(),
            )
        except (OSError, http.client.HTTPException) as exc:
            return Response(0, {}, b"", started, self.now(), error=f"{type(exc).__name__}: {exc}")
        finally:
            conn.close()

    def post_json(self, path: str, payload: dict[str, Any]) -> Response:
        return self.request(
            "POST", path, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"}
        )


def _json_or_none(resp: Response) -> dict[str, Any]:
    """The response body as a JSON object, or {} when it is not one."""
    try:
        value = json.loads(resp.body)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def multipart(
    fields: list[tuple[str, str]], files: list[tuple[str, str, str, bytes]]
) -> tuple[str, bytes]:
    """Encode fields then files, in order; returns (content type, body)."""
    boundary = "stubboundary" + hashlib.sha256(os.urandom(16)).hexdigest()[:16]
    out = bytearray()
    for name, value in fields:
        out += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        ).encode()
    for name, filename, ctype, data in files:
        out += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\nContent-Type: {ctype}\r\n\r\n'
        ).encode()
        out += data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return f"multipart/form-data; boundary={boundary}", bytes(out)


def _summary(resp: Response) -> dict[str, Any]:
    text = resp.body[:400].decode("utf-8", errors="replace")
    return {
        "status": resp.status,
        "error": resp.error,
        "started": resp.started,
        "finished": resp.finished,
        "content_type": resp.headers.get("content-type"),
        "body_len": len(resp.body),
        "body_head": text,
    }


def check_route(client: Client) -> tuple[Check, Check]:
    gen = client.post_json(
        "/v1/images/generations", {"model": "stub-a", "prompt": "a cat", "n": 1, "size": "64x64"}
    )
    files = [
        ("image", "image.png", "image/png", os.urandom(4096)),
        ("mask", "mask.png", "image/png", os.urandom(2048)),
    ]
    sent_fields = [("prompt", "edit it"), ("model", "stub-b"), ("n", "1")]
    ctype, body = multipart(sent_fields, files)
    edit = client.request("POST", "/v1/images/edits", body, {"Content-Type": ctype})
    detail: dict[str, Any] = {"generation": _summary(gen), "edit": _summary(edit)}
    ok = gen.status == 200 and edit.status == 200
    recorded: dict[str, Any] = {}
    if ok:
        g, e = gen.json(), edit.json()
        want = {f[0]: hashlib.sha256(f[3]).hexdigest() for f in files}
        got = {f["name"]: f["sha256"] for f in e["files"]}
        detail.update(generation_echo=g, edit_echo=e, files_sent_sha256=want)
        ok = (
            g["name"] == "stub-a"
            and g["model"] == "stub-a"
            and e["name"] == "stub-b"
            and e["model"] == "stub-b"
            and got == want
        )
        recorded = {
            "sent_order": [f[0] for f in sent_fields] + [f[0] for f in files],
            "received_order": e["fields"],
            "order_preserved": e["fields"] == [f[0] for f in sent_fields] + [f[0] for f in files],
            "received_content_types": {f["name"]: f["content_type"] for f in e["files"]},
        }
    return (
        Check("R-route", True, "PASS" if ok else "FAIL", detail),
        Check("multipart-shape", False, "RECORDED", recorded),
    )


def check_passthrough(client: Client) -> Check:
    get = client.request("GET", "/upstream/stub-a/echo/x?q=1")
    payload = b"passthrough-body"
    post = client.request(
        "POST", "/upstream/stub-a/echo/x", payload, {"Content-Type": "application/octet-stream"}
    )
    detail = {"get": _summary(get), "post": _summary(post)}
    ok = get.status == 200 and post.status == 200
    if ok:
        g, p = get.json(), post.json()
        ok = (
            g["name"] == "stub-a"
            and g["path"] == "/echo/x"
            and g["method"] == "GET"
            and p["path"] == "/echo/x"
            and p["method"] == "POST"
            and p["body_sha256"] == hashlib.sha256(payload).hexdigest()
        )
    return Check("passthrough", True, "PASS" if ok else "FAIL", detail)


def _swap_during(client: Client, held: Callable[[], Response], control: str) -> dict[str, Any]:
    """Run `held` on stub-a; at SWAP_AT_SECS send a stub-b request (after /unload in control)."""
    result: dict[str, Response] = {}
    thread = threading.Thread(target=lambda: result.__setitem__("a", held()), daemon=True)
    thread.start()
    time.sleep(SWAP_AT_SECS)
    unload = client.request("GET", "/unload") if control == "unload" else None
    b = client.post_json("/v1/images/generations", {"model": "stub-b", "prompt": "swap"})
    thread.join(timeout=HOLD_SECS * 4)
    a = result.get("a") or Response(0, {}, b"", 0, client.now(), error="held request hung")
    return {"a": a, "b": b, "unload": unload}


def check_swap_hold(client: Client, control: str, route: str = "upstream") -> Check:
    """R-swap for a held request: over /upstream (`route="upstream"`), or over the facade's own
    route, a JSON generation whose `hold_secs` makes the stub answer late (`"generations"`)."""
    # Load stub-a first, so the held request does not also measure a cold start.
    warm = client.request("GET", "/upstream/stub-a/echo/warm")
    if route == "generations":
        payload = {"model": "stub-a", "prompt": "held", "hold_secs": HOLD_SECS}

        def held() -> Response:
            return client.post_json("/v1/images/generations", payload)
    else:

        def held() -> Response:
            return client.request("GET", f"/upstream/stub-a/hold?secs={HOLD_SECS}")

    run = _swap_during(client, held, control)
    a, b = run["a"], run["b"]
    complete = False
    if a.status == 200:
        try:
            body = a.json()
            complete = body.get("name") == "stub-a" and len(body.get("pad", "")) == HOLD_PAD_BYTES
        except ValueError:
            complete = False
    b_ok = b.status == 200 and _json_or_none(b).get("name") == "stub-b"
    ok = complete and b_ok and b.finished >= a.finished
    detail = {
        "warm": _summary(warm),
        "a": {**_summary(a), "complete_body": complete},
        "b": _summary(b),
        "b_finished_after_a": b.finished >= a.finished,
    }
    if run["unload"] is not None:
        detail["unload"] = _summary(run["unload"])
    name = "R-swap-hold" if route == "upstream" else f"R-swap-hold-{route}"
    return Check(name, True, "PASS" if ok else "FAIL", detail)


def check_swap_sse(client: Client, control: str) -> Check:
    warm = client.request("GET", "/upstream/stub-a/echo/warm")
    events: list[str] = []
    buffer = bytearray()

    def on_chunk(chunk: bytes) -> None:
        buffer.extend(chunk)
        while b"\n\n" in buffer:
            raw, _, rest = bytes(buffer).partition(b"\n\n")
            buffer[:] = rest
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("data: "):
                events.append(line[6:])

    run = _swap_during(
        client,
        lambda: client.request("GET", f"/upstream/stub-a/sse?secs={SSE_SECS}", on_chunk=on_chunk),
        control,
    )
    a, b = run["a"], run["b"]
    want = [json.dumps({"name": "stub-a", "i": i}) for i in range(SSE_SECS)] + ["[DONE]"]
    every = events == want
    b_ok = b.status == 200 and _json_or_none(b).get("name") == "stub-b"
    ok = a.status == 200 and every and b_ok and b.finished >= a.finished
    detail = {
        "warm": _summary(warm),
        "a": {
            **_summary(a),
            "events_received": len(events),
            "events_expected": len(want),
            "every_event": every,
        },
        "b": _summary(b),
        "b_finished_after_a": b.finished >= a.finished,
    }
    if run["unload"] is not None:
        detail["unload"] = _summary(run["unload"])
    return Check("R-swap-sse", True, "PASS" if ok else "FAIL", detail)


def check_metadata(client: Client) -> Check:
    models = client.request("GET", "/v1/models")
    detail: dict[str, Any] = {"models": _summary(models)}
    value = None
    if models.status == 200:
        for entry in models.json().get("data", []):
            if entry.get("id") == "stub-a":
                meta = (entry.get("meta") or {}).get("llamaswap") or {}
                value = meta.get("qontinui_capability")
                detail["stub_a_entry"] = entry
    detail["meta.llamaswap.qontinui_capability"] = value
    return Check("metadata", True, "PASS" if value == CAPABILITY else "FAIL", detail)


def check_health_progress(client: Client) -> Check:
    """stub-d answers 503 on every route for HEALTH_PROGRESS_SECS, so a 200 that came back
    sooner, or a 503 that reached the client, means llama-swap forwarded before /health said
    ready. PASS needs the first request served, and no sooner than the load could end."""
    resp = client.post_json("/v1/images/generations", {"model": "stub-d", "prompt": "slow load"})
    load_secs = round(resp.finished - resp.started, 3)
    served = resp.status == 200 and _json_or_none(resp).get("name") == "stub-d"
    waited = load_secs >= HEALTH_PROGRESS_SECS - 1
    return Check(
        "health-progress",
        True,
        "PASS" if served and waited else "FAIL",
        {
            "first_request": _summary(resp),
            "load_secs": load_secs,
            "waited_for_health": waited,
            "health_progress_secs": HEALTH_PROGRESS_SECS,
        },
    )


def _concurrently(
    client: Client, path: str, count: int = 2, stagger: float = 0.5
) -> list[Response]:
    out: list[Response | None] = [None] * count
    threads = []
    for index in range(count):

        def run(i: int = index) -> None:
            out[i] = client.request("GET", path)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        threads.append(thread)
        time.sleep(stagger)
    for thread in threads:
        thread.join(timeout=120)
    return [r or Response(0, {}, b"", 0, client.now(), error="hung") for r in out]


def record_concurrency_limit(client: Client) -> Check:
    client.request("GET", "/upstream/stub-c/echo/warm")
    first, second = _concurrently(client, "/upstream/stub-c/hold?secs=5")
    return Check(
        "concurrency-limit-429",
        False,
        "RECORDED",
        {"first": _summary(first), "second": _summary(second)},
    )


def record_cold_concurrency(client: Client) -> Check:
    unload = client.request("GET", "/unload")
    first, second = _concurrently(client, "/upstream/stub-a/hold?secs=3", stagger=0.1)
    span = round(max(first.finished, second.finished) - min(first.started, second.started), 3)
    # Both requests hold 3 s. Together they span about 3 s; one after the other, about 6 s.
    served = "together" if span < 5.5 else "one-after-the-other"
    return Check(
        "cold-concurrency",
        False,
        "RECORDED",
        {
            "unload": _summary(unload),
            "first": _summary(first),
            "second": _summary(second),
            "span_secs": span,
            "served": served,
        },
    )


def expected_ids(path: Path) -> list[str]:
    import yaml  # host-side only; the stubs never import this module

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    return sorted(
        str(key)
        for key, entry in (config.get("models") or {}).items()
        if not (isinstance(entry, dict) and entry.get("unlisted"))
    )


def check_config_parse(client: Client, path: Path) -> Check:
    want = expected_ids(path)
    models = client.request("GET", "/v1/models")
    entries = _json_or_none(models).get("data", []) if models.status == 200 else []
    got = sorted(str(e["id"]) for e in entries if isinstance(e, dict) and e.get("id"))
    return Check(
        "config-parse",
        True,
        "PASS" if got == want else "FAIL",
        {
            "expected": want,
            "listed": got,
            "missing": sorted(set(want) - set(got)),
            "unexpected": sorted(set(got) - set(want)),
            "models": _summary(models),
        },
    )


def wait_ready(client: Client, timeout: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if client.request("GET", "/v1/models").status == 200:
            return True
        time.sleep(1)
    return False


def _held_request_cut(check: Check) -> bool:
    if not check.name.startswith("R-swap") or check.result != "FAIL":
        return False
    held = check.detail.get("a")
    if not isinstance(held, dict):
        return False  # a crash recorded by guarded() carries no held-request detail
    return held.get("complete_body") is False or held.get("every_event") is False


def run(args: argparse.Namespace) -> dict[str, Any]:
    client = Client(args.base_url)
    report: dict[str, Any] = {
        "label": args.label,
        "base_url": args.base_url,
        "control": args.control,
        "config_parse_only": args.config_parse_only,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not wait_ready(client):
        report.update(
            verdict="FAIL",
            checks=[asdict(Check("ready", True, "FAIL", {"error": "/v1/models never answered"}))],
        )
        return report
    checks: list[Check] = []

    def guarded(name: str, gated: bool, fn: Callable[[], Check | tuple[Check, ...]]) -> None:
        """Run one check; an exception is that check's FAIL, never the end of the report."""
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001 - a crashed check is a recorded FAIL
            checks.append(Check(name, gated, "FAIL", {"exception": f"{type(exc).__name__}: {exc}"}))
            return
        checks.extend(result if isinstance(result, tuple) else (result,))

    if args.expect_ids_from:
        guarded(
            "config-parse", True, lambda: check_config_parse(client, Path(args.expect_ids_from))
        )
    if not args.config_parse_only:
        guarded("R-route", True, lambda: check_route(client))
        guarded("passthrough", True, lambda: check_passthrough(client))
        guarded("metadata", True, lambda: check_metadata(client))
        guarded("R-swap-hold", True, lambda: check_swap_hold(client, args.control))
        guarded(
            "R-swap-hold-generations",
            True,
            lambda: check_swap_hold(client, args.control, route="generations"),
        )
        guarded("R-swap-sse", True, lambda: check_swap_sse(client, args.control))
        guarded("health-progress", True, lambda: check_health_progress(client))
        guarded("concurrency-limit-429", False, lambda: record_concurrency_limit(client))
        guarded("cold-concurrency", False, lambda: record_cold_concurrency(client))
    gated = [c for c in checks if c.gated]
    report["verdict"] = "PASS" if gated and all(c.result == "PASS" for c in gated) else "FAIL"
    if args.control != "none":
        # A control run exists to show R-swap CAN fail: it is effective only when it cut a held
        # request (an incomplete body, or a stream missing events) -- not when a check crashed
        # or only the swap's own request failed.
        report["control_effective"] = any(_held_request_cut(c) for c in checks)
    report["checks"] = [asdict(c) for c in checks]
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:18100")
    parser.add_argument("--out", required=True, help="where to write the JSON report")
    parser.add_argument(
        "--label", default="", help="free text recorded in the report (e.g. the binary)"
    )
    parser.add_argument("--control", choices=["none", "unload"], default="none")
    parser.add_argument(
        "--expect-ids-from", help="a llama-swap config whose models: keys must be listed"
    )
    parser.add_argument("--config-parse-only", action="store_true")
    args = parser.parse_args(argv)
    if args.config_parse_only and not args.expect_ids_from:
        parser.error("--config-parse-only needs --expect-ids-from")
    report = run(args)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for check in report["checks"]:
        print(f"{check['result']:8} {check['name']}")
    print(f"VERDICT {report['verdict']}")
    if "control_effective" in report:
        print(f"CONTROL {'EFFECTIVE' if report['control_effective'] else 'INEFFECTIVE'}")
        return 0 if report["control_effective"] else 1
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
