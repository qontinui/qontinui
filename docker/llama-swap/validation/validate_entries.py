"""A/B validation of a llama-swap image change, one model entry at a time.

`run` loads every entry that a side instance lists (--base-url, on 127.0.0.1 only) and records the
answers to the probes in probes.json. Every id named in `--only` or `--reload` must be one the
instance lists, and `--only` must leave at least one entry to probe; otherwise `run` exits 2 before
sending any probe, so a typo never produces a run that quietly judged less than it was asked to.
A `--reload` id that is also in `--skip`, lies outside `--only`, or has no probe in the probes file
would never be reloaded, so `run` exits 2 for it before any request, naming the id and the reason.
Before each probed entry `run` reads the side instance's /running: a loaded model there is exit 4
("side instance not idle", nothing sent, nothing unloaded), and an unreadable /running is exit 5.
A run records the sha256 of every image a probe case names (`images`), and `compare` exits 5 when
either run lacks that map or the two runs recorded different bytes under one image name.
`compare` judges one run against another. `smoke` sends one probe per entry (its first probe,
first case) to an instance that is already serving consumers, then unloads it: the unload is
instance-wide (see `_cmd_smoke`).

Malformed input never produces a traceback. A probes file that cannot be read or parsed, lacks
`images_dir`, has `kinds` or `entries` that is missing or not an object, has a kind or case missing
a field its request is built from, has a template with a placeholder the request does not supply
(each template is filled once per case at load), or names an image that does not exist or resolves
outside images_dir (`../x.png`, an absolute path; never read) is exit 2, before any request (`smoke`
loads it before contacting the instance), and so is a probe kind compare could not judge (the same
check compare applies to a run's recorded kinds, below). A run file whose records lack a field run
always writes is exit 5, and so is a run with no images map or a malformed one (separate messages),
a result whose answer is not text, a result naming a probe id or case the run's own probes do not
define, a recorded kind with no cases, an ocr_runner kind with no expected list, a ground_click kind
with no coord_scale key (null is allowed), a recorded grounding kind whose image_size is not two
numbers (or is absent beside a numeric coord_scale) or whose coord_scale is not positive, or any
other malformed field `compare` meets while judging; that catch-all cannot tell a malformed run from
a validator bug, so its message names the exception and says that if both run files look
well-formed, it is a validator defect.

Standard library only (Python 3.10 or later). Procedure: docker/llama-swap/README.md, "Validating
an image change (A/B on 127.0.0.1:8101)".
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

LOOPBACK_HOST = "127.0.0.1"
CHAT_PATH = "/v1/chat/completions"
REQUEST_TIMEOUT_S = 300
STATE_TIMEOUT_S = 10
LOAD_TIMEOUT_S = 960
LATENCY_LIMIT_S = 300.0

EXIT_OK = 0
EXIT_REFUSED = 2
EXIT_BLOCKED = 3
EXIT_BUSY = 4
EXIT_UNKNOWN = 5

# The worst verdict of an entry is the highest-ranked one among its probes.
RANK = {"FAIL": 5, "DIFF": 4, "LATENCY": 3, "UNTESTED": 2, "PASS": 1}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuses every redirect. Returning None makes urllib raise HTTPError with the 3xx status, so
    a Location is never requested: a POST body (images, prompts) never reaches another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


class Refusal(Exception):
    """A stop the procedure names: the exit code, and the reason printed to stderr."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# HTTP and instance state
# ---------------------------------------------------------------------------


def _http(
    method: str, url: str, body: dict[str, Any] | None, timeout: float
) -> tuple[int | None, str | None, str | None, float]:
    """Return (status, text, error, elapsed_s). A transport failure has no status.

    A truncated or malformed reply (http.client.HTTPException, e.g. IncompleteRead) is a transport
    failure too. The inner try reads an HTTP error's body inside the outer one, so a read that
    fails there is caught the same way.
    """
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    started = time.monotonic()
    try:
        try:
            with _OPENER.open(request, timeout=timeout) as response:
                status, text = response.status, response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            status, text = exc.code, exc.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
        return None, None, f"{type(exc).__name__}: {exc}", time.monotonic() - started
    return status, text, None, time.monotonic() - started


def _state(base: str) -> str:
    """idle, busy, or unknown. Only the exact shape {"running": []} is idle."""
    status, text, error, _ = _http("GET", f"{base}/running", None, STATE_TIMEOUT_S)
    if error is not None or status != 200 or text is None:
        return "unknown"
    try:
        parsed = json.loads(text)
    except ValueError:
        return "unknown"
    if not isinstance(parsed, dict) or set(parsed) != {"running"}:
        return "unknown"
    if not isinstance(parsed["running"], list):
        return "unknown"
    return "idle" if not parsed["running"] else "busy"


def _listed(base: str) -> list[str]:
    status, text, error, _ = _http("GET", f"{base}/v1/models", None, STATE_TIMEOUT_S)
    if error is not None or status != 200 or text is None:
        raise Refusal(EXIT_UNKNOWN, f"cannot read {base}/v1/models")
    try:
        return [str(item["id"]) for item in json.loads(text)["data"]]
    except (ValueError, KeyError, TypeError) as exc:
        raise Refusal(EXIT_UNKNOWN, f"{base}/v1/models is not a model list: {exc}") from exc


def _unload_and_confirm(base: str) -> None:
    """GET /unload has no model id, so it unloads EVERY model on this instance (README)."""
    _http("GET", f"{base}/unload", None, REQUEST_TIMEOUT_S)
    if _state(base) != "idle":
        raise Refusal(EXIT_UNKNOWN, f"{base} did not confirm idle after /unload")


def _require_idle_live(base: str, live: str) -> None:
    state = _state(live)
    if state == "idle":
        return
    if state == "busy":
        _http("GET", f"{base}/unload", None, REQUEST_TIMEOUT_S)
        raise Refusal(EXIT_BUSY, f"live instance {live} is busy; unloaded {base} and stopped")
    raise Refusal(EXIT_UNKNOWN, f"live instance {live} /running could not be read")


def _require_idle_side(base: str) -> None:
    """The side instance must hold no model before an entry is probed: a model another client
    loaded would share the GPU with the probe and skew its answer and timing. /running is the
    loaded set (/v1/models lists configured models, not loaded ones). Busy sends nothing and does
    not unload (the model is not this run's); unreadable is UNKNOWN."""
    state = _state(base)
    if state == "busy":
        raise Refusal(
            EXIT_BUSY, f"side instance not idle: {base}/running lists a loaded model; sent nothing"
        )
    if state == "unknown":
        raise Refusal(EXIT_UNKNOWN, f"side instance {base} /running could not be read")


def _check_loopback(flag: str, url: str) -> None:
    """Refuse any URL that is not http://127.0.0.1:<port>. Runs before any request.

    The scheme must be http exactly, the host the literal loopback address, and the port a number
    in range. A port outside 0-65535 makes urlsplit raise ValueError; that is a refused argument
    (exit 2), not a traceback.
    """
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise Refusal(
            EXIT_REFUSED, f"{flag} must be http://{LOOPBACK_HOST}:<port>, got {url}: {exc}"
        ) from exc
    if parts.scheme != "http" or parts.hostname != LOOPBACK_HOST or port is None:
        raise Refusal(EXIT_REFUSED, f"{flag} must be http://{LOOPBACK_HOST}:<port>, got {url}")


def _check_pair(base: str, live: str) -> None:
    _check_loopback("--base-url", base)
    _check_loopback("--live-url", live)
    if urlsplit(base).port == urlsplit(live).port:
        raise Refusal(EXIT_REFUSED, "--base-url and --live-url must use different ports")


# ---------------------------------------------------------------------------
# Probe requests
# ---------------------------------------------------------------------------


def _kind_of(kinds: dict[str, Any], probe_id: str) -> dict[str, Any]:
    """The definition of one probe id. An id probes.json does not define is a refused argument."""
    if probe_id not in kinds:
        raise Refusal(EXIT_REFUSED, f"probes.json names an unknown probe id: {probe_id}")
    return kinds[probe_id]


# The fields _request reads, per probe kind name: (kind fields, case fields). A probes file whose
# kind or case lacks one is refused at load, before any instance is contacted.
_KIND_FIELDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "ocr_runner": (("system", "user_text", "max_tokens"), ("image",)),
    "describe_runner": (("system", "user_text", "max_tokens"), ("image",)),
    "ground_click": (("template", "max_tokens"), ("image", "target")),
    "wsm_pair": (
        ("model", "system", "user_template", "goal_section", "max_tokens", "temperature"),
        ("intent", "pre", "post"),
    ),
    "gguf_chat": (("max_tokens",), ("prompt",)),
    "gguf_upstream": (("n_predict",), ("prompt",)),
}
_IMAGE_FIELDS = ("image", "pre", "post")


def _template_text(kind: dict[str, Any], case: dict[str, Any]) -> str | None:
    """A templated kind's prompt text for one case, formatted with exactly the keys it supplies.

    None for a kind with no template. _request sends this text, and _load_probes formats it once
    per case before any request, so a placeholder no key supplies is refused at load.
    """
    if kind["kind"] == "ground_click":
        return kind["template"].format(description=case["target"], target=case["target"])
    if kind["kind"] == "wsm_pair":
        return kind["user_template"].format(
            goal_section=kind["goal_section"], intent=case["intent"]
        )
    return None


def _bad_probes(path: Path, reason: str) -> Refusal:
    return Refusal(EXIT_REFUSED, f"probes file {path}: {reason}")


def _check_kind(path: Path, kind_id: str, kind: Any) -> None:
    """One probe kind must carry every field _request reads, and at least one well-formed case.

    It must also be judgeable: the fault _recorded_kind_fault would give the kind when `compare`
    reads it back from a run file refuses it here, so a run is never spent on probes compare would
    refuse with exit 5. One definition of judgeable serves both.
    """
    if not isinstance(kind, dict):
        raise _bad_probes(path, f"probe kind {kind_id} is not an object")
    name = kind.get("kind")
    if name not in _KIND_FIELDS:
        raise _bad_probes(path, f"probe kind {kind_id} names an unknown probe kind: {name!r}")
    cases = kind.get("cases")
    if not isinstance(cases, dict) or not cases:
        raise _bad_probes(path, f"probe kind {kind_id} has no cases; it must name one")
    kind_fields, case_fields = _KIND_FIELDS[name]
    missing = [field for field in kind_fields if field not in kind]
    if missing:
        raise _bad_probes(path, f"probe kind {kind_id} lacks {', '.join(missing)}")
    for case_id, case in cases.items():
        if not isinstance(case, dict):
            raise _bad_probes(path, f"case {kind_id}/{case_id} is not an object")
        missing = [field for field in case_fields if field not in case]
        if missing:
            raise _bad_probes(path, f"case {kind_id}/{case_id} lacks {', '.join(missing)}")
        for field in _IMAGE_FIELDS:
            if field in case and not isinstance(case[field], str):
                raise _bad_probes(path, f"case {kind_id}/{case_id} {field} is not a file name")
        try:
            _template_text(kind, case)
        except (KeyError, IndexError, ValueError, AttributeError, TypeError) as exc:
            raise _bad_probes(
                path,
                f"probe kind {kind_id} template cannot be filled for case {case_id}: "
                f"{type(exc).__name__}: {exc} (a placeholder the request does not supply)",
            ) from exc
    if kind.get("reply_form", "uitars15") != "uitars15":
        raise _bad_probes(
            path,
            f"probe kind {kind_id} names an unknown reply_form: {kind['reply_form']!r} "
            "(the only one is 'uitars15')",
        )
    fault = _recorded_kind_fault(kind_id, kind)
    if fault is not None:
        raise _bad_probes(path, f"{fault}, so compare could not judge a run of it")


def _load_probes(path: Path) -> tuple[dict[str, Any], dict[str, bytes], dict[str, str]]:
    """The probes document, the bytes of every image a case names, and the sha256 of those bytes.

    Checked before any instance is contacted. An unreadable or unparseable file, a schema the
    requests cannot be built from, or an image a case names that does not exist is a refused
    argument (exit 2), never a traceback mid-run. The digests cover exactly the files the cases
    name (`image`, `pre`, `post`), not the images directory, which holds unrelated files. Each
    image is read once, here: the requests send these same bytes, so the recorded digest is the
    digest of what was sent, whatever happens to the file afterwards.
    """
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _bad_probes(path, f"cannot be read as JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise _bad_probes(path, "is not a JSON object")
    if not isinstance(doc.get("images_dir"), str):
        raise _bad_probes(path, "images_dir is missing or not a path")
    kinds = doc.get("kinds")
    if not isinstance(kinds, dict):
        raise _bad_probes(path, "kinds is not an object of probe kinds")
    entries = doc.get("entries")
    if not isinstance(entries, dict) or not all(
        isinstance(ids, list) and all(isinstance(item, str) for item in ids)
        for ids in entries.values()
    ):
        raise _bad_probes(path, "entries is missing or not an object of probe id lists")
    # Checked here, before any instance is contacted: a run must not start on a probes file that
    # names a probe it cannot run, or a probe kind with no case to run it on.
    for kind_id, kind in kinds.items():
        _check_kind(path, kind_id, kind)
    for probe_ids in entries.values():
        for probe_id in probe_ids:
            _kind_of(kinds, probe_id)
    images_dir = (path.parent / doc["images_dir"]).resolve()
    image_bytes: dict[str, bytes] = {}
    for kind_id, kind in kinds.items():
        for case_id, case in kind["cases"].items():
            for field in _IMAGE_FIELDS:
                if field not in case or case[field] in image_bytes:
                    continue
                # Contained: a `../` name or an absolute path would read, hash and send a file
                # outside images_dir.
                target = (images_dir / case[field]).resolve()
                if not target.is_relative_to(images_dir):
                    raise _bad_probes(
                        path,
                        f"case {kind_id}/{case_id} {field} {case[field]} resolves outside "
                        f"images_dir {images_dir}",
                    )
                try:
                    data = target.read_bytes()
                except OSError as exc:
                    raise _bad_probes(
                        path,
                        f"case {kind_id}/{case_id} {field} {case[field]} is not a readable file "
                        f"in {images_dir}: {exc}",
                    ) from exc
                image_bytes[case[field]] = data
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(image_bytes.items())}
    return doc, image_bytes, digests


def _image_part(image_bytes: dict[str, bytes], name: str) -> dict[str, Any]:
    """The image as loaded and hashed by _load_probes; the file is never read again."""
    encoded = base64.b64encode(image_bytes[name]).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}


def _chat(
    model: str,
    system: str | None,
    parts: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": parts})
    return {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def _request(
    entry: str, kind: dict[str, Any], case: dict[str, Any], image_bytes: dict[str, bytes]
) -> tuple[str, dict[str, Any]]:
    """Return (path, body) for one case of one probe kind."""
    name = kind["kind"]
    if name in ("ocr_runner", "describe_runner"):
        parts = [
            {"type": "text", "text": kind["user_text"]},
            _image_part(image_bytes, case["image"]),
        ]
        body = _chat(entry, kind["system"], parts, kind["max_tokens"], 0.0)
        if "response_format" in kind:
            body["response_format"] = kind["response_format"]
        return CHAT_PATH, body
    if name == "ground_click":
        text = _template_text(kind, case)
        parts = [_image_part(image_bytes, case["image"]), {"type": "text", "text": text}]
        # A kind's `system`, when it has one, is sent as the system message; "" sends none.
        system = kind.get("system") or None
        return CHAT_PATH, _chat(entry, system, parts, kind["max_tokens"], 0.0)
    if name == "wsm_pair":
        text = _template_text(kind, case)
        parts = [
            {"type": "text", "text": text},
            _image_part(image_bytes, case["pre"]),
            _image_part(image_bytes, case["post"]),
        ]
        body = _chat(kind["model"], kind["system"], parts, kind["max_tokens"], kind["temperature"])
        return CHAT_PATH, body
    if name == "gguf_chat":
        parts = [{"type": "text", "text": case["prompt"]}]
        return CHAT_PATH, _chat(entry, None, parts, kind["max_tokens"], 0.0)
    if name == "gguf_upstream":
        # One path segment: an id holding "?" or "#" must not reach the route as a query or fragment.
        return f"/upstream/{quote(entry, safe='')}/completion", {
            "prompt": case["prompt"],
            "n_predict": kind["n_predict"],
        }
    raise Refusal(EXIT_REFUSED, f"probes.json names an unknown probe kind: {name}")


def _answer_of(kind_name: str, text: str) -> tuple[str | None, str | None]:
    """Return (answer, error). The answer is the assistant text, or the raw body for upstream."""
    if kind_name == "gguf_upstream":
        return text, None
    try:
        content = json.loads(text)["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None, "no choices[0].message.content"
    if not isinstance(content, str):
        return None, "choices[0].message.content is not a string"
    return content, None


def _probe(
    base: str,
    entry: str,
    probe_id: str,
    kind: dict[str, Any],
    case_id: str,
    case: dict[str, Any],
    image_bytes: dict[str, bytes],
    timeout: float,
) -> dict[str, Any]:
    path, body = _request(entry, kind, case, image_bytes)
    status, text, error, elapsed = _http("POST", f"{base}{path}", body, timeout)
    if error is not None and status is None:
        # No HTTP answer at all: the instance was not reached, so the run cannot be judged. This
        # is UNKNOWN (exit 5), not a probe that answered badly.
        raise Refusal(EXIT_UNKNOWN, f"{base}{path}: no HTTP answer ({error})")
    answer = None
    if error is None and status == 200 and text is not None:
        answer, error = _answer_of(kind["kind"], text)
    elif error is None:
        error = f"HTTP {status}"
    return {
        "probe": probe_id,
        "case": case_id,
        "http_status": status,
        "answer": answer,
        "error": error,
        "elapsed_s": round(elapsed, 3),
    }


def _first_case(kind: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    case_id = next(iter(kind["cases"]))
    return case_id, kind["cases"][case_id]


def _run_entry(
    base: str,
    entry: str,
    probe_ids: list[str],
    kinds: dict[str, Any],
    image_bytes: dict[str, bytes],
    load_timeout: float,
    reload_here: bool,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for probe_id in probe_ids:
        kind = _kind_of(kinds, probe_id)
        for case_id, case in kind["cases"].items():
            timeout = load_timeout if not results else REQUEST_TIMEOUT_S
            results.append(_probe(base, entry, probe_id, kind, case_id, case, image_bytes, timeout))
    _unload_and_confirm(base)
    reload_s = None
    reload_record = None
    if reload_here:
        first = probe_ids[0]
        first_kind = _kind_of(kinds, first)
        case_id, case = _first_case(first_kind)
        # The reload's answer is kept, not only its time: compare judges whether it answered.
        reload_record = _probe(
            base, entry, first, first_kind, case_id, case, image_bytes, load_timeout
        )
        reload_s = reload_record["elapsed_s"]
        _unload_and_confirm(base)
    return {
        "verdict": "PROBED",
        "probe_ids": probe_ids,
        "results": results,
        "first_load_s": results[0]["elapsed_s"],
        "reload_s": reload_s,
        "reload": reload_record,
    }


def _skipped() -> dict[str, Any]:
    return {
        "verdict": "SKIPPED",
        "probe_ids": [],
        "results": [],
        "first_load_s": None,
        "reload_s": None,
        "reload": None,
    }


def _split(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _check_reload_ids(
    reload_ids: set[str],
    skip: set[str],
    only: set[str] | None,
    probe_table: dict[str, list[str]],
) -> None:
    """Refuse (exit 2, before any request) a --reload id whose reload would never be made.

    A reload id that is also skipped, lies outside --only, or has no probe in probes.json would
    leave no reload record, and compare would judge first-load answers only.
    """
    for reload_id in sorted(reload_ids):
        if reload_id in skip:
            reason = "is also in --skip, so it is never loaded"
        elif only is not None and reload_id not in only:
            reason = "is outside --only, so it is never loaded"
        elif not probe_table.get(reload_id):
            reason = "has no probe in the probes file, so there is nothing to reload with"
        else:
            continue
        raise Refusal(EXIT_REFUSED, f"--reload {reload_id} {reason}; its reload would be dropped")


def _cmd_run(args: argparse.Namespace) -> int:
    _check_pair(args.base_url, args.live_url)
    doc, image_bytes, images = _load_probes(args.probes)
    skip = set(_split(args.skip))
    only = set(_split(args.only)) if args.only else None
    reload_ids = set(_split(args.reload))
    _check_reload_ids(reload_ids, skip, only, doc["entries"])
    listed = _listed(args.base_url)
    if not listed:
        raise Refusal(EXIT_UNKNOWN, f"{args.base_url}/v1/models lists no models; nothing to judge")
    # Every id a caller names must be one the instance lists, or that id's request is silently
    # never made: a typo'd --reload would leave no reload record, and compare would judge
    # first-load answers only. Checked before any probe is sent.
    unlisted = sorted((only or set()) - set(listed)) + sorted(reload_ids - set(listed))
    if unlisted:
        raise Refusal(
            EXIT_REFUSED,
            f"{args.base_url}/v1/models does not list {', '.join(unlisted)}; "
            "--only and --reload must name listed entries (a typo would run nothing)",
        )
    if only is not None and not any(e in only and e not in skip for e in listed):
        raise Refusal(
            EXIT_REFUSED, "--only leaves zero entries to probe (after --skip); nothing to run"
        )
    entries: dict[str, Any] = {}
    for entry in listed:
        if entry in skip or (only is not None and entry not in only):
            entries[entry] = _skipped()
            continue
        _require_idle_live(args.base_url, args.live_url)
        probe_ids = doc["entries"].get(entry, [])
        if not probe_ids:
            entries[entry] = {
                "verdict": "UNTESTED",
                "probe_ids": [],
                "results": [],
                "first_load_s": None,
                "reload_s": None,
                "reload": None,
            }
            continue
        _require_idle_side(args.base_url)
        entries[entry] = _run_entry(
            args.base_url,
            entry,
            probe_ids,
            doc["kinds"],
            image_bytes,
            args.load_timeout,
            entry in reload_ids,
        )
        print(
            f"{entry}: {len(entries[entry]['results'])} results, first load {entries[entry]['first_load_s']}s"
        )
    out = {
        "label": args.label,
        "base_url": args.base_url,
        "live_url": args.live_url,
        "probes": doc,
        # The bytes each case sent: compare refuses two runs whose shared images differ.
        "images": images,
        "listed": listed,
        "skip_absent": sorted(skip - set(listed)),
        "entries": entries,
    }
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return EXIT_OK


def _smoke_idle(base: str) -> None:
    """Smoke sends nothing to an instance that is busy or unreadable, and never unloads it."""
    state = _state(base)
    if state == "busy":
        raise Refusal(EXIT_BUSY, f"{base} is not idle; smoke sent nothing")
    if state == "unknown":
        raise Refusal(EXIT_UNKNOWN, f"{base} /running could not be read")


def _cmd_smoke(args: argparse.Namespace) -> int:
    """Send one probe per named entry to a live instance, then unload it.

    The one request is the entry's first probe, first case, by design: smoke checks that a serving
    instance still answers, it does not judge the entry (that is `run` and `compare`).

    The unload after each entry is GET /unload, which is INSTANCE-WIDE: it unloads every model the
    live instance holds, not only the entry just probed. Smoke therefore starts only when /running
    is empty, and re-checks before each entry. That check is point-in-time, not a lock: a consumer
    that loads a model after the check is unloaded by the instance-wide unload that follows. Run
    smoke only against an instance that stays idle for the whole run.
    """
    _check_loopback("--base-url", args.base_url)
    entries = _split(args.entries)
    if not entries:
        raise Refusal(EXIT_REFUSED, f"--entries names no entry, got {args.entries!r}")
    # Loaded before the instance is contacted: a malformed probes file is exit 2 with no request.
    doc, image_bytes, _images = _load_probes(args.probes)
    _smoke_idle(args.base_url)
    failures: list[str] = []
    for entry in entries:
        # Re-checked before EACH entry: a consumer may have loaded a model since the last unload.
        _smoke_idle(args.base_url)
        probe_ids = doc["entries"].get(entry, [])
        if not probe_ids:
            print(f"{entry}: no probe")
            failures.append(f"{entry} has no probe")
            continue
        kind = _kind_of(doc["kinds"], probe_ids[0])
        case_id, case = _first_case(kind)
        # The unload runs even when the probe raises (a transport failure is UNKNOWN, exit 5):
        # the instance must not be left holding the model the probe loaded.
        try:
            result = _probe(
                args.base_url,
                entry,
                probe_ids[0],
                kind,
                case_id,
                case,
                image_bytes,
                args.load_timeout,
            )
            # A reply counts only when it meets what the probe's consumer accepts (_smoke_contract).
            # answered=<arm>: envelope | prose (describe_runner), contract (every other kind), or no.
            arm = _smoke_contract(kind, result) if _answered(result) else None
            print(
                f"{entry}  {probe_ids[0]}/{case_id}  HTTP {result['http_status']}  "
                f"{result['elapsed_s']}s  answered={arm or 'no'}  error={result['error']}"
            )
            if arm is None:
                reason = result["error"] or "reply does not meet the probe contract"
                failures.append(f"{entry}: {probe_ids[0]}/{case_id} did not answer ({reason})")
        finally:
            _unload_and_confirm(args.base_url)
    for failure in failures:
        print(f"smoke FAILED: {failure}", file=sys.stderr)
    return EXIT_BLOCKED if failures else EXIT_OK


# ---------------------------------------------------------------------------
# Judging (compare)
# ---------------------------------------------------------------------------


def _answered(rec: dict[str, Any] | None) -> bool:
    return (
        rec is not None
        and rec.get("error") is None
        and rec.get("http_status") == 200
        and rec.get("answer") is not None
    )


def _json_or_none(text: str) -> Any:
    stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(stripped)
    except ValueError:
        return None


def _ocr_texts(answer: str) -> list[str] | None:
    parsed = _json_or_none(answer)
    if not isinstance(parsed, list):
        return None
    return [
        item["text"]
        for item in parsed
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    ]


def _has_text(texts: list[str], expected: str) -> bool:
    return any(expected in text for text in texts)


def _is_envelope(answer: str) -> bool:
    parsed = _json_or_none(answer)
    return isinstance(parsed, dict) and {"description", "structured"} <= set(parsed)


def _wsm_status(answer: str) -> str | None:
    parsed = _json_or_none(answer)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("status"), str):
        return None
    return parsed["status"]


# The consumer of ground_click_vga is qontinui's VgaClient._parse_response (src/qontinui/vga/
# client.py), which find/backends/grounding_vlm_backend.py wraps; _point and _is_none mirror it.
_POINT = re.compile(r"<point>\s*([0-9.]+)\s+([0-9.]+)\s*</point>", re.IGNORECASE)
_NONE = re.compile(r"<none\s*/?>", re.IGNORECASE)
# The consumer of ground_click_uitars is qontinui's UI-TARS provider
# (src/qontinui/extraction/runtime/uitars/provider.py, UITARSProviderBase.parse_output), and
# _click_xy mirrors exactly the coordinates it yields. Change the two together; the library's
# tests/extraction/runtime/uitars/test_provider.py runs both over one corpus of replies.
# Line-anchored like _FIRST_ACTION below (provider.py _ACTION).
_ACTION = re.compile(r"^[ \t]*Action:\s*(\w+)\(([^)]*)\)", re.IGNORECASE | re.MULTILINE)
_BARE_CLICK = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)")
# UI-TARS-1.5's three documented click forms, matched as a whole action at the first
# line-anchored `Action:` (provider.py _UITARS15_CLICK), for a kind whose reply_form is uitars15.
_UITARS15_CLICK = re.compile(
    r"Action:\s*click\(\s*(?:"
    r"start_box\s*=\s*'\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*'"
    r"|start_box\s*=\s*'\s*<\|box_start\|>\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*<\|box_end\|>\s*'"
    r"|point\s*=\s*'\s*<point>\s*(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*</point>\s*'"
    r")\s*\)",
    re.IGNORECASE,
)
# An action is read only where a line starts with `Action:` (after optional spaces or tabs), as
# every recorded UI-TARS reply puts it. An "action:" anywhere else is prose and is skipped, even
# when a parenthesis follows: a Thought's "Transaction: approve(it)" or "next action: press(OK)".
# The cost: a reply that puts Action on the Thought's line ("Thought: x Action: click(1,2)") gives
# no action, and so does one whose Action line starts with anything but spaces or tabs (a BOM, a
# no-break space, "> ", "1. ") or that follows a line break with no LF in it, such as a bare CR.
# Group "a" is where `Action:` itself starts, which is where _UITARS15_CLICK matches.
_FIRST_ACTION = re.compile(r"^[ \t]*(?P<a>Action:)\s*\w+\(", re.IGNORECASE | re.MULTILINE)
_RESIZE_FACTOR = 28
_RESIZE_MIN_PIXELS = 100 * 28 * 28
_RESIZE_MAX_PIXELS = 16384 * 28 * 28
# Action types whose parameters parse_output reads a coordinate from, and how many it needs.
_ACTION_XY_PARAMS = {
    "click": 2,
    "double_click": 2,
    "right_click": 2,
    "hover": 2,
    "type": 3,
    "scroll": 4,
    "drag": 4,
}


def _is_none(answer: str) -> bool:
    """The consumer's explicit "not on screen" answer, which it checks before any point."""
    return _NONE.search(answer) is not None


def _point(answer: str) -> tuple[float, float] | None:
    """The 0-1000 point VgaClient._parse_response reads from a reply, or None when it reads none.

    None for a `<none/>` (the consumer reads that first), for no `<point>` tag, and for a tag whose
    numbers float() refuses. Like the consumer, a point whose larger coordinate is at most 1.0 is
    read as a 0-1 fraction and scaled to 0-1000 (qontinui-grounding-v5 answers that way).
    """
    if _is_none(answer):
        return None
    match = _POINT.search(answer)
    if match is None:
        return None
    try:
        x, y = float(match.group(1)), float(match.group(2))
    except ValueError:
        return None
    if max(abs(x), abs(y)) <= 1.0:
        x, y = x * 1000.0, y * 1000.0
    return x, y


def _smart_resize(width: int, height: int) -> tuple[int, int]:
    """(width, height) UI-TARS-1.5 sees a frame as: provider.py smart_resize, README_coordinates.md."""
    factor = _RESIZE_FACTOR
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > _RESIZE_MAX_PIXELS:
        beta = math.sqrt((height * width) / _RESIZE_MAX_PIXELS)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < _RESIZE_MIN_PIXELS:
        beta = math.sqrt(_RESIZE_MIN_PIXELS / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return w_bar, h_bar


def _click_xy(answer: str, kind: dict[str, Any]) -> tuple[float, float] | None:
    """The pixel coordinate parse_output takes from a UI-TARS reply, or None when it takes none.

    Only a line that starts with `Action:` (after optional spaces or tabs) is an action; an
    "action:" anywhere else is prose, as parse_output reads it.

    An `Action: <type>(...)` (the first one, as parse_output reads it) gives pixels: its first two
    parameters, each `int(float(p))` after stripping quotes, for the action types that carry a
    coordinate. A reply that is exactly a bare `(x, y)` is a 0-1000 normalized click, converted to
    pixels with the kind's image_size; a kind with no numeric coord_scale (one a run recorded
    before the bare form was read) takes no coordinate from it.

    For a kind whose reply_form is uitars15 (parse_output: settings naming a 1.5 model), the
    first `Action:` is read in UI-TARS-1.5's `click(start_box='(x,y)')` forms first: pixels of the
    frame after smart_resize, mapped back to the kind's image_size.
    """
    click15 = None
    first_action = _FIRST_ACTION.search(answer)
    if first_action is not None and kind.get("reply_form") == "uitars15":
        click15 = _UITARS15_CLICK.match(answer, first_action.start("a"))
    if click15 is not None:
        if "image_size" not in kind:
            return None
        width, height = kind["image_size"]
        resized_w, resized_h = _smart_resize(width, height)
        x_raw, y_raw = [g for g in click15.groups() if g is not None]
        try:
            return (
                float(int(float(x_raw) / resized_w * width)),
                float(int(float(y_raw) / resized_h * height)),
            )
        except OverflowError:
            return None
    action = _ACTION.search(answer)
    if action is not None:
        needed = _ACTION_XY_PARAMS.get(action.group(1).lower())
        params = [p.strip().strip("'\"") for p in action.group(2).split(",") if p.strip()]
        if needed is None or len(params) < needed:
            return None
        try:
            return float(int(float(params[0]))), float(int(float(params[1])))
        except (ValueError, OverflowError):
            return None
    bare = _BARE_CLICK.fullmatch(answer.strip())
    scale = kind.get("coord_scale")
    if bare is None or scale is None:
        return None
    width, height = kind["image_size"]
    try:
        return (
            float(int(float(bare.group(1)) * width / scale)),
            float(int(float(bare.group(2)) * height / scale)),
        )
    except OverflowError:
        # A number too large for a float is no coordinate, as parse_output reads it.
        return None


def _in_box(box: list[int], x: float, y: float) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= x <= x1 and y0 <= y <= y1


def _ground_xy(kind: dict[str, Any], answer: str) -> tuple[float, float] | None:
    """The coordinate a grounding answer gives, as its consumer reads it, before any box scaling.

    UI-TARS: the pixels _click_xy yields. VGA: the 0-1000 point _point yields, on coord_scale.
    """
    if _is_uitars(kind):
        return _click_xy(answer, kind)
    return _point(answer)


def _hit(kind: dict[str, Any], box: list[int], answer: str) -> bool:
    xy = _ground_xy(kind, answer)
    if xy is None:
        return False
    if _is_uitars(kind):
        return _in_box(box, *xy)
    width, height = kind["image_size"]
    scale = kind["coord_scale"]
    return _in_box(box, xy[0] * width / scale, xy[1] * height / scale)


def _within_parity(old_xy: tuple[float, float], new_xy: tuple[float, float]) -> bool:
    """Two coordinates agree within the grounding parity tolerance (16, or 2% of OLD's value)."""
    return all(abs(n - o) <= max(16.0, 0.02 * abs(o)) for n, o in zip(new_xy, old_xy, strict=True))


def _ocr_unmatched(kind: dict[str, Any], old: dict[str, Any]) -> list[str] | None:
    """The probe's expected strings that OLD's answer does not contain; None when it is not a list."""
    old_texts = _ocr_texts(old["answer"])
    if old_texts is None:
        return None
    return [text for text in kind["expected"] if not _has_text(old_texts, text)]


def _judge_ocr(kind: dict[str, Any], old: dict[str, Any], new: dict[str, Any]) -> str:
    """PASS needs OLD to have found every expected string, and NEW to still contain every one.

    A PASS that rests on a strict subset of the expected strings would be a pass on one string, so
    any expected string OLD did not find makes the case UNTESTED (_judge_both names the strings).
    With none found, nothing was tested either. A probe with no expected strings is UNTESTED.
    """
    unmatched = _ocr_unmatched(kind, old)
    if not kind["expected"] or unmatched is None or unmatched:
        return "UNTESTED"
    new_texts = _ocr_texts(new["answer"])
    if new_texts is None:
        return "FAIL"
    lost = [text for text in kind["expected"] if not _has_text(new_texts, text)]
    return "FAIL" if lost else "PASS"


def _describe_unmatched(kind: dict[str, Any], answer: str) -> list[str] | None:
    """The probe's expected strings the runner's caption of this reply lacks (case-insensitive).

    None when the runner would caption nothing (an empty caption is no answer at all).
    """
    caption, _arm = _describe_caption(answer)
    if not caption:
        return None
    folded = caption.casefold()
    return [text for text in kind["expected"] if text.casefold() not in folded]


def _judge_describe(kind: dict[str, Any], old: dict[str, Any], new: dict[str, Any]) -> str:
    """The caption the runner extracts (envelope or prose, as smoke reads it) is what is judged.

    Like OCR: PASS needs OLD's caption to contain every expected string and NEW's to still contain
    every one. Any expected string OLD's caption lacks makes the case UNTESTED (_judge_both names
    the strings), and so does a probe with no expected strings. A kind recorded before describe
    carried `expected` keeps the older rule: an envelope OLD must stay an envelope.
    """
    if "expected" not in kind:
        if _is_envelope(old["answer"]):
            return "PASS" if _is_envelope(new["answer"]) else "FAIL"
        return "UNTESTED"
    unmatched = _describe_unmatched(kind, old["answer"])
    if not kind["expected"] or unmatched is None or unmatched:
        return "UNTESTED"
    lost = _describe_unmatched(kind, new["answer"])
    return "FAIL" if lost is None or lost else "PASS"


def _is_uitars(kind: dict[str, Any]) -> bool:
    """A UI-TARS grounding kind. A run recorded before `request` mattered is told by its null scale."""
    return kind.get("request") == "uitars" or kind["coord_scale"] is None


def _parity_only(kind: dict[str, Any], old: dict[str, Any], new: dict[str, Any]) -> bool:
    """Whether _judge_ground decided this case by parity alone: both points parse, neither hits."""
    if kind["kind"] != "ground_click" or not (_answered(old) and _answered(new)):
        return False
    box = kind["cases"].get(old["case"], {}).get("box")
    old_xy, new_xy = _ground_xy(kind, old["answer"]), _ground_xy(kind, new["answer"])
    if old_xy is None or new_xy is None:
        return False
    return box is None or not (_hit(kind, box, old["answer"]) or _hit(kind, box, new["answer"]))


def _judge_ground(kind: dict[str, Any], old: dict[str, Any], new: dict[str, Any]) -> str:
    """A box hit when the case has a box; parity between the two points when neither hits it.

    An OLD that breaks the contract is no baseline (UNTESTED); a NEW that breaks it is FAIL. A hit
    OLD that NEW misses is FAIL. When neither side hits the box (or the case has no box, as a
    UI-TARS kind recorded before boxes did) and both sides give a point, the points are compared
    with the parity tolerance: PASS within it, DIFF otherwise. The point compared is what the
    consumer reads: pixels for UI-TARS (_click_xy), the 0-1000 point for VGA (_point). With no
    point on one side (a `<none/>`) and no hit, nothing was measured: UNTESTED.
    """
    if not _contract(kind, old):
        return "UNTESTED"
    if not _contract(kind, new):
        return "FAIL"
    box = kind["cases"][old["case"]].get("box")
    old_hit = box is not None and _hit(kind, box, old["answer"])
    new_hit = box is not None and _hit(kind, box, new["answer"])
    if old_hit or new_hit:
        return "FAIL" if old_hit and not new_hit else "PASS"
    old_xy, new_xy = _ground_xy(kind, old["answer"]), _ground_xy(kind, new["answer"])
    if old_xy is None or new_xy is None:
        return "UNTESTED"
    return "PASS" if _within_parity(old_xy, new_xy) else "DIFF"


def _judge_wsm(old: dict[str, Any], new: dict[str, Any]) -> str:
    old_status = _wsm_status(old["answer"])
    if old_status is None:
        return "UNTESTED"
    new_status = _wsm_status(new["answer"])
    if new_status is None:
        return "FAIL"
    return "PASS" if old_status == new_status else "DIFF"


# Rust's str::trim strips Unicode White_Space only; Python's str.strip also strips U+001C-U+001F.
_RUST_WHITESPACE = (
    "\t\n\x0b\x0c\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
    "\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)
# serde_json's default recursion limit counts down from 128 and errors on reaching 0, so 127 levels
# parse and 128 do not (measured on serde_json 1.0.157, the runner's pin).
_SERDE_MAX_DEPTH = 127


def _trim(text: str) -> str:
    """Rust's str::trim."""
    return text.strip(_RUST_WHITESPACE)


def _strip_fence(text: str) -> str:
    """The runner's strip_fence (vision_ai.rs): trim, drop one leading ```json or ```, one trailing ```."""
    body = _trim(text)
    if body.startswith("```json"):
        body = body[len("```json") :]
    elif body.startswith("```"):
        body = body[len("```") :]
    if body.endswith("```"):
        body = body[: -len("```")]
    return _trim(body)


def _refuse_constant(name: str) -> Any:
    # serde_json refuses NaN / Infinity, so the runner reads such a reply as not JSON.
    raise ValueError(f"not JSON: {name}")


def _finite_float(text: str) -> float:
    # serde_json refuses a number that overflows to infinity (NumberOutOfRange).
    value = float(text)
    if math.isinf(value):
        raise ValueError(f"not JSON: number out of range {text}")
    return value


def _finite_int(text: str) -> int:
    # serde_json refuses an integer literal too large for f64 as well (NumberOutOfRange).
    _finite_float(text)
    return int(text)


def _depth(value: Any) -> int:
    """Nesting depth of arrays and objects, iteratively (a deep document must not recurse here)."""
    deepest, stack = 0, [(value, 1)]
    while stack:
        node, level = stack.pop()
        if isinstance(node, dict):
            deepest = max(deepest, level)
            stack.extend((child, level + 1) for child in node.values())
        elif isinstance(node, list):
            deepest = max(deepest, level)
            stack.extend((child, level + 1) for child in node)
    return deepest


_NOT_JSON = object()


def _strict_json(text: str) -> Any:
    """json.loads where serde_json would also succeed, else _NOT_JSON."""
    try:
        value = json.loads(
            text,
            parse_constant=_refuse_constant,
            parse_float=_finite_float,
            parse_int=_finite_int,
        )
    except (ValueError, RecursionError):
        return _NOT_JSON
    return _NOT_JSON if _depth(value) > _SERDE_MAX_DEPTH else value


def _describe_caption(answer: str) -> tuple[str, str]:
    """(caption, arm) as the runner's classify_vlm_reply (vision_ai.rs) would read this reply.

    The runner answers a describe with this caption, and an empty one as
    unknown{model_reply_unparseable}, so a reply is answered exactly when the caption is non-empty.
    `arm` is `envelope` for an object OFFERING a twin: a string `description` and a non-null
    `structured`. The runner's strict serde check of `structured` (enums, unknown keys) is not
    repeated, so `envelope` does not mean the twin is valid; that check changes the twin, never the
    caption. Everything else is `prose`.
    """
    value = _strict_json(_strip_fence(answer))
    if value is _NOT_JSON:
        # Not JSON, including an envelope truncated by max_tokens: the runner keeps the raw text.
        return _trim(answer), "prose"
    if isinstance(value, str):
        return _trim(value), "prose"
    if not isinstance(value, dict):
        # null, a boolean, a number or an array: no caption at all.
        return "", "prose"
    description = value.get("description")
    if isinstance(description, str):
        structured = value.get("structured") is not None
        return _trim(description), "envelope" if structured else "prose"
    return _trim(answer), "prose"


def _smoke_contract(kind: dict[str, Any], rec: dict[str, Any]) -> str | None:
    """The arm an answered record is accepted on by smoke, or None when it is not accepted.

    Smoke judges what the consumer judges. For describe_runner that is the runner's own
    classify_vlm_reply: the grounding fine-tunes never close their envelope inside the probe's
    max_tokens, and the runner still captions them. Smoke accepts any caption; run/compare judge
    the same caption against the probe's expected strings (_judge_describe). Every other kind
    keeps _contract.
    """
    if kind["kind"] == "describe_runner":
        caption, arm = _describe_caption(rec["answer"])
        return arm if caption else None
    return "contract" if _contract(kind, rec) else None


def _contract(kind: dict[str, Any], rec: dict[str, Any]) -> bool:
    """Whether one answered record meets the probe's own contract, with no baseline."""
    name = kind["kind"]
    answer = rec["answer"]
    if name == "ocr_runner":
        return _ocr_texts(answer) is not None
    if name == "describe_runner":
        if "expected" not in kind:
            # A kind recorded before describe carried `expected` keeps its strict envelope.
            return _is_envelope(answer)
        return _describe_unmatched(kind, answer) == []
    if name == "ground_click":
        if _is_uitars(kind):
            return _click_xy(answer, kind) is not None
        return _point(answer) is not None or _is_none(answer)
    if name == "wsm_pair":
        return _wsm_status(answer) is not None
    if name == "gguf_upstream":
        parsed = _json_or_none(answer)
        if not isinstance(parsed, dict):
            return False
        # A non-empty string: {"content": ""} or a non-string content is no completion at all.
        content = parsed.get("content")
        return isinstance(content, str) and content.strip() != ""
    # The word OK, exactly: "BOOK" and "OK, I cannot" are not the reply the probe asks for.
    return answer.strip().rstrip(".!").strip() == "OK"


def _judge_gguf(kind: dict[str, Any], old: dict[str, Any], new: dict[str, Any]) -> str:
    if not _contract(kind, old):
        return "UNTESTED"
    return "PASS" if _contract(kind, new) else "FAIL"


def _judge_across_definitions(
    old_kind: dict[str, Any], new_kind: dict[str, Any], old: dict[str, Any], new: dict[str, Any]
) -> str:
    """The verdict when OLD and NEW ran one probe id under two different definitions.

    Each side is checked against its own definition's contract. The answers are not compared with
    each other: the definitions ask different things, and a comparison would judge NEW under OLD's
    definition, or the reverse. So the result is UNTESTED when both sides meet their own contract,
    which blocks unless the entry is adjudicated.
    """
    if not _answered(old):
        return "UNTESTED"
    if not _answered(new):
        return "FAIL"
    if not _contract(old_kind, old):
        return "UNTESTED"
    return "UNTESTED" if _contract(new_kind, new) else "FAIL"


def judge_case(
    kind: dict[str, Any],
    old: dict[str, Any] | None,
    new: dict[str, Any] | None,
    new_kind: dict[str, Any] | None = None,
) -> str:
    """Verdict for one probe case: PASS, DIFF, FAIL or UNTESTED. UNTESTED is never PASS.

    `kind` is the OLD side's definition; `new_kind` is the NEW side's, and defaults to `kind`.
    """
    if new_kind is not None and new_kind != kind:
        return _judge_across_definitions(kind, new_kind, old or {}, new or {})
    if not _answered(old):
        return "UNTESTED"
    if not _answered(new):
        return "FAIL"
    name = kind["kind"]
    if name == "ocr_runner":
        return _judge_ocr(kind, old, new)
    if name == "describe_runner":
        return _judge_describe(kind, old, new)
    if name == "ground_click":
        return _judge_ground(kind, old, new)
    if name == "wsm_pair":
        return _judge_wsm(old, new)
    return _judge_gguf(kind, old, new)


def _index(results: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """One record per (probe, case). A run with a repeated key is refused before it gets here."""
    return {(rec["probe"], rec["case"]): rec for rec in results}


def _worst(verdicts: list[str]) -> str:
    return max(verdicts, key=RANK.__getitem__) if verdicts else "UNTESTED"


def _judge_both(
    old_entry: dict[str, Any],
    new_entry: dict[str, Any],
    old_kinds: dict[str, Any],
    new_kinds: dict[str, Any],
) -> tuple[str, str]:
    old_index, new_index = _index(old_entry["results"]), _index(new_entry["results"])
    keys = list(dict.fromkeys([*old_index, *new_index]))
    notes: list[str] = []
    verdicts: list[str] = []
    for key in keys:
        probe_id = key[0]
        # Each side is judged under the definition its own run recorded, never the other's.
        old_kind = old_kinds.get(probe_id, new_kinds.get(probe_id))
        new_kind = new_kinds.get(probe_id, old_kinds.get(probe_id))
        old_rec = old_index.get(key)
        verdict = judge_case(old_kind, old_rec, new_index.get(key), new_kind)
        verdicts.append(verdict)
        new_rec = new_index.get(key)
        parity_only = (
            verdict in ("PASS", "DIFF")
            and old_kind == new_kind
            and old_rec is not None
            and new_rec is not None
            and _parity_only(old_kind, old_rec, new_rec)
        )
        if verdict != "PASS" or parity_only:
            note = f"{key[0]}/{key[1]}={verdict}"
            # A grounding verdict by parity alone says so: neither side placed the element.
            if parity_only:
                note += " (parity only: OLD misses the box)"
            # An UNTESTED names the expected strings OLD did not find, so the operator sees why.
            if verdict == "UNTESTED" and _answered(old_rec):
                missed: list[str] = []
                if old_kind["kind"] == "ocr_runner":
                    missed = _ocr_unmatched(old_kind, old_rec) or []
                elif old_kind["kind"] == "describe_runner" and "expected" in old_kind:
                    missed = _describe_unmatched(old_kind, old_rec["answer"]) or []
                if missed:
                    note += f" (OLD did not find: {', '.join(missed)})"
            notes.append(note)
    if _reload_failed(new_entry):
        verdicts.append("FAIL")
        notes.append(f"reload did not answer (HTTP {new_entry['reload'].get('http_status')})")
    latency = _latency_note(new_entry, old_entry["reload_s"])
    if latency is not None:
        verdicts.append("LATENCY")
        notes.append(latency)
    return _worst(verdicts), "; ".join(notes)


def _latency_note(entry: dict[str, Any], old_reload: float | None) -> str | None:
    """The LATENCY note for NEW's answered reload, or None. The 300 s limit applies with or without
    an OLD measurement; where OLD has one, NEW must also be slower than it. A reload that did not
    answer is FAIL, never LATENCY, so it is not reported here."""
    new_reload = entry["reload_s"]
    if new_reload is None or new_reload <= LATENCY_LIMIT_S or not _answered(entry.get("reload")):
        return None
    if old_reload is not None and new_reload <= old_reload:
        return None
    against = "" if old_reload is None else f" and > OLD {old_reload}s"
    return f"reload {new_reload}s > {LATENCY_LIMIT_S:.0f}s{against}"


def _judge_new_only(entry: dict[str, Any], new_kinds: dict[str, Any]) -> tuple[str, str]:
    """An entry only NEW lists. It meets the same LATENCY rule as a paired entry: an answered
    reload over the limit blocks it. A contract failure stays NEW_FAIL, and its note also carries
    the latency, so an allowed NEW_FAIL does not hide a slow reload from the report."""
    if not entry["results"]:
        return "UNTESTED", "no probe"
    latency = _latency_note(entry, None)
    for rec in entry["results"]:
        kind = _kind_of(new_kinds, rec["probe"])
        if not _answered(rec) or not _contract(kind, rec):
            note = f"{rec['probe']}/{rec['case']} did not meet its contract"
            return "NEW_FAIL", note if latency is None else f"{note}; {latency}"
    if _reload_failed(entry):
        return "NEW_FAIL", "reload did not answer"
    if latency is not None:
        return "LATENCY", latency
    return "NEW_PASS", ""


def _reload_failed(entry: dict[str, Any]) -> bool:
    """A reload that was run and did not answer is a consumer-visible failure, whatever OLD did."""
    reload = entry.get("reload")
    return reload is not None and not _answered(reload)


def _answered_any(entry: dict[str, Any]) -> bool:
    return any(_answered(rec) for rec in entry["results"])


def _judge_entry(
    entry_id: str,
    old: dict[str, Any],
    new: dict[str, Any],
    expect_dropped: set[str],
) -> tuple[str, str]:
    in_old = entry_id in old["listed"]
    in_new = entry_id in new["listed"]
    if not in_old:
        return _judge_new_only(new["entries"][entry_id], new["probes"]["kinds"])
    old_entry = old["entries"][entry_id]
    if not in_new:
        if entry_id in expect_dropped:
            return "DROPPED", "expected to disappear"
        if _answered_any(old_entry):
            return "FAIL", "answered in OLD, absent from NEW"
        return "UNTESTED", "absent from NEW, never answered in OLD"
    new_entry = new["entries"][entry_id]
    if old_entry["verdict"] == "SKIPPED" or new_entry["verdict"] == "SKIPPED":
        return "UNTESTED", "skipped on one side"
    return _judge_both(old_entry, new_entry, old["probes"]["kinds"], new["probes"]["kinds"])


def compare_docs(
    old: dict[str, Any],
    new: dict[str, Any],
    expect_dropped: list[str] | tuple[str, ...] = (),
    allow_new_fail: list[str] | tuple[str, ...] = (),
    adjudicated: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Judge every entry of two runs. Returns per-entry verdicts and the blocking ids."""
    if not old["listed"] or not new["listed"]:
        # A run that lists no model leaves nothing to judge against. Judging the other run alone
        # would be NEW_PASS with no baseline, so an empty side on either end is UNKNOWN.
        raise Refusal(EXIT_UNKNOWN, "one run lists no model, so there is nothing to judge")
    adjudicated = adjudicated or {}
    ids = list(dict.fromkeys([*old["listed"], *new["listed"]]))
    expected = set(expect_dropped)
    report: dict[str, Any] = {}
    blocking: list[str] = []
    for entry_id in ids:
        verdict, detail = _judge_entry(entry_id, old, new, expected)
        report[entry_id] = {
            "verdict": verdict,
            "detail": detail,
            "adjudicated": adjudicated.get(entry_id),
        }
        if verdict == "FAIL" or (verdict == "NEW_FAIL" and entry_id not in allow_new_fail):
            blocking.append(entry_id)
        elif verdict in ("DIFF", "LATENCY", "UNTESTED") and entry_id not in adjudicated:
            # UNTESTED blocks too: an entry nobody measured is not a pass. Accept it per entry
            # with --adjudicated ID=REASON, which is recorded beside the verdict.
            blocking.append(entry_id)
    return {
        "entries": report,
        "ignored_expect_dropped": sorted(expected - set(old["listed"])),
        "blocking": blocking,
    }


def _read_run(path: Path) -> dict[str, Any]:
    """One run document. An unreadable, unparseable or non-run file is UNKNOWN (exit 5)."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refusal(EXIT_UNKNOWN, f"cannot read run {path}: {exc}") from exc
    probes = doc.get("probes") if isinstance(doc, dict) else None
    if not (
        isinstance(probes, dict)
        and isinstance(probes.get("kinds"), dict)
        and all(key in doc for key in ("listed", "entries"))
    ):
        raise Refusal(EXIT_UNKNOWN, f"{path} is not a run document (probes, listed, entries)")
    if "images" not in doc:
        raise Refusal(
            EXIT_UNKNOWN,
            f"{path} records no images map (image name -> sha256), so the images it was run on "
            "are unknown",
        )
    images = doc["images"]
    if not isinstance(images, dict) or not all(
        isinstance(name, str) and isinstance(digest, str) for name, digest in images.items()
    ):
        raise Refusal(
            EXIT_UNKNOWN,
            f"{path}: images map is malformed; it must map each image name to a sha256 string",
        )
    _check_run_records(doc, path)
    return doc


def _differing_images(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Image names both runs recorded, with a different sha256 on each side."""
    old_images, new_images = old["images"], new["images"]
    return sorted(
        name for name in old_images if name in new_images and old_images[name] != new_images[name]
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_numbers(value: Any, count: int) -> bool:
    return isinstance(value, list) and len(value) == count and all(map(_is_number, value))


def _recorded_kind_fault(kind_id: str, kind: Any) -> str | None:
    """What is wrong with one probe kind a run recorded, among the fields judging reads, or None.

    Judging indexes `kind`; an OCR kind's `expected` strings (required, a list); a grounding kind's
    `coord_scale` (required; a positive number, since judging divides by it, or null), `image_size`
    (width, height; required when coord_scale is a number) and, when coord_scale is a number, each
    case's `box` (x0, y0, x1, y1). Each key judging indexes must be present, so a missing one is
    named here rather than reaching the catch-all. A field judging does not read is not checked.
    """
    if not isinstance(kind, dict) or not isinstance(kind.get("kind"), str):
        return f"probe kind {kind_id} has no kind name"
    if not isinstance(kind.get("cases"), dict):
        return f"probe kind {kind_id} cases is missing or not an object"
    if kind["kind"] == "ocr_runner" and "expected" not in kind:
        return f"probe kind {kind_id} expected is missing; an ocr_runner kind requires it"
    if "expected" in kind and not (
        isinstance(kind["expected"], list)
        and all(isinstance(text, str) for text in kind["expected"])
    ):
        return f"probe kind {kind_id} expected is not a list of strings"
    if kind["kind"] != "ground_click":
        return None
    if "coord_scale" not in kind:
        return f"probe kind {kind_id} coord_scale is missing; a ground_click kind requires it"
    scale = kind["coord_scale"]
    if scale is not None and not (_is_number(scale) and scale > 0):
        return f"probe kind {kind_id} coord_scale is not a positive number or null"
    if scale is not None and "image_size" not in kind:
        # A numeric coord_scale means judging scales the point by image_size.
        return f"probe kind {kind_id} image_size is missing; a numeric coord_scale requires it"
    if "image_size" in kind and not _is_numbers(kind["image_size"], 2):
        return f"probe kind {kind_id} image_size is not two numbers (width, height)"
    if scale is not None:
        if not all(
            isinstance(case, dict) and _is_numbers(case.get("box"), 4)
            for case in kind["cases"].values()
        ):
            return f"probe kind {kind_id} has a case whose box is not four numbers"
    return None


def _check_run_records(doc: dict[str, Any], path: Path) -> None:
    """Every listed id needs a record, and every record must be shaped as judging reads it."""
    for kind_id, kind in doc["probes"]["kinds"].items():
        fault = _recorded_kind_fault(kind_id, kind)
        if fault is not None:
            raise Refusal(EXIT_UNKNOWN, f"{path}: {fault}")
    listed, entries = doc["listed"], doc["entries"]
    if not isinstance(listed, list) or not all(isinstance(item, str) for item in listed):
        raise Refusal(EXIT_UNKNOWN, f"{path}: listed is not a list of entry ids")
    if not isinstance(entries, dict):
        raise Refusal(EXIT_UNKNOWN, f"{path}: entries is not a mapping of entry records")
    for entry_id in listed:
        record = entries.get(entry_id)
        if record is None:
            raise Refusal(EXIT_UNKNOWN, f"{path}: listed entry {entry_id!r} has no record")
        if not isinstance(record, dict) or not _is_run_record(record):
            raise Refusal(EXIT_UNKNOWN, f"{path}: entry {entry_id!r} is not a run record")
        # Each side is judged under its own recorded definitions, so a result naming a probe id
        # this run does not define cannot be judged: the run is malformed (exit 5), not an
        # unknown-probe argument (exit 2).
        recorded = [*record["results"], *([record["reload"]] if record["reload"] else [])]
        undefined = sorted(
            {rec["probe"] for rec in recorded if rec["probe"] not in doc["probes"]["kinds"]}
        )
        if undefined:
            raise Refusal(
                EXIT_UNKNOWN,
                f"{path}: entry {entry_id!r} has results for probe id(s) {', '.join(undefined)} "
                "that this run's probes do not define",
            )
        # Judging indexes a probe kind's cases by the result's case id (a grounding box, say).
        unknown_cases = sorted(
            {
                f"{rec['probe']}/{rec['case']}"
                for rec in recorded
                if rec["case"] not in doc["probes"]["kinds"][rec["probe"]]["cases"]
            }
        )
        if unknown_cases:
            raise Refusal(
                EXIT_UNKNOWN,
                f"{path}: entry {entry_id!r} has results for case(s) {', '.join(unknown_cases)} "
                "that this run's probes do not define",
            )
    # One record per (probe, case) in every entry: a repeated key would collapse last-one-wins and
    # hide an earlier failing record, so the run is refused as malformed.
    for entry_id, record in entries.items():
        if not isinstance(record, dict) or not isinstance(record.get("results"), list):
            continue
        keys = [
            (rec.get("probe"), rec.get("case"))
            for rec in record["results"]
            if isinstance(rec, dict)
        ]
        repeated = sorted({f"{key[0]}/{key[1]}" for key in keys if keys.count(key) > 1})
        if repeated:
            raise Refusal(
                EXIT_UNKNOWN,
                f"{path}: entry {entry_id!r} repeats probe/case {repeated}; a run holds one record "
                "per probe case, so this run is malformed",
            )


_RECORD_FIELDS = ("first_load_s", "reload_s", "reload")
_RESULT_FIELDS = ("http_status", "answer", "error", "elapsed_s")


def _is_result(rec: Any) -> bool:
    """One probe result as _probe writes it: probe and case ids, and every field judging reads,
    each of the type judging reads it as (answer and error are text or null)."""
    return (
        isinstance(rec, dict)
        and isinstance(rec.get("probe"), str)
        and isinstance(rec.get("case"), str)
        and all(field in rec for field in _RESULT_FIELDS)
        and (rec["answer"] is None or isinstance(rec["answer"], str))
        and (rec["error"] is None or isinstance(rec["error"], str))
        and (rec["http_status"] is None or _is_number(rec["http_status"]))
        and _is_number(rec["elapsed_s"])
    )


def _is_run_record(record: dict[str, Any]) -> bool:
    """An entry record as run writes it. A field run always writes (null included) is required,
    so a hand-edited or truncated record is refused (exit 5) instead of judged on a default."""
    results = record.get("results")
    reload = record.get("reload")
    return (
        isinstance(record.get("verdict"), str)
        and all(field in record for field in _RECORD_FIELDS)
        and (reload is None or _is_result(reload))
        and isinstance(results, list)
        and all(_is_result(rec) for rec in results)
    )


def _conflicting_probe_ids(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Probe ids that both runs define, under two different definitions."""
    old_kinds, new_kinds = old["probes"]["kinds"], new["probes"]["kinds"]
    return [pid for pid in old_kinds if pid in new_kinds and old_kinds[pid] != new_kinds[pid]]


def _cmd_compare(args: argparse.Namespace) -> int:
    old = _read_run(args.old)
    new = _read_run(args.new)
    adjudicated: dict[str, str] = {}
    for item in args.adjudicated:
        entry_id, sep, reason = item.partition("=")
        entry_id = entry_id.strip()
        if not sep or not entry_id or not reason.strip():
            raise Refusal(
                EXIT_REFUSED, f"--adjudicated needs ID=REASON with a reason, got {item!r}"
            )
        # Stored stripped, so "paddleocr =reason" matches the entry paddleocr.
        adjudicated[entry_id] = reason
    differing = _differing_images(old, new)
    if differing:
        # No override: answers to different image bytes are not comparable.
        raise Refusal(
            EXIT_UNKNOWN,
            f"OLD and NEW were run on different bytes for image(s) {', '.join(differing)}; "
            "the answers are not comparable",
        )
    conflicts = _conflicting_probe_ids(old, new)
    if conflicts and not args.allow_probe_mismatch:
        raise Refusal(
            EXIT_UNKNOWN,
            f"probe id(s) {', '.join(conflicts)} are defined differently in OLD and NEW; "
            "pass --allow-probe-mismatch to judge each side under its own definition",
        )
    mismatch = old["probes"] != new["probes"]
    if mismatch:
        print("WARNING: OLD and NEW were run with different probes.json", file=sys.stderr)
    try:
        report = compare_docs(
            old,
            new,
            expect_dropped=_split(args.expect_dropped),
            allow_new_fail=_split(args.allow_new_fail),
            adjudicated=adjudicated,
        )
    except (KeyError, TypeError, IndexError, AttributeError, ValueError, ArithmeticError) as exc:
        # Backstop: a shape _read_run does not check (a probe definition judging reads, say) is a
        # malformed run, UNKNOWN (exit 5), never a traceback. It cannot tell that from a bug in
        # judging itself, so the message says both.
        raise Refusal(
            EXIT_UNKNOWN,
            f"{args.old} or {args.new} is malformed where compare reads it, or compare has a "
            f"defect: {type(exc).__name__}: {exc}; if both run files look well-formed, this is a "
            "validator defect",
        ) from exc
    print(f"{'ENTRY':<40} {'VERDICT':<10} DETAIL")
    for entry_id, row in report["entries"].items():
        note = f"  [adjudicated: {row['adjudicated']}]" if row["adjudicated"] else ""
        print(f"{entry_id:<40} {row['verdict']:<10} {row['detail']}{note}")
    if report["ignored_expect_dropped"]:
        print(
            f"ignored --expect-dropped (absent from OLD): {', '.join(report['ignored_expect_dropped'])}"
        )
    if mismatch and not args.allow_probe_mismatch:
        print("probes.json mismatch: refused without --allow-probe-mismatch")
    print(f"blocking: {', '.join(report['blocking']) if report['blocking'] else 'none'}")
    blocked = bool(report["blocking"]) or (mismatch and not args.allow_probe_mismatch)
    return EXIT_BLOCKED if blocked else EXIT_OK


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="load every listed entry on the side instance")
    run.add_argument("--base-url", required=True)
    run.add_argument("--live-url", required=True)
    run.add_argument("--label", required=True)
    run.add_argument("--probes", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--only", default="")
    run.add_argument("--skip", default="")
    run.add_argument("--load-timeout", type=float, default=LOAD_TIMEOUT_S)
    run.add_argument("--reload", default="")

    compare = commands.add_parser("compare", help="judge NEW against OLD")
    compare.add_argument("old", type=Path)
    compare.add_argument("new", type=Path)
    compare.add_argument("--expect-dropped", default="")
    compare.add_argument("--allow-new-fail", default="")
    compare.add_argument("--adjudicated", action="append", default=[], metavar="ID=REASON")
    compare.add_argument(
        "--allow-probe-mismatch",
        action="store_true",
        help="compare although OLD and NEW were run with different probes.json (exit 3 otherwise)",
    )

    smoke = commands.add_parser("smoke", help="one probe per entry on an instance in use")
    smoke.add_argument("--base-url", required=True)
    smoke.add_argument("--probes", type=Path, required=True)
    smoke.add_argument("--entries", required=True)
    smoke.add_argument("--load-timeout", type=float, default=LOAD_TIMEOUT_S)
    return parser


def main(argv: list[str]) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "smoke":
            return _cmd_smoke(args)
        return _cmd_compare(args)
    except Refusal as exc:
        print(f"validate_entries: {exc.message}", file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
