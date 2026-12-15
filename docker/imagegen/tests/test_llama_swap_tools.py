"""Tests for the llama-swap validation and deploy tools under docker/llama-swap.

The tools are scripts, not a package, so they are loaded by path. Each test that needs a
live HTTP peer starts a stub on 127.0.0.1 with an ephemeral port.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import importlib.util
import json
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[2]
LLAMA_SWAP = REPO_ROOT / "docker" / "llama-swap"
VALIDATION = LLAMA_SWAP / "validation"
FIXTURES = TESTS_DIR / "fixtures" / "llama_swap"
PROBES_PATH = VALIDATION / "probes.json"
REPO_CONFIG = LLAMA_SWAP / "config.yaml"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Registered before execution: dataclasses look the module up in sys.modules.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


VALIDATE = _load("validate_entries", VALIDATION / "validate_entries.py")
OSV = _load("osv_check", VALIDATION / "osv_check.py")
RENDER = _load("render_deploy_config", LLAMA_SWAP / "render_deploy_config.py")

LIVE = "http://127.0.0.1:8100"
PROBES = json.loads(PROBES_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Stub HTTP peers
# ---------------------------------------------------------------------------


class _Stub(BaseHTTPRequestHandler):
    routes: dict[str, Any] = {}
    hits: list[str] = []

    def do_GET(self) -> None:  # noqa: N802
        self.hits.append(f"GET {self.path}")
        self._reply(self._pick(("GET", self.path)))

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.hits.append(f"POST {self.path}")
        self._reply(self._pick(("POST", self.path)))

    def _pick(self, key: tuple[str, str]) -> tuple[int, Any]:
        """A route value is one reply, or a list of replies served in order (the last repeats)."""
        reply = self.routes.get(key, (404, {}))
        if isinstance(reply, list):
            return reply.pop(0) if len(reply) > 1 else reply[0]
        return reply

    def _reply(self, reply: tuple[Any, ...]) -> None:
        # (status, body) or (status, body, extra_headers): the third form sends a Location, etc.
        status, body = reply[0], reply[1]
        extra: dict[str, str] = reply[2] if len(reply) > 2 else {}
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in extra.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args: object) -> None:
        return


def _serve(routes: dict[tuple[str, str], Any]) -> tuple[ThreadingHTTPServer, str]:
    # A fresh request log per server, so a test can prove that no request was sent.
    handler = type("Handler", (_Stub,), {"routes": routes, "hits": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture
def stub_pair() -> Iterator[tuple[str, str]]:
    """A base peer serving a, b and a chat that answers OK, and an idle live peer."""
    base_routes = {
        ("GET", "/v1/models"): (200, {"data": [{"id": "a"}, {"id": "b"}]}),
        ("GET", "/running"): (200, {"running": []}),
        ("GET", "/unload"): (200, {}),
        ("POST", "/v1/chat/completions"): (
            200,
            {"choices": [{"message": {"content": "OK"}}]},
        ),
    }
    live_routes = {("GET", "/running"): (200, {"running": []})}
    base_server, base_url = _serve(base_routes)
    live_server, live_url = _serve(live_routes)
    try:
        yield base_url, live_url
    finally:
        base_server.shutdown()
        live_server.shutdown()


# ---------------------------------------------------------------------------
# validate_entries.py
# ---------------------------------------------------------------------------


def _record(
    answer: str | None,
    case: str,
    status: int = 200,
    error: str | None = None,
    probe: str = "ocr_runner",
) -> dict:
    return {
        "probe": probe,
        "case": case,
        "http_status": status if error is None else None,
        "answer": answer,
        "error": error,
        "elapsed_s": 1.0,
    }


def _sha256_of_probe_images(probes: dict[str, Any], images_dir: Path) -> dict[str, str]:
    """sha256 of every file a probe case names (image, pre, post), computed here, not by the tool."""
    names = {
        case[field]
        for kind in probes["kinds"].values()
        for case in kind["cases"].values()
        for field in ("image", "pre", "post")
        if field in case
    }
    return {name: hashlib.sha256((images_dir / name).read_bytes()).hexdigest() for name in names}


PROBE_IMAGES = _sha256_of_probe_images(PROBES, PROBES_PATH.parent / PROBES["images_dir"])


def _run_doc(entries: dict[str, Any], listed: list[str] | None = None) -> dict[str, Any]:
    return {
        "label": "t",
        "probes": PROBES,
        "images": dict(PROBE_IMAGES),
        "listed": listed if listed is not None else list(entries),
        "skip_absent": [],
        "entries": entries,
    }


def _probed(probe_ids: list[str], results: list[dict], reload_s: float | None = None) -> dict:
    return {
        "verdict": "PROBED",
        "probe_ids": probe_ids,
        "results": results,
        "first_load_s": 1.0,
        "reload_s": reload_s,
        "reload": None,
    }


@pytest.mark.parametrize(
    "base_url",
    ["http://localhost:8101", "http://192.168.8.192:8101", "http://127.0.0.1:8100"],
)
def test_validate_refuses_a_base_url_that_is_not_the_loopback_literal(
    base_url: str, tmp_path: Path
) -> None:
    code = VALIDATE.main(
        [
            "run",
            "--base-url",
            base_url,
            "--live-url",
            LIVE,
            "--label",
            "refusal",
            "--probes",
            str(PROBES_PATH),
            "--out",
            str(tmp_path / "out.json"),
        ]
    )
    assert code == 2
    assert not (tmp_path / "out.json").exists()


def test_compare_marks_a_lost_answer_as_fail_and_exits_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ocr_array = json.dumps([{"text": "Notepad"}, {"text": "Just once"}])
    old = _run_doc({"paddleocr": _probed(["ocr_runner"], [_record(ocr_array, "notepad")])})
    new = _run_doc(
        {"paddleocr": _probed(["ocr_runner"], [_record(None, "notepad", error="HTTP 500")])}
    )
    old_path, new_path = tmp_path / "old.json", tmp_path / "new.json"
    old_path.write_text(json.dumps(old), encoding="utf-8")
    new_path.write_text(json.dumps(new), encoding="utf-8")

    report = VALIDATE.compare_docs(old, new)
    assert report["entries"]["paddleocr"]["verdict"] == "FAIL"
    assert VALIDATE.main(["compare", str(old_path), str(new_path)]) == 3
    assert "FAIL" in capsys.readouterr().out


def test_compare_marks_an_unprobed_entry_untested_never_pass() -> None:
    old = _run_doc({"mystery": _probed([], [])})
    new = _run_doc({"mystery": _probed([], [])})
    report = VALIDATE.compare_docs(old, new)
    assert report["entries"]["mystery"]["verdict"] == "UNTESTED"


def test_ground_click_parity_tolerance() -> None:
    # Both points miss the notepad_option box, so the parity arm compares them.
    kind = PROBES["kinds"]["ground_click_uitars"]
    old = _record("Action: click(1000, 500)", "notepad_option")

    diff = VALIDATE.judge_case(kind, old, _record("Action: click(1000, 525)", "notepad_option"))
    assert diff == "DIFF"

    within = VALIDATE.judge_case(kind, old, _record("Action: click(1005, 505)", "notepad_option"))
    assert within == "PASS"


def test_grounding_point_hit_and_regression() -> None:
    kind = PROBES["kinds"]["ground_click_vga"]
    # 770 x 2560 / 1000 = 1971.2 and 935 x 1440 / 1000 = 1346.4: inside the "Just once" box.
    hit = _record("<point>770 935</point>", "just_once")
    miss = _record("<point>100 100</point>", "just_once")

    assert VALIDATE.judge_case(kind, miss, hit) == "PASS"
    assert VALIDATE.judge_case(kind, hit, miss) == "FAIL"


def test_compare_marks_dropped_and_new_entries() -> None:
    # Every expected string, so OLD's baseline is whole (V7: a partial baseline is UNTESTED).
    ocr_array = _ocr_answer(*PROBES["kinds"]["ocr_runner"]["expected"])
    old = _run_doc(
        {
            "gone": _probed(["ocr_runner"], [_record(ocr_array, "notepad")]),
            "kept": _probed(["ocr_runner"], [_record(ocr_array, "notepad")]),
        }
    )
    new = _run_doc(
        {
            "kept": _probed(["ocr_runner"], [_record(ocr_array, "notepad")]),
            "fresh": _probed(["ocr_runner"], [_record(ocr_array, "notepad")]),
        }
    )
    report = VALIDATE.compare_docs(old, new, expect_dropped=["gone"])
    assert report["entries"]["gone"]["verdict"] == "DROPPED"
    assert report["entries"]["fresh"]["verdict"] == "NEW_PASS"
    assert report["entries"]["kept"]["verdict"] == "PASS"

    unexpected = VALIDATE.compare_docs(old, new, expect_dropped=[])
    assert unexpected["entries"]["gone"]["verdict"] == "FAIL"


def test_run_records_a_skipped_id_as_skipped_without_probes(
    stub_pair: tuple[str, str], tmp_path: Path
) -> None:
    base_url, live_url = stub_pair
    out = tmp_path / "out.json"
    code = VALIDATE.main(
        [
            "run",
            "--base-url",
            base_url,
            "--live-url",
            live_url,
            "--label",
            "skip",
            "--probes",
            str(FIXTURES / "probes_stub.json"),
            "--skip",
            "b,c",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["listed"] == ["a", "b"]
    assert doc["skip_absent"] == ["c"]
    assert doc["entries"]["b"]["verdict"] == "SKIPPED"
    assert doc["entries"]["b"]["results"] == []
    assert doc["entries"]["a"]["results"][0]["answer"] == "OK"


def test_compare_resolves_a_skipped_old_id_by_expect_dropped(tmp_path: Path) -> None:
    old = _run_doc({"b": _skipped_entry()})
    # NEW lists another model, not b: a NEW run that lists nothing is UNKNOWN (R1), so it cannot
    # stand in for "b was dropped".
    new = _run_doc(
        {"c": _probed(["ocr_runner"], [_record(json.dumps([{"text": "Notepad"}]), "notepad")])}
    )

    with_expect = VALIDATE.compare_docs(old, new, expect_dropped=["b"])
    assert with_expect["entries"]["b"]["verdict"] == "DROPPED"

    without_expect = VALIDATE.compare_docs(old, new, expect_dropped=[])
    assert without_expect["entries"]["b"]["verdict"] == "UNTESTED"

    ignored = VALIDATE.compare_docs(old, new, expect_dropped=["never-listed"])
    assert ignored["ignored_expect_dropped"] == ["never-listed"]
    assert "b" in ignored["entries"] and ignored["entries"]["b"]["verdict"] == "UNTESTED"

    old_path, new_path = tmp_path / "old.json", tmp_path / "new.json"
    old_path.write_text(json.dumps(old), encoding="utf-8")
    new_path.write_text(json.dumps(new), encoding="utf-8")
    assert VALIDATE.main(["compare", str(old_path), str(new_path), "--expect-dropped", "b"]) == 0
    # C3: "b" is UNTESTED without --expect-dropped, and UNTESTED blocks compare (exit 3).
    assert VALIDATE.main(["compare", str(old_path), str(new_path), "--expect-dropped", "x"]) == 3


def test_every_served_entry_has_a_probe() -> None:
    served = [
        "paddleocr",
        "qontinui-grounding-v1",
        "qontinui-grounding-v5",
        "ByteDance-Seed/UI-TARS-2B-SFT",
        "ByteDance-Seed/UI-TARS-7B-SFT",
        "ByteDance-Seed/UI-TARS-1.5-7B",
        "Zery/CUA_World_State_Model",
        "gemma-4-26b-a4b",
        "qwen3-coder-30b-a3b",
        "gpt-oss-20b",
    ]
    for entry in served:
        assert PROBES["entries"].get(entry), f"no probe for {entry}"


def test_smoke_refuses_a_busy_instance_with_exit_4() -> None:
    busy, base_url = _serve({("GET", "/running"): (200, {"running": [{"model": "a"}]})})
    try:
        code = VALIDATE.main(
            [
                "smoke",
                "--base-url",
                base_url,
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--entries",
                "a",
            ]
        )
    finally:
        busy.shutdown()
    assert code == 4


# ---------------------------------------------------------------------------
# render_deploy_config.py
# ---------------------------------------------------------------------------

SERVED_AFTER_DROPS = {
    "ByteDance-Seed/UI-TARS-2B-SFT",
    "ByteDance-Seed/UI-TARS-7B-SFT",
    "ByteDance-Seed/UI-TARS-1.5-7B",
    "qontinui-grounding-v1",
    "qontinui-grounding-v5",
    "paddleocr",
    "Zery/CUA_World_State_Model",
    "gemma-4-26b-a4b",
    "qwen3-coder-30b-a3b",
    "gpt-oss-20b",
}


@pytest.fixture(autouse=True)
def _git_names_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """The render tests below assert rendering, so git is taken to hold each file's own bytes.

    The F6 tests replace this with their own git answer, or use a private module and real git.
    """
    monkeypatch.setattr(
        RENDER, "_git_blob", lambda _ref, source: RENDER.blob_id(source.read_bytes())
    )


def _rendered(path: Path) -> tuple[str, dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    return text, yaml.safe_load(text)


def test_blob_id_is_git_blob_sha1() -> None:
    assert RENDER.blob_id(b"abc") == "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f"
    assert RENDER.blob_id(b"abc") == hashlib.sha1(b"blob 3\x00abc").hexdigest()


def test_render_drops_the_named_entries_and_stamps_the_source_blob(tmp_path: Path) -> None:
    out = tmp_path / "config.yaml"
    code = RENDER.main(
        [
            "--source",
            str(REPO_CONFIG),
            "--source-ref",
            "2e3f575:docker/llama-swap/config.yaml",
            "--drop",
            "qontinui-imagegen",
            "--drop-if-present",
            "Aria-UI/Aria-UI-base",
            "--drop-if-present",
            "Aria-UI/Aria-UI-context-aware",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    text, doc = _rendered(out)
    source = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    expected = set(source["models"]) - {
        "qontinui-imagegen",
        "Aria-UI/Aria-UI-base",
        "Aria-UI/Aria-UI-context-aware",
    }
    rendered = set(doc["models"])
    assert rendered == expected
    assert not [mid for mid in rendered if mid.startswith("Aria-UI/")]
    assert SERVED_AFTER_DROPS <= rendered
    assert SERVED_AFTER_DROPS == rendered

    lines = text.splitlines()
    assert lines[0] == (
        "# RENDERED by docker/llama-swap/render_deploy_config.py - do not edit; re-render instead."
    )
    source_blob = RENDER.blob_id(REPO_CONFIG.read_bytes())
    assert f"blob {source_blob}" in lines[1]
    assert "dropped: qontinui-imagegen, Aria-UI/Aria-UI-base; " in lines[1]
    assert "absent: Aria-UI/Aria-UI-context-aware; " in lines[1]


def test_render_refuses_an_absent_drop_id(tmp_path: Path) -> None:
    code = RENDER.main(
        [
            "--source",
            str(FIXTURES / "render_no_aria.yaml"),
            "--source-ref",
            "fixture",
            "--drop",
            "Aria-UI/Aria-UI-context-aware",
            "--out",
            str(tmp_path / "out.yaml"),
        ]
    )
    assert code == 3


def test_render_tolerates_an_absent_drop_if_present_id(tmp_path: Path) -> None:
    source = FIXTURES / "render_no_aria.yaml"
    out = tmp_path / "out.yaml"
    code = RENDER.main(
        [
            "--source",
            str(source),
            "--source-ref",
            "fixture",
            "--drop-if-present",
            "Aria-UI/Aria-UI-context-aware",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert (
        "absent: Aria-UI/Aria-UI-context-aware" in out.read_text(encoding="utf-8").splitlines()[1]
    )

    code = RENDER.main(
        [
            "--source",
            str(source),
            "--source-ref",
            "fixture",
            "--drop",
            "Aria-UI/Aria-UI-context-aware",
            "--out",
            str(tmp_path / "strict.yaml"),
        ]
    )
    assert code == 3


def test_render_keeps_each_cmd_on_one_line(tmp_path: Path) -> None:
    out = tmp_path / "config.yaml"
    RENDER.main(
        [
            "--source",
            str(REPO_CONFIG),
            "--source-ref",
            "fixture",
            "--drop",
            "qontinui-imagegen",
            "--drop-if-present",
            "Aria-UI/Aria-UI-base",
            "--out",
            str(out),
        ]
    )
    text, doc = _rendered(out)
    source = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))["models"]
    cmd_lines = [line for line in text.splitlines() if line.lstrip().startswith("cmd: ")]
    assert len(cmd_lines) == len(doc["models"])
    # Each cmd line is a complete one-line mapping, so no scalar continues onto the next line,
    # and the values are the source's values exactly (no whitespace altered).
    values = set()
    for line in cmd_lines:
        parsed = yaml.safe_load(line.strip())
        assert set(parsed) == {"cmd"}, line
        values.add(parsed["cmd"])
    assert values == {source[model_id]["cmd"] for model_id in doc["models"]}


def test_render_refuses_a_capability_entry_it_was_not_told_to_allow(tmp_path: Path) -> None:
    code = RENDER.main(
        [
            "--source",
            str(REPO_CONFIG),
            "--source-ref",
            "fixture",
            "--drop-if-present",
            "Aria-UI/Aria-UI-base",
            "--out",
            str(tmp_path / "out.yaml"),
        ]
    )
    assert code == 4


def test_render_refuses_a_non_loopback_upstream(tmp_path: Path) -> None:
    code = RENDER.main(
        [
            "--source",
            str(FIXTURES / "render_non_loopback.yaml"),
            "--source-ref",
            "fixture",
            "--out",
            str(tmp_path / "out.yaml"),
        ]
    )
    assert code == 5


# ---------------------------------------------------------------------------
# osv_check.py
# ---------------------------------------------------------------------------


class _FakeOsv:
    """Stands in for the OSV client: `vulns` maps a package version to ids, `records` maps ids."""

    def __init__(self, vulns: dict[str, list[str]], records: dict[str, dict[str, Any]]) -> None:
        self.vulns = vulns
        self.records = records

    def query(self, name: str, version: str) -> list[str]:
        return self.vulns.get(f"{name}=={version}", [])

    def query_commit(self, sha: str) -> list[str]:
        return self.vulns.get(sha, [])

    def vuln(self, vuln_id: str) -> dict[str, Any]:
        return self.records[vuln_id]


class _UnreachableOsv(_FakeOsv):
    def query(self, name: str, version: str) -> list[str]:
        raise OSV.OsvUnreachable("connection refused")


def _requirements(tmp_path: Path, lines: str) -> Path:
    path = tmp_path / "requirements.txt"
    path.write_text(lines, encoding="utf-8")
    return path


def test_osv_check_takes_the_highest_severity_across_aliases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _FakeOsv(
        vulns={"somelib==1.0.0": ["PYSEC-1"]},
        records={
            "PYSEC-1": {"id": "PYSEC-1", "aliases": ["GHSA-x"], "database_specific": {}},
            "GHSA-x": {
                "id": "GHSA-x",
                "aliases": ["PYSEC-1"],
                "database_specific": {"severity": "HIGH"},
            },
        },
    )
    code = OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake)
    assert code == 3
    assert "HIGH" in capsys.readouterr().out


def test_osv_check_reports_unrated_and_exits_4(tmp_path: Path) -> None:
    fake = _FakeOsv(
        vulns={"plainlib==2.0.0": ["PYSEC-2"]},
        records={"PYSEC-2": {"id": "PYSEC-2", "aliases": [], "database_specific": {}}},
    )
    assert OSV.main([str(_requirements(tmp_path, "plainlib==2.0.0\n"))], client=fake) == 4


def test_osv_check_honours_only_unexpired_ignores(tmp_path: Path) -> None:
    fake = _FakeOsv(
        vulns={"somelib==1.0.0": ["GHSA-y"]},
        records={
            "GHSA-y": {
                "id": "GHSA-y",
                "aliases": ["CVE-2000-0001"],
                "database_specific": {"severity": "CRITICAL"},
            }
        },
    )
    reqs = _requirements(tmp_path, "somelib==1.0.0\n")

    expired = tmp_path / "expired.ignore"
    expired.write_text("CVE-2000-0001 exp:2000-01-01  # old acceptance\n", encoding="utf-8")
    assert OSV.main([str(reqs), "--ignore-file", str(expired)], client=fake) == 3

    live = tmp_path / "live.ignore"
    live.write_text("CVE-2000-0001 exp:2099-01-01  # accepted for the test\n", encoding="utf-8")
    assert OSV.main([str(reqs), "--ignore-file", str(live)], client=fake) == 0


def test_osv_check_unreachable_is_unknown_not_clean(tmp_path: Path) -> None:
    fake = _UnreachableOsv(vulns={}, records={})
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake) == 5


class _RecordingOsv(_FakeOsv):
    """Clean on every query, and keeps the (name, version) pairs it was asked about."""

    def __init__(self) -> None:
        super().__init__({}, {})
        self.queried: list[tuple[str, str]] = []

    def query(self, name: str, version: str) -> list[str]:
        self.queried.append((name, version))
        return []


# ---------------------------------------------------------------------------
# Phase 1 review fixes. Each block names the finding it pins.
# ---------------------------------------------------------------------------


def _write_pair(tmp_path: Path, old: dict[str, Any], new: dict[str, Any]) -> tuple[str, str]:
    old_path, new_path = tmp_path / "old.json", tmp_path / "new.json"
    old_path.write_text(json.dumps(old), encoding="utf-8")
    new_path.write_text(json.dumps(new), encoding="utf-8")
    return str(old_path), str(new_path)


def _skipped_entry() -> dict[str, Any]:
    return {
        "verdict": "SKIPPED",
        "probe_ids": [],
        "results": [],
        "first_load_s": None,
        "reload_s": None,
        "reload": None,
    }


# C1: a requirement that is not a plain name==version pin must be reported, never skipped.


def test_c1_osv_scans_a_pinned_package_that_has_extras(tmp_path: Path) -> None:
    fake = _RecordingOsv()
    assert OSV.main([str(_requirements(tmp_path, "pkg[extra]==1.0\n"))], client=fake) == 0
    assert fake.queried == [("pkg", "1.0")]


@pytest.mark.parametrize(
    "line",
    [
        "other>=1.0",
        "other @ git+https://example.com/other.git",
        "-e .",
        "-r other.txt",
        "other==1.*",
        "other===1.0",
    ],
)
def test_c1_osv_reports_an_unscannable_line_as_unknown_never_clean(
    tmp_path: Path, line: str, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _RecordingOsv()
    reqs = _requirements(tmp_path, f"somelib==1.0.0\n{line}\n")
    assert OSV.main([str(reqs)], client=fake) == 5
    assert "UNSCANNED" in capsys.readouterr().out


def test_c1_osv_keeps_comments_blanks_and_hash_continuations_out_of_the_scan_gate(
    tmp_path: Path,
) -> None:
    fake = _RecordingOsv()
    reqs = _requirements(
        tmp_path, "# pinned by uv\n\nsomelib==1.0.0 \\\n    --hash=sha256:abc  # note\n"
    )
    assert OSV.main([str(reqs)], client=fake) == 0
    assert fake.queried == [("somelib", "1.0.0")]


# C2: zero scannable inputs is UNKNOWN, not clean.


def test_c2_osv_with_no_inputs_is_unknown_not_clean() -> None:
    assert OSV.main([], client=_RecordingOsv()) == 5


def test_c2_osv_with_an_empty_requirements_file_is_unknown(tmp_path: Path) -> None:
    assert (
        OSV.main([str(_requirements(tmp_path, "\n# nothing pinned\n"))], client=_RecordingOsv())
        == 5
    )


# C3: an UNTESTED entry blocks compare unless it is explicitly adjudicated.


def test_c3_compare_exits_3_when_an_entry_is_untested(tmp_path: Path) -> None:
    ocr_array = json.dumps([{"text": "Notepad"}])
    old = _run_doc({"paddleocr": _probed(["ocr_runner"], [_record(ocr_array, "notepad")])})
    new = _run_doc({"paddleocr": _skipped_entry()})
    assert VALIDATE.compare_docs(old, new)["blocking"] == ["paddleocr"]
    assert VALIDATE.main(["compare", *_write_pair(tmp_path, old, new)]) == 3


def test_c3_compare_accepts_an_untested_entry_only_when_adjudicated(tmp_path: Path) -> None:
    ocr_array = json.dumps([{"text": "Notepad"}])
    old = _run_doc({"paddleocr": _probed(["ocr_runner"], [_record(ocr_array, "notepad")])})
    new = _run_doc({"paddleocr": _skipped_entry()})
    pair = _write_pair(tmp_path, old, new)
    accepted = ["--adjudicated", "paddleocr=NEW skipped by plan, reviewed"]
    assert VALIDATE.main(["compare", *pair, *accepted]) == 0


# H1: smoke exits nonzero when a probe did not answer or an entry has no probe.


def test_h1_smoke_exits_3_when_a_probe_gets_http_500(tmp_path: Path) -> None:
    server, url = _serve(
        {
            ("GET", "/running"): (200, {"running": []}),
            ("GET", "/unload"): (200, {}),
            ("POST", "/v1/chat/completions"): (500, {"error": "boom"}),
        }
    )
    try:
        code = VALIDATE.main(
            [
                "smoke",
                "--base-url",
                url,
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--entries",
                "a",
            ]
        )
    finally:
        server.shutdown()
    assert code == 3


def test_h1_smoke_exits_3_when_an_entry_has_no_probe() -> None:
    server, url = _serve(
        {
            ("GET", "/running"): (200, {"running": []}),
            ("GET", "/unload"): (200, {}),
            ("POST", "/v1/chat/completions"): (200, {"choices": [{"message": {"content": "OK"}}]}),
        }
    )
    try:
        code = VALIDATE.main(
            [
                "smoke",
                "--base-url",
                url,
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--entries",
                "zzz",
            ]
        )
    finally:
        server.shutdown()
    assert code == 3


# H2: smoke --base-url and run --live-url take the loopback literal only, and refuse before any request.


@pytest.mark.parametrize("host", ["localhost", "[::1]"])
def test_h2_smoke_refuses_a_non_loopback_base_url_before_any_request(host: str) -> None:
    server, url = _serve({("GET", "/running"): (200, {"running": []})})
    try:
        port = server.server_address[1]
        code = VALIDATE.main(
            [
                "smoke",
                "--base-url",
                f"http://{host}:{port}",
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--entries",
                "a",
            ]
        )
        hits = list(server.RequestHandlerClass.hits)
    finally:
        server.shutdown()
    assert code == 2
    assert hits == []


def test_h2_run_refuses_a_non_loopback_live_url_before_any_request(tmp_path: Path) -> None:
    base, base_url = _serve(
        {
            ("GET", "/v1/models"): (200, {"data": [{"id": "a"}]}),
            ("GET", "/running"): (200, {"running": []}),
        }
    )
    try:
        code = VALIDATE.main(
            [
                "run",
                "--base-url",
                base_url,
                "--live-url",
                "http://localhost:8100",
                "--label",
                "live-host",
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--out",
                str(tmp_path / "out.json"),
            ]
        )
        hits = list(base.RequestHandlerClass.hits)
    finally:
        base.shutdown()
    assert code == 2
    assert hits == []


# H3: a reload that does not answer is recorded and fails the entry.


def test_h3_run_records_an_unanswered_reload_in_the_output(tmp_path: Path) -> None:
    base, base_url = _serve(
        {
            ("GET", "/v1/models"): (200, {"data": [{"id": "a"}]}),
            ("GET", "/running"): (200, {"running": []}),
            ("GET", "/unload"): (200, {}),
            ("POST", "/v1/chat/completions"): [
                (200, {"choices": [{"message": {"content": "OK"}}]}),
                (500, {"error": "reload broke"}),
            ],
        }
    )
    live, live_url = _serve({("GET", "/running"): (200, {"running": []})})
    out = tmp_path / "out.json"
    try:
        code = VALIDATE.main(
            [
                "run",
                "--base-url",
                base_url,
                "--live-url",
                live_url,
                "--label",
                "reload",
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--only",
                "a",
                "--reload",
                "a",
                "--out",
                str(out),
            ]
        )
    finally:
        base.shutdown()
        live.shutdown()
    assert code == 0
    reload = json.loads(out.read_text(encoding="utf-8"))["entries"]["a"]["reload"]
    assert reload["http_status"] == 500


def test_h3_compare_fails_an_entry_whose_reload_does_not_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ocr_array = json.dumps([{"text": "Notepad"}])
    old_entry = _probed(["ocr_runner"], [_record(ocr_array, "notepad")], reload_s=1.0)
    old_entry["reload"] = _record(ocr_array, "notepad")
    new_entry = _probed(["ocr_runner"], [_record(ocr_array, "notepad")], reload_s=1.0)
    new_entry["reload"] = _record(None, "notepad", status=500, error="HTTP 500")
    old, new = _run_doc({"paddleocr": old_entry}), _run_doc({"paddleocr": new_entry})
    assert VALIDATE.compare_docs(old, new)["entries"]["paddleocr"]["verdict"] == "FAIL"
    assert VALIDATE.main(["compare", *_write_pair(tmp_path, old, new)]) == 3


# U1: run refuses an --only or --reload id the instance does not list, before any probe.


def _run_u1(tmp_path: Path, extra: list[str]) -> tuple[int, list[str]]:
    """Run against a stub that lists a and b; return (exit code, base-side request log)."""
    base, base_url = _serve(
        {
            ("GET", "/v1/models"): (200, {"data": [{"id": "a"}, {"id": "b"}]}),
            ("GET", "/running"): (200, {"running": []}),
            ("GET", "/unload"): (200, {}),
            ("POST", "/v1/chat/completions"): (200, {"choices": [{"message": {"content": "OK"}}]}),
        }
    )
    live, live_url = _serve({("GET", "/running"): (200, {"running": []})})
    out = tmp_path / "out.json"
    try:
        code = VALIDATE.main(
            [
                "run",
                "--base-url",
                base_url,
                "--live-url",
                live_url,
                "--label",
                "u1",
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--out",
                str(out),
                *extra,
            ]
        )
        hits = list(base.RequestHandlerClass.hits)
    finally:
        base.shutdown()
        live.shutdown()
    return code, hits


def test_u1_run_refuses_a_reload_id_the_instance_does_not_list(tmp_path: Path) -> None:
    code, hits = _run_u1(tmp_path, ["--reload", "c"])
    assert code == 2
    assert not any(hit.startswith("POST ") for hit in hits)
    assert not (tmp_path / "out.json").exists()


def test_u1_run_refuses_an_only_id_the_instance_does_not_list(tmp_path: Path) -> None:
    code, hits = _run_u1(tmp_path, ["--only", "c"])
    assert code == 2
    assert not any(hit.startswith("POST ") for hit in hits)
    assert not (tmp_path / "out.json").exists()


def test_u1_run_refuses_an_only_that_leaves_zero_entries_to_probe(tmp_path: Path) -> None:
    code, hits = _run_u1(tmp_path, ["--only", "a", "--skip", "a"])
    assert code == 2
    assert not any(hit.startswith("POST ") for hit in hits)
    assert not (tmp_path / "out.json").exists()


def test_u1_run_still_reloads_a_listed_reload_id(tmp_path: Path) -> None:
    code, hits = _run_u1(tmp_path, ["--only", "a", "--reload", "a"])
    assert code == 0
    assert sum(hit.startswith("POST ") for hit in hits) == 2  # first load plus the reload
    entry = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["entries"]["a"]
    assert entry["reload"] is not None


# H4: smoke re-checks the live instance before every entry, not only at the start.


def test_h4_smoke_rechecks_busy_before_each_entry_and_exits_4() -> None:
    server, url = _serve(
        {
            ("GET", "/running"): [
                (200, {"running": []}),
                (200, {"running": []}),
                (200, {"running": []}),
                (200, {"running": [{"model": "x"}]}),
            ],
            ("GET", "/unload"): (200, {}),
            ("POST", "/v1/chat/completions"): (200, {"choices": [{"message": {"content": "OK"}}]}),
        }
    )
    try:
        code = VALIDATE.main(
            [
                "smoke",
                "--base-url",
                url,
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--entries",
                "a,b",
            ]
        )
        posts = [hit for hit in server.RequestHandlerClass.hits if hit.startswith("POST")]
    finally:
        server.shutdown()
    assert code == 4
    assert len(posts) == 1


# M1: an OCR baseline with no expected string is UNTESTED, not PASS.


def test_m1_ocr_with_no_baseline_expected_text_is_untested_not_pass() -> None:
    kind = PROBES["kinds"]["ocr_runner"]
    old = _record(json.dumps([{"text": "Nothing expected"}]), "notepad")
    assert VALIDATE.judge_case(kind, old, _record("[]", "notepad")) == "UNTESTED"


# M2: describe must parse the envelope; a non-envelope NEW is not a pass.


def test_m2_describe_judges_the_caption_against_expected_and_not_any_text() -> None:
    kind = PROBES["kinds"]["describe_runner"]
    full = "A terminal beside a dialog: Select an app to open 'notepad'."
    envelope = json.dumps({"description": full, "structured": {}})
    assert (
        VALIDATE.judge_case(kind, _record(envelope, "notepad"), _record("a caption", "notepad"))
        == "FAIL"
    )
    assert (
        VALIDATE.judge_case(kind, _record(envelope, "notepad"), _record(envelope, "notepad"))
        == "PASS"
    )
    # The caption is what the runner extracts, so prose holding every expected string is judged.
    assert (
        VALIDATE.judge_case(kind, _record(full, "notepad"), _record(envelope, "notepad")) == "PASS"
    )
    # Prose that lacks the expected strings is no baseline: the max_tokens note's defect stays out.
    assert (
        VALIDATE.judge_case(kind, _record("prose", "notepad"), _record("prose", "notepad"))
        == "UNTESTED"
    )
    old_json = _record(json.dumps({"x": 1}), "notepad")
    assert VALIDATE.judge_case(kind, old_json, _record(envelope, "notepad")) == "UNTESTED"


def test_m2_describe_new_only_prose_is_new_fail_not_new_pass() -> None:
    entry = _probed(["describe_runner"], [_record("a plain caption", "notepad")])
    assert VALIDATE._judge_new_only(entry, PROBES["kinds"])[0] == "NEW_FAIL"


# M3: the coord-scale branch consults the contract; a NEW answer that breaks it is FAIL.


def test_m3_ground_click_unparseable_new_answer_is_fail_even_when_old_missed() -> None:
    kind = PROBES["kinds"]["ground_click_vga"]
    miss = _record("<point>100 100</point>", "just_once")
    assert VALIDATE.judge_case(kind, miss, _record("I cannot locate it", "just_once")) == "FAIL"


def test_m3_ground_click_none_answer_is_the_contract_and_regresses_only_a_hit() -> None:
    kind = PROBES["kinds"]["ground_click_vga"]
    miss = _record("<point>100 100</point>", "just_once")
    hit = _record("<point>770 935</point>", "just_once")
    # Neither side hits the box and NEW gives no point to compare by parity: UNTESTED (R3).
    assert VALIDATE.judge_case(kind, miss, _record("<none/>", "just_once")) == "UNTESTED"
    assert VALIDATE.judge_case(kind, hit, _record("<none/>", "just_once")) == "FAIL"


# M4: the renderer keeps cmd values exactly; it refuses a cmd with a newline.


def test_m4_render_keeps_internal_whitespace_inside_a_quoted_argument(tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    cmd = 'llama-server --host 127.0.0.1 --system-prompt "a  b"'
    source.write_text(yaml.safe_dump({"models": {"m": {"cmd": cmd}}}), encoding="utf-8")
    out = tmp_path / "out.yaml"
    assert RENDER.main(["--source", str(source), "--source-ref", "fixture", "--out", str(out)]) == 0
    assert yaml.safe_load(out.read_text(encoding="utf-8"))["models"]["m"]["cmd"] == cmd


def test_m4_render_refuses_a_cmd_with_an_embedded_newline(tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    cmd = "llama-server --host 127.0.0.1\n--port 1"
    source.write_text(yaml.safe_dump({"models": {"m": {"cmd": cmd}}}), encoding="utf-8")
    out = tmp_path / "out.yaml"
    assert RENDER.main(["--source", str(source), "--source-ref", "fixture", "--out", str(out)]) == 5
    assert not out.exists()


# M5: with no database_specific severity, a CVSS v3 base score sets the rating.


CVSS_CRITICAL = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"


def test_m5_severity_falls_back_to_the_cvss_v3_base_score() -> None:
    record = {
        "id": "X",
        "aliases": [],
        "database_specific": {},
        "severity": [{"type": "CVSS_V3", "score": CVSS_CRITICAL}],
    }
    assert OSV._severity_of(record) == "CRITICAL"
    low = {
        "severity": [{"type": "CVSS_V3", "score": "CVSS:3.1/AV:N/AC:H/PR:H/UI:R/S:U/C:L/I:N/A:N"}]
    }
    assert OSV._severity_of(low) == "LOW"


def test_m5_an_uncomputable_cvss_vector_is_unrated() -> None:
    v4 = {
        "severity": [
            {
                "type": "CVSS_V4",
                "score": "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N",
            }
        ]
    }
    garbage = {"severity": [{"type": "CVSS_V3", "score": "not a vector"}]}
    # Round 6 (U2): an unscorable severity entry is UNRATED, where it used to read as no rating.
    assert OSV._severity_of(v4) == "UNRATED"
    assert OSV._severity_of(garbage) == "UNRATED"


def test_m5_osv_check_rates_a_record_rated_critical_only_by_cvss(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = {
        "id": "GHSA-z",
        "aliases": [],
        "database_specific": {},
        "severity": [{"type": "CVSS_V3", "score": CVSS_CRITICAL}],
    }
    fake = _FakeOsv(vulns={"somelib==1.0.0": ["GHSA-z"]}, records={"GHSA-z": record})
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake) == 3
    assert "CRITICAL" in capsys.readouterr().out


# M6: a probes.json mismatch between OLD and NEW blocks compare unless explicitly allowed.


def test_m6_compare_refuses_a_probes_mismatch_unless_allowed(tmp_path: Path) -> None:
    ocr_array = _ocr_answer(*PROBES["kinds"]["ocr_runner"]["expected"])
    old = _run_doc({"paddleocr": _probed(["ocr_runner"], [_record(ocr_array, "notepad")])})
    new = _run_doc({"paddleocr": _probed(["ocr_runner"], [_record(ocr_array, "notepad")])})
    new["probes"] = {**PROBES, "$comment": "a different probe definition"}
    pair = _write_pair(tmp_path, old, new)
    assert VALIDATE.main(["compare", *pair]) == 3
    assert VALIDATE.main(["compare", *pair, "--allow-probe-mismatch"]) == 0


# L1: an adjudication or an accepted vulnerability needs a reason.


def test_l1_compare_refuses_an_adjudication_without_a_reason(tmp_path: Path) -> None:
    entry = "ByteDance-Seed/UI-TARS-2B-SFT"
    old = _run_doc(
        {
            entry: _probed(
                ["ground_click_uitars"],
                [
                    _record(
                        "Action: click(1000, 500)", "notepad_option", probe="ground_click_uitars"
                    )
                ],
            )
        }
    )
    new = _run_doc(
        {
            entry: _probed(
                ["ground_click_uitars"],
                [
                    _record(
                        "Action: click(1000, 525)", "notepad_option", probe="ground_click_uitars"
                    )
                ],
            )
        }
    )
    pair = _write_pair(tmp_path, old, new)
    assert VALIDATE.main(["compare", *pair]) == 3
    assert VALIDATE.main(["compare", *pair, "--adjudicated", entry]) == 2
    assert VALIDATE.main(["compare", *pair, "--adjudicated", f"{entry}="]) == 2
    assert VALIDATE.main(["compare", *pair, "--adjudicated", f"{entry}=reviewed"]) == 0


def test_l1_osv_refuses_an_accept_without_a_reason(tmp_path: Path) -> None:
    fake = _FakeOsv(
        vulns={"somelib==1.0.0": ["GHSA-y"]},
        records={
            "GHSA-y": {"id": "GHSA-y", "aliases": [], "database_specific": {"severity": "HIGH"}}
        },
    )
    reqs = _requirements(tmp_path, "somelib==1.0.0\n")
    assert OSV.main([str(reqs), "--accept", "GHSA-y"], client=fake) == 2
    assert OSV.main([str(reqs), "--accept", "GHSA-y="], client=fake) == 2
    assert OSV.main([str(reqs), "--accept", "GHSA-y=reviewed"], client=fake) == 0


# L2: the gguf contract matches the word OK, not a substring.


def test_l2_gguf_contract_matches_the_word_not_a_substring() -> None:
    kind = PROBES["kinds"]["gguf_chat"]
    old = _record("OK", "ok", probe="gguf_chat")
    assert VALIDATE.judge_case(kind, old, _record("BOOK", "ok", probe="gguf_chat")) == "FAIL"
    assert VALIDATE.judge_case(kind, old, _record("OK.", "ok", probe="gguf_chat")) == "PASS"


# L3: every --host value must be exactly 127.0.0.1, in both argument forms.


@pytest.mark.parametrize(
    "cmd",
    [
        "llama-server --host :: --port 1",
        "llama-server --host=0.0.0.0 --port 1",
        "llama-server --host 127.0.0.1 --port 1 --host ::",
    ],
)
def test_l3_render_refuses_a_host_value_other_than_127_0_0_1(cmd: str, tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(yaml.safe_dump({"models": {"m": {"cmd": cmd}}}), encoding="utf-8")
    assert (
        RENDER.main(
            ["--source", str(source), "--source-ref", "fixture", "--out", str(tmp_path / "o.yaml")]
        )
        == 5
    )


def test_l3_render_accepts_the_equals_form_of_the_loopback_host(tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        yaml.safe_dump({"models": {"m": {"cmd": "llama-server --host=127.0.0.1 --port 1"}}}),
        encoding="utf-8",
    )
    assert (
        RENDER.main(
            ["--source", str(source), "--source-ref", "fixture", "--out", str(tmp_path / "o.yaml")]
        )
        == 0
    )


# L4: a newline in an argument that lands in the header is refused before anything is written.


@pytest.mark.parametrize(
    "flag, value",
    [("--source-ref", "fixture\n# injected: yes"), ("--drop-if-present", "absent-id\rX")],
)
def test_l4_render_refuses_a_newline_in_a_header_argument(
    flag: str, value: str, tmp_path: Path
) -> None:
    args = ["--source", str(FIXTURES / "render_no_aria.yaml"), "--source-ref", "fixture"]
    if flag == "--drop-if-present":
        args += ["--drop-if-present", value]
    else:
        args = ["--source", str(FIXTURES / "render_no_aria.yaml"), "--source-ref", value]
    out = tmp_path / "out.yaml"
    assert RENDER.main([*args, "--out", str(out)]) == 2
    assert not out.exists()


# L5: a response with next_page_token is followed, and a token that never ends is UNKNOWN.


class _PagedOsv(OSV.OsvClient):
    """Serves two pages for a query: the second is reached only with the page token."""

    def _call(self, method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        if body is not None and "page_token" in body:
            return {"vulns": [{"id": "B"}]}
        return {"vulns": [{"id": "A"}], "next_page_token": "t1"}


class _LoopingOsv(OSV.OsvClient):
    def _call(self, method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        return {"vulns": [{"id": "A"}], "next_page_token": "same"}


def test_l5_osv_follows_next_page_token() -> None:
    assert _PagedOsv().query("pkg", "1.0") == ["A", "B"]


def test_l5_osv_a_token_that_never_ends_is_unknown() -> None:
    with pytest.raises(OSV.OsvUnreachable):
        _LoopingOsv().query("pkg", "1.0")


# ---------------------------------------------------------------------------
# Phase 1 review fixes, round 2. Each block names the finding it pins.
# ---------------------------------------------------------------------------


# F1: smoke refuses an --entries value that names no entry, before any request.


@pytest.mark.parametrize("entries", ["", ","])
def test_f1_smoke_refuses_an_entry_list_with_no_entry_with_exit_2(entries: str) -> None:
    server, url = _serve(
        {
            ("GET", "/running"): (200, {"running": []}),
            ("GET", "/unload"): (200, {}),
            ("POST", "/v1/chat/completions"): (200, {"choices": [{"message": {"content": "OK"}}]}),
        }
    )
    try:
        code = VALIDATE.main(
            [
                "smoke",
                "--base-url",
                url,
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--entries",
                entries,
            ]
        )
        hits = list(server.RequestHandlerClass.hits)
    finally:
        server.shutdown()
    assert code == 2
    assert hits == []


# F2: a /v1/models list with no models is UNKNOWN (exit 5), in run and in compare.


def test_f2_run_exits_5_when_the_instance_lists_no_models(tmp_path: Path) -> None:
    side, side_url = _serve(
        {
            ("GET", "/v1/models"): (200, {"data": []}),
            ("GET", "/running"): (200, {"running": []}),
            ("GET", "/unload"): (200, {}),
        }
    )
    live, live_url = _serve({("GET", "/running"): (200, {"running": []})})
    out = tmp_path / "out.json"
    try:
        code = VALIDATE.main(
            [
                "run",
                "--base-url",
                side_url,
                "--live-url",
                live_url,
                "--label",
                "empty",
                "--probes",
                str(PROBES_PATH),
                "--out",
                str(out),
            ]
        )
    finally:
        side.shutdown()
        live.shutdown()
    assert code == 5
    assert not out.exists()


def test_f2_compare_exits_5_when_a_run_lists_no_models(tmp_path: Path) -> None:
    empty = _run_doc({}, listed=[])
    old_path, new_path = tmp_path / "old.json", tmp_path / "new.json"
    old_path.write_text(json.dumps(empty), encoding="utf-8")
    new_path.write_text(json.dumps(empty), encoding="utf-8")
    assert VALIDATE.main(["compare", str(old_path), str(new_path)]) == 5


# F3: describe is PASS only when OLD and NEW both carry the envelope, as _contract requires.


def test_f3_describe_prose_without_the_expected_strings_is_untested_not_pass() -> None:
    kind = PROBES["kinds"]["describe_runner"]
    assert (
        VALIDATE.judge_case(kind, _record("prose", "notepad"), _record("prose", "notepad"))
        == "UNTESTED"
    )


def test_f3_describe_verdict_agrees_with_contract() -> None:
    kind = PROBES["kinds"]["describe_runner"]
    envelope = json.dumps(
        {"description": "Terminal; Select an app to open 'notepad'", "structured": {}}
    )
    bare = json.dumps({"description": "a window", "structured": {}})
    assert VALIDATE.judge_case(
        kind, _record(envelope, "notepad"), _record(envelope, "notepad")
    ) == ("PASS")
    assert VALIDATE._contract(kind, _record(envelope, "notepad")) is True
    # An envelope whose caption lacks an expected string meets no contract, envelope or not.
    assert VALIDATE._contract(kind, _record(bare, "notepad")) is False
    assert VALIDATE._contract(kind, _record("prose", "notepad")) is False


def test_f3_describe_recorded_before_expected_keeps_the_strict_envelope() -> None:
    kind = {k: v for k, v in PROBES["kinds"]["describe_runner"].items() if k != "expected"}
    envelope = json.dumps({"description": "a window", "structured": {}})
    caption = "Terminal; Select an app to open 'notepad'"
    assert VALIDATE._contract(kind, _record(caption, "notepad")) is False
    assert (
        VALIDATE.judge_case(kind, _record(caption, "notepad"), _record(caption, "notepad"))
        == "UNTESTED"
    )
    assert (
        VALIDATE.judge_case(kind, _record(envelope, "notepad"), _record(caption, "notepad"))
        == "FAIL"
    )


# F5: smoke accepts a describe reply exactly when the runner's classify_vlm_reply (vision_ai.rs)
# would caption it. The grounding fine-tunes' envelope is cut by max_tokens inside `structured`; the
# runner keeps that reply's raw text as the caption, so smoke must answer it (as prose).

TRUNCATED_DESCRIBE = (FIXTURES / "describe_truncated_grounding_v1.txt").read_text(encoding="utf-8")


def _describe_smoke(content: str) -> tuple[int, list[str]]:
    routes = _side_routes(["qontinui-grounding-v1"])
    routes[("POST", "/v1/chat/completions")] = (
        200,
        {"choices": [{"message": {"content": content}}]},
    )
    return _main_smoke(PROBES_PATH, "qontinui-grounding-v1", routes)


def test_f5_fixture_is_the_measured_truncated_envelope() -> None:
    # The real v1 reply from the 2026-12-15 A/B: not JSON, so the runner captions its raw text,
    # and compare's contract (the caption holds every expected string) accepts it as smoke does.
    assert VALIDATE._json_or_none(TRUNCATED_DESCRIBE) is None
    assert '"structured"' in TRUNCATED_DESCRIBE
    kind = PROBES["kinds"]["describe_runner"]
    assert VALIDATE._contract(kind, _record(TRUNCATED_DESCRIBE, "notepad")) is True
    rec = _record(TRUNCATED_DESCRIBE, "notepad")
    assert VALIDATE.judge_case(kind, rec, rec) == "PASS"


def test_f5_smoke_answers_a_truncated_envelope_as_prose(capsys: pytest.CaptureFixture[str]) -> None:
    code, _hits = _describe_smoke(TRUNCATED_DESCRIBE)
    assert code == 0
    assert "answered=prose" in capsys.readouterr().out


def test_f5_smoke_answers_a_complete_envelope_as_envelope(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _hits = _describe_smoke(json.dumps({"description": "a window", "structured": {}}))
    assert code == 0
    assert "answered=envelope" in capsys.readouterr().out


@pytest.mark.parametrize(
    "content", ["", "   \n", "null", "[]", "true", "42", '"  "', "```json\n[]\n```"]
)
def test_f5_smoke_exits_3_when_the_runner_would_have_no_caption(
    content: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _hits = _describe_smoke(content)
    assert code == 3
    assert "answered=no" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("content", "caption", "arm"),
    [
        (TRUNCATED_DESCRIBE, TRUNCATED_DESCRIBE.strip(), "prose"),
        ("  a plain caption  ", "a plain caption", "prose"),
        ('"a bare string"', "a bare string", "prose"),
        ('{"description": " d ", "structured": {"x": 1}}', "d", "envelope"),
        ('```json\n{"description": "d", "structured": {}}\n```', "d", "envelope"),
        ('{"description": "d"}', "d", "prose"),
        ('{"description": "d", "structured": null}', "d", "prose"),
        ('{"structured": {}}', '{"structured": {}}', "prose"),
        ('{"description": 3}', '{"description": 3}', "prose"),
        ("NaN", "NaN", "prose"),
        ("null", "", "prose"),
        ("[1, 2]", "", "prose"),
        ('{"description": "   ", "structured": {}}', "", "envelope"),
        # strip_fence's other arms: a bare ``` fence, a closing fence alone, and a fenced reply
        # that is not JSON, which the runner captions raw, fences included.
        ('```\n{"description": "d", "structured": {}}\n```', "d", "envelope"),
        ('{"description": "d", "structured": {}}```', "d", "envelope"),
        ("```\nhello\n```", "```\nhello\n```", "prose"),
        # serde_json refuses what Python accepts: an overflowing number, nesting of 128 or more.
        ("1e400", "1e400", "prose"),
        ("1" + "0" * 400, "1" + "0" * 400, "prose"),
        ("[" * 128 + "]" * 128, "[" * 128 + "]" * 128, "prose"),
        ("[" * 127 + "]" * 127, "", "prose"),
        # Rust's trim keeps U+001C (not White_Space), so the runner has a caption.
        ("\x1c", "\x1c", "prose"),
    ],
)
def test_f5_describe_caption_mirrors_classify_vlm_reply(
    content: str, caption: str, arm: str
) -> None:
    assert VALIDATE._describe_caption(content) == (caption, arm)


def test_f5_a_runaway_nesting_is_raw_text_not_a_crash() -> None:
    # A repetition loop can emit thousands of "[": serde stops at 128 and the runner keeps the raw
    # text, so smoke must not die on a RecursionError.
    runaway = "[" * 5000
    assert VALIDATE._describe_caption(runaway) == (runaway, "prose")


def test_f5_smoke_keeps_the_strict_contract_for_every_other_kind() -> None:
    chat = {"kind": "gguf_chat"}
    assert VALIDATE._smoke_contract(chat, _record("OK", "ok", probe="gguf_chat")) == "contract"
    assert VALIDATE._smoke_contract(chat, _record("Sorry", "ok", probe="gguf_chat")) is None


# F4: a redirect from the loopback peer is an error, and its target is never requested.


class _RedirectStub(BaseHTTPRequestHandler):
    status = 307
    location = ""
    hits: list[str] = []

    def do_GET(self) -> None:  # noqa: N802
        self._answer()

    def do_POST(self) -> None:  # noqa: N802
        self._answer()

    def _answer(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.rfile.read(length)
        self.hits.append(f"{self.command} {self.path}")
        self.send_response(self.status)
        self.send_header("Location", self.location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *_args: object) -> None:
        return


def _redirecting(status: int, location: str) -> tuple[ThreadingHTTPServer, str]:
    handler = type(
        "RedirectHandler", (_RedirectStub,), {"status": status, "location": location, "hits": []}
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


# The stdlib refuses a 307/308 for POST but follows 301/302/303 for POST (as a GET) and every
# redirect for GET, so the cases cover each arm that is actually followed.
@pytest.mark.parametrize(
    "method, status",
    [("POST", 301), ("POST", 302), ("POST", 303), ("POST", 307), ("GET", 307), ("GET", 308)],
)
def test_f4_a_redirect_is_an_error_and_its_target_is_never_requested(
    method: str, status: int
) -> None:
    # The Location target is a second loopback stub: it stands in for a non-loopback host, which a
    # test must not dial. If the client follows the redirect, the target records the request.
    target, target_url = _serve(
        {
            ("POST", "/v1/chat/completions"): (200, {"choices": [{"message": {"content": "OK"}}]}),
            ("GET", "/running"): (200, {"running": []}),
        }
    )
    redirector, base_url = _redirecting(status, f"{target_url}/v1/chat/completions")
    path = "/v1/chat/completions" if method == "POST" else "/running"
    try:
        code, _text, _error, _elapsed = VALIDATE._http(
            method, f"{base_url}{path}", {"model": "a"} if method == "POST" else None, 5
        )
        target_hits = list(target.RequestHandlerClass.hits)
    finally:
        redirector.shutdown()
        target.shutdown()
    assert target_hits == []
    assert code == status


# F5: the higher of the database label and the CVSS band governs; the label stands without a vector.

CVSS_LOW = "CVSS:3.1/AV:N/AC:H/PR:H/UI:R/S:U/C:L/I:N/A:N"


def test_f5_a_low_label_with_a_critical_cvss_vector_is_critical() -> None:
    record = {
        "id": "GHSA-q",
        "aliases": [],
        "database_specific": {"severity": "LOW"},
        "severity": [{"type": "CVSS_V3", "score": CVSS_CRITICAL}],
    }
    assert OSV._severity_of(record) == "CRITICAL"


def test_f5_the_higher_rating_governs_and_the_label_stands_without_a_vector() -> None:
    high_label = {
        "database_specific": {"severity": "HIGH"},
        "severity": [{"type": "CVSS_V3", "score": CVSS_LOW}],
    }
    assert OSV._severity_of(high_label) == "HIGH"
    label_only = {"database_specific": {"severity": "MODERATE"}}
    assert OSV._severity_of(label_only) == "MODERATE"
    # Round 6 (U2): a malformed v3 vector makes the record UNRATED, so the LOW label no longer stands.
    uncomputable = {
        "database_specific": {"severity": "LOW"},
        "severity": [{"type": "CVSS_V3", "score": "not a vector"}],
    }
    assert OSV._severity_of(uncomputable) == "UNRATED"


def test_f5_osv_check_exits_3_for_a_low_label_on_a_critical_vector(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = {
        "id": "GHSA-q",
        "aliases": [],
        "database_specific": {"severity": "LOW"},
        "severity": [{"type": "CVSS_V3", "score": CVSS_CRITICAL}],
    }
    fake = _FakeOsv(vulns={"somelib==1.0.0": ["GHSA-q"]}, records={"GHSA-q": record})
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake) == 3
    assert "CRITICAL" in capsys.readouterr().out


# F6: the header stamps the blob git holds at --source-ref, and refuses a copy that differs from it.


def _git_blob_of(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def _fresh_render() -> ModuleType:
    """A private copy of the render module, so a test can patch the git lookup without the shared one."""
    return _load("render_deploy_config_f6", LLAMA_SWAP / "render_deploy_config.py")


def test_f6_refuses_when_git_cannot_be_called(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    render = _fresh_render()

    def no_git(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr("subprocess.run", no_git)
    out = tmp_path / "out.yaml"
    code = render.main(
        [
            "--source",
            str(FIXTURES / "render_no_aria.yaml"),
            "--source-ref",
            "a" * 40 + ":docker/llama-swap/config.yaml",
            "--out",
            str(out),
        ]
    )
    assert code == 5
    assert not out.exists()


def test_f6_refuses_a_copy_whose_bytes_differ_from_the_blob_git_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    render = _fresh_render()
    source = FIXTURES / "render_no_aria.yaml"
    clean_blob = _git_blob_of(b"the committed bytes, not this file\n")
    monkeypatch.setattr(render, "_git_blob", lambda _ref, _source: clean_blob, raising=False)
    out = tmp_path / "out.yaml"
    code = render.main(
        [
            "--source",
            str(source),
            "--source-ref",
            "b" * 40 + ":render_no_aria.yaml",
            "--out",
            str(out),
        ]
    )
    assert code == 5
    assert not out.exists()


def test_f6_stamps_the_blob_git_names_when_the_copy_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    render = _fresh_render()
    source = FIXTURES / "render_no_aria.yaml"
    git_blob = _git_blob_of(source.read_bytes())
    monkeypatch.setattr(render, "_git_blob", lambda _ref, _source: git_blob, raising=False)
    out = tmp_path / "out.yaml"
    code = render.main(
        [
            "--source",
            str(source),
            "--source-ref",
            "c" * 40 + ":render_no_aria.yaml",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert f"blob {git_blob}" in out.read_text(encoding="utf-8").splitlines()[1]


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not on PATH")
def test_f6_with_real_git_a_modified_copy_is_refused(tmp_path: Path) -> None:
    render = _fresh_render()
    repo = tmp_path / "repo"
    repo.mkdir()
    cfg = repo / "cfg.yaml"
    cfg.write_bytes((FIXTURES / "render_no_aria.yaml").read_bytes())
    git = [
        "git",
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "-c",
        "commit.gpgsign=false",
    ]
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run([*git, "add", "cfg.yaml"], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "fixture"], cwd=repo, check=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    ref = f"{sha}:cfg.yaml"

    clean_out = tmp_path / "clean.yaml"
    assert render.main(["--source", str(cfg), "--source-ref", ref, "--out", str(clean_out)]) == 0
    assert f"blob {_git_blob_of(cfg.read_bytes())}" in clean_out.read_text(encoding="utf-8")

    cfg.write_bytes(cfg.read_bytes() + b"# a local edit the ref does not hold\n")
    dirty_out = tmp_path / "dirty.yaml"
    assert render.main(["--source", str(cfg), "--source-ref", ref, "--out", str(dirty_out)]) == 5
    assert not dirty_out.exists()


# ---------------------------------------------------------------------------
# Phase 1 review fixes, round 3. Each block names the finding it pins.
# ---------------------------------------------------------------------------


# R1: a run that lists no model, against one that does, is UNKNOWN (exit 5), in either order.


@pytest.mark.parametrize("empty_side", ["old", "new"])
def test_r1_one_empty_run_against_a_populated_run_is_unknown(
    empty_side: str, tmp_path: Path
) -> None:
    ocr_array = json.dumps([{"text": "Notepad"}])
    populated = _run_doc({"paddleocr": _probed(["ocr_runner"], [_record(ocr_array, "notepad")])})
    empty = _run_doc({}, listed=[])
    old, new = (empty, populated) if empty_side == "old" else (populated, empty)
    with pytest.raises(VALIDATE.Refusal) as refusal:
        VALIDATE.compare_docs(old, new)
    assert refusal.value.code == 5
    assert VALIDATE.main(["compare", *_write_pair(tmp_path, old, new)]) == 5


# R2: the base score is read from any valid 3.x vector; temporal and environmental metrics
# neither hide it nor make the vector invalid.


@pytest.mark.parametrize(
    "suffix",
    [
        "/E:P",
        "/E:F/RL:O/RC:C",
        "/CR:H/IR:H/AR:H",
        "/MAV:N/MAC:L/MPR:N/MUI:N/MS:U/MC:H/MI:H/MA:H",
    ],
)
def test_r2_temporal_and_environmental_metrics_do_not_hide_a_critical_base_score(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vector = CVSS_CRITICAL + suffix
    record = {
        "id": "GHSA-t",
        "aliases": [],
        "database_specific": {"severity": "LOW"},
        "severity": [{"type": "CVSS_V3", "score": vector}],
    }
    assert OSV._cvss3_base(vector) == 9.8
    # The higher of the LOW label and the CRITICAL base band governs.
    assert OSV._severity_of(record) == "CRITICAL"
    fake = _FakeOsv(vulns={"somelib==1.0.0": ["GHSA-t"]}, records={"GHSA-t": record})
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake) == 3
    assert "CRITICAL" in capsys.readouterr().out


def test_r2_a_vector_missing_a_base_metric_is_unscorable_so_unrated() -> None:
    # No A metric, so the vector is invalid. Round 6 (U2) changed what that means: the entry is an
    # unscorable severity, so the record is UNRATED and the LOW label does not stand alone.
    vector = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/E:P"
    assert OSV._cvss3_base(vector) is None
    record = {
        "database_specific": {"severity": "LOW"},
        "severity": [{"type": "CVSS_V3", "score": vector}],
    }
    assert OSV._severity_of(record) == "UNRATED"


# R3: when neither side places the element in the box, the probe is UNTESTED, never PASS.


def test_r3_both_answers_missing_the_box_are_judged_by_parity() -> None:
    kind = PROBES["kinds"]["ground_click_vga"]
    miss = _record("<point>100 100</point>", "just_once")
    assert VALIDATE.judge_case(kind, miss, _record("<point>100 100</point>", "just_once")) == (
        "PASS"
    )
    assert VALIDATE.judge_case(kind, miss, _record("<point>100 140</point>", "just_once")) == (
        "DIFF"
    )


# R4: smoke's trailing unload is instance-wide, and the smoke docstring says so.


def test_r4_the_smoke_docstring_names_the_instance_wide_unload() -> None:
    doc = VALIDATE._cmd_smoke.__doc__ or ""
    assert "instance-wide" in doc
    assert "/unload" in doc


# R5: an explicit null qontinui_capability is still a capability, and is refused without allow.


def test_r5_an_explicit_null_capability_is_refused_with_exit_4(tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    entry = {
        "cmd": "llama-server --host 127.0.0.1 --port 1",
        "metadata": {"qontinui_capability": None},
    }
    source.write_text(yaml.safe_dump({"models": {"m": entry}}), encoding="utf-8")
    out = tmp_path / "out.yaml"
    assert RENDER.main(["--source", str(source), "--source-ref", "fixture", "--out", str(out)]) == 4
    assert not out.exists()


# R6: a plain scalar that YAML 1.1 and 1.2 read differently is refused (exit 5); quoted ones render.


@pytest.mark.parametrize("scalar", ["yes", "off", "0755"])
def test_r6_a_plain_yaml11_only_scalar_is_refused_with_exit_5(scalar: str, tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        f"models:\n  m:\n    cmd: llama-server --host 127.0.0.1 --port 1\n    flag: {scalar}\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.yaml"
    assert RENDER.main(["--source", str(source), "--source-ref", "fixture", "--out", str(out)]) == 5
    assert not out.exists()


def test_r6_a_quoted_yes_still_renders(tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        "models:\n  m:\n    cmd: llama-server --host 127.0.0.1 --port 1\n    flag: 'yes'\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.yaml"
    assert RENDER.main(["--source", str(source), "--source-ref", "fixture", "--out", str(out)]) == 0
    assert yaml.safe_load(out.read_text(encoding="utf-8"))["models"]["m"]["flag"] == "yes"


def test_r6_the_committed_config_still_renders(tmp_path: Path) -> None:
    out = tmp_path / "out.yaml"
    code = RENDER.main(
        [
            "--source",
            str(REPO_CONFIG),
            "--source-ref",
            "fixture",
            "--allow-capability",
            "qontinui-imagegen",
            "--out",
            str(out),
        ]
    )
    assert code == 0


# R7: a NEW reload over 300 s that answered is LATENCY even when OLD has no measurement.


def test_r7_a_new_reload_over_300s_with_no_old_measurement_is_latency() -> None:
    ocr_array = json.dumps([{"text": "Notepad"}])
    old_entry = _probed(["ocr_runner"], [_record(ocr_array, "notepad")], reload_s=None)
    new_entry = _probed(["ocr_runner"], [_record(ocr_array, "notepad")], reload_s=900.0)
    new_entry["reload"] = _record(ocr_array, "notepad")
    old, new = _run_doc({"paddleocr": old_entry}), _run_doc({"paddleocr": new_entry})
    assert VALIDATE.compare_docs(old, new)["entries"]["paddleocr"]["verdict"] == "LATENCY"


def test_r7_a_new_reload_no_slower_than_old_is_not_latency() -> None:
    ocr_array = _ocr_answer(*PROBES["kinds"]["ocr_runner"]["expected"])
    old_entry = _probed(["ocr_runner"], [_record(ocr_array, "notepad")], reload_s=1000.0)
    new_entry = _probed(["ocr_runner"], [_record(ocr_array, "notepad")], reload_s=900.0)
    new_entry["reload"] = _record(ocr_array, "notepad")
    old, new = _run_doc({"paddleocr": old_entry}), _run_doc({"paddleocr": new_entry})
    assert VALIDATE.compare_docs(old, new)["entries"]["paddleocr"]["verdict"] == "PASS"


# R8: the UI-TARS parity branch reads only `Action: click(x, y)` and runs the contract on NEW.


def test_r8_uitars_new_prose_with_matching_numbers_is_not_pass() -> None:
    kind = PROBES["kinds"]["ground_click_uitars"]
    old = _record("Action: click(1700, 985)", "notepad_option")
    prose = _record("The button is near 1700, 985 on the screen.", "notepad_option")
    assert VALIDATE.judge_case(kind, old, prose) == "FAIL"


def test_r8_uitars_old_prose_is_untested_not_a_baseline() -> None:
    kind = PROBES["kinds"]["ground_click_uitars"]
    prose = _record("The button is near 1700, 985 on the screen.", "notepad_option")
    new = _record("Action: click(1700, 985)", "notepad_option")
    assert VALIDATE.judge_case(kind, prose, new) == "UNTESTED"


# R9: an HTTPException from the instance is UNKNOWN (exit 5); smoke still sends its unload.


def _malformed_post(self: BaseHTTPRequestHandler) -> None:
    """Answers a POST with bytes that are not an HTTP status line, so the client raises."""
    length = int(self.headers.get("Content-Length", "0"))
    self.rfile.read(length)
    self.hits.append(f"POST {self.path}")
    self.wfile.write(b"NOT-AN-HTTP-STATUS-LINE\r\n\r\n")


def _serve_malformed_post(routes: dict[tuple[str, str], Any]) -> tuple[ThreadingHTTPServer, str]:
    handler = type(
        "Malformed", (_Stub,), {"routes": routes, "hits": [], "do_POST": _malformed_post}
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_r9_smoke_exits_5_on_an_http_exception_and_still_unloads() -> None:
    server, url = _serve_malformed_post(
        {("GET", "/running"): (200, {"running": []}), ("GET", "/unload"): (200, {})}
    )
    try:
        code = VALIDATE.main(
            [
                "smoke",
                "--base-url",
                url,
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--entries",
                "a",
            ]
        )
        hits = list(server.RequestHandlerClass.hits)
    finally:
        server.shutdown()
    assert code == 5
    assert "GET /unload" in hits


def test_r9_run_exits_5_on_an_http_exception_and_writes_nothing(tmp_path: Path) -> None:
    side, side_url = _serve_malformed_post(
        {
            ("GET", "/v1/models"): (200, {"data": [{"id": "a"}]}),
            ("GET", "/running"): (200, {"running": []}),
            ("GET", "/unload"): (200, {}),
        }
    )
    live, live_url = _serve({("GET", "/running"): (200, {"running": []})})
    out = tmp_path / "out.json"
    try:
        code = VALIDATE.main(
            [
                "run",
                "--base-url",
                side_url,
                "--live-url",
                live_url,
                "--label",
                "malformed",
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--out",
                str(out),
            ]
        )
    finally:
        side.shutdown()
        live.shutdown()
    assert code == 5
    assert not out.exists()


def test_r9_osv_an_http_exception_is_unknown_exit_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Truncated:
        def open(self, *_args: object, **_kwargs: object) -> None:
            raise http.client.IncompleteRead(b"partial")

    # The client sends through the module's opener (S5), so that is the seam a stub replaces.
    monkeypatch.setattr(OSV, "_OPENER", _Truncated())
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))]) == 5


# R10: --out may not be the --source file; refused before anything is written.


def test_r10_render_refuses_an_out_that_is_the_source(tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_bytes((FIXTURES / "render_no_aria.yaml").read_bytes())
    before = source.read_bytes()
    code = RENDER.main(["--source", str(source), "--source-ref", "fixture", "--out", str(source)])
    assert code == 2
    assert source.read_bytes() == before


# ---------------------------------------------------------------------------
# Round 4 review fixes (S1-S5). Each test names the finding it pins.
# ---------------------------------------------------------------------------


# S1: a plain scalar that PyYAML resolves as a number or bool, and that YAML 1.2 reads differently
# (an underscore, a sexagesimal form, a leading-zero integer, or a YAML 1.1-only bool word), is refused.


@pytest.mark.parametrize("scalar", ["1_000.5", "190:20:30.15", "0755", "yes", "off"])
def test_s1_render_refuses_a_yaml11_only_plain_scalar(scalar: str, tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        f"models:\n  m:\n    cmd: llama-server --host 127.0.0.1 --port 1\n    ttl: {scalar}\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.yaml"
    code = RENDER.main(["--source", str(source), "--source-ref", "fixture", "--out", str(out)])
    assert code == 5
    assert not out.exists()


def test_s1_render_keeps_quoted_and_plain_safe_scalars(tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        "models:\n"
        "  m:\n"
        "    cmd: llama-server --host 127.0.0.1 --port 1\n"
        '    ttl: "1_000.5"\n'
        "    ratio: 0.5\n"
        "    port: 5800\n"
        "    name: my_model_name\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.yaml"
    code = RENDER.main(["--source", str(source), "--source-ref", "fixture", "--out", str(out)])
    assert code == 0
    assert yaml.safe_load(out.read_text(encoding="utf-8"))["models"]["m"]["ttl"] == "1_000.5"


# S2: smoke's answered check uses the probe's own contract, so a 200 that breaks it is exit 3.


def test_s2_smoke_exits_3_when_gguf_chat_answers_without_the_contract() -> None:
    server, url = _serve(
        {
            ("GET", "/running"): (200, {"running": []}),
            ("GET", "/unload"): (200, {}),
            ("POST", "/v1/chat/completions"): (
                200,
                {"choices": [{"message": {"content": "Sorry, I cannot"}}]},
            ),
        }
    )
    try:
        code = VALIDATE.main(
            [
                "smoke",
                "--base-url",
                url,
                "--probes",
                str(FIXTURES / "probes_stub.json"),
                "--entries",
                "a",
            ]
        )
    finally:
        server.shutdown()
    assert code == 3


# S3: gguf_upstream needs a non-empty string content; an empty or non-string one is no answer.


@pytest.mark.parametrize("body", ['{"content": ""}', '{"content": "   "}', '{"content": 3}'])
def test_s3_gguf_upstream_empty_or_non_string_content_is_not_a_contract_answer(body: str) -> None:
    kind = PROBES["kinds"]["gguf_upstream"]
    assert VALIDATE._contract(kind, _record(body, "x", probe="gguf_upstream")) is False


def test_s3_gguf_upstream_pass_is_impossible_with_empty_content() -> None:
    kind = PROBES["kinds"]["gguf_upstream"]
    good = _record('{"content": "Hello"}', "x", probe="gguf_upstream")
    empty = _record('{"content": ""}', "x", probe="gguf_upstream")
    assert VALIDATE.judge_case(kind, good, empty) == "FAIL"
    assert VALIDATE.judge_case(kind, good, good) == "PASS"


# S4: --accept strips the id as well as the reason, so a padded id matches its finding.


def test_s4_accept_matches_a_finding_whose_id_is_padded_with_spaces(tmp_path: Path) -> None:
    fake = _FakeOsv(
        vulns={"somelib==1.0.0": ["GHSA-y"]},
        records={
            "GHSA-y": {"id": "GHSA-y", "aliases": [], "database_specific": {"severity": "HIGH"}}
        },
    )
    reqs = _requirements(tmp_path, "somelib==1.0.0\n")
    assert OSV.main([str(reqs), "--accept", "GHSA-y =reviewed"], client=fake) == 0
    assert OSV.main([str(reqs), "--accept", "  =reviewed"], client=fake) == 2


# S5: the OSV client never follows a redirect and ignores proxy env vars: a 3xx is UNKNOWN.


def test_s5_osv_does_not_follow_a_redirect_and_exits_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    second, second_url = _serve(
        {
            ("GET", "/v1/query"): (200, {"vulns": []}),
            ("POST", "/v1/query"): (200, {"vulns": []}),
        }
    )
    first, first_url = _serve(
        {("POST", "/v1/query"): (302, {}, {"Location": f"{second_url}/v1/query"})}
    )
    monkeypatch.setattr(OSV, "OSV_API", f"{first_url}/v1")
    try:
        code = OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))])
        second_hits = list(second.RequestHandlerClass.hits)
    finally:
        first.shutdown()
        second.shutdown()
    assert code == 5
    assert second_hits == []


# ---------------------------------------------------------------------------
# Phase 1 review round 5. Each test names the finding it pins (T1-T7).
# ---------------------------------------------------------------------------


def _render_main(source: Path, tmp_path: Path, *extra: str) -> int:
    return RENDER.main(
        [
            "--source",
            str(source),
            "--source-ref",
            "fixture",
            "--out",
            str(tmp_path / "out.yaml"),
            *extra,
        ]
    )


# T1: every upstream URL field is loopback, not only cmd.


def test_t1_render_refuses_a_non_loopback_proxy_with_a_loopback_cmd(tmp_path: Path) -> None:
    assert _render_main(FIXTURES / "render_non_loopback_proxy.yaml", tmp_path) == 5
    assert not (tmp_path / "out.yaml").exists()


def test_t1_render_still_accepts_loopback_proxies(tmp_path: Path) -> None:
    assert _render_main(FIXTURES / "render_no_aria.yaml", tmp_path) == 0


@pytest.mark.parametrize(
    "proxy",
    [
        "http://192.168.8.192:${PORT}",
        "http://localhost:${PORT}",
        "http://0.0.0.0:${PORT}",
        "http://127.0.0.1.example.com:${PORT}",
        "http://127.0.0.1:8080@192.168.8.192",
        "https://127.0.0.1:${PORT}",
    ],
)
def test_t1_check_entries_refuses_each_non_loopback_proxy(proxy: str) -> None:
    models = {"m": {"cmd": "srv --host 127.0.0.1 --port ${PORT}", "proxy": proxy}}
    with pytest.raises(RENDER.Refusal) as info:
        RENDER._check_entries(models, set())
    assert info.value.code == 5


# T2: a duplicate key in one mapping is refused, not silently resolved to its last value.


def test_t2_render_refuses_a_duplicate_cmd_key_with_exit_5(tmp_path: Path) -> None:
    assert _render_main(FIXTURES / "render_duplicate_cmd.yaml", tmp_path) == 5
    assert not (tmp_path / "out.yaml").exists()


# T3: an impossible ignore date is a refused argument (exit 2), not an uncaught traceback.


def test_t3_osv_refuses_an_impossible_ignore_date_with_exit_2(tmp_path: Path) -> None:
    fake = _FakeOsv(
        vulns={"somelib==1.0.0": ["GHSA-z"]},
        records={
            "GHSA-z": {"id": "GHSA-z", "aliases": [], "database_specific": {"severity": "HIGH"}}
        },
    )
    ignore = tmp_path / "bad.ignore"
    ignore.write_text("GHSA-z exp:2026-02-30  # no such day\n", encoding="utf-8")
    code = OSV.main(
        [str(_requirements(tmp_path, "somelib==1.0.0\n")), "--ignore-file", str(ignore)],
        client=fake,
    )
    assert code == 2


# T4: a vuln id is one path segment: a "/" or "?" in it is percent-encoded, not a path or query.


class _CannedResponse:
    def __enter__(self) -> _CannedResponse:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self, size: int = -1) -> bytes:
        return b'{"id": "X"}'


class _RecordingOpener:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def open(self, request: Any, timeout: float | None = None) -> _CannedResponse:
        self.urls.append(request.full_url)
        return _CannedResponse()


def test_t4_vuln_id_is_percent_encoded_in_the_request_path(monkeypatch: pytest.MonkeyPatch) -> None:
    opener = _RecordingOpener()
    monkeypatch.setattr(OSV, "_OPENER", opener)
    OSV.OsvClient().vuln("GHSA-a/b?c=d")
    assert opener.urls == [f"{OSV.OSV_API}/vulns/GHSA-a%2Fb%3Fc%3Dd"]


# T5: an --adjudicated id with a space before "=" is stored under the stripped id it matches.


def test_t5_adjudication_with_a_space_before_equals_matches_the_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ocr_array = json.dumps([{"text": "Notepad"}])
    old = _run_doc({"paddleocr": _probed(["ocr_runner"], [_record(ocr_array, "notepad")])})
    new = _run_doc({"paddleocr": _skipped_entry()})
    pair = _write_pair(tmp_path, old, new)
    assert VALIDATE.main(["compare", *pair, "--adjudicated", "paddleocr =reason"]) == 0
    assert "[adjudicated: reason]" in capsys.readouterr().out


# T6: a probe id defined differently on the two sides is refused, and with the flag each side is
# judged under its own definition.


def _with_max_tokens(max_tokens: int) -> dict[str, Any]:
    doc = json.loads(json.dumps(PROBES))
    doc["kinds"]["ocr_runner"]["max_tokens"] = max_tokens
    return doc


def _ocr_pair_with_definitions(old_probes: dict[str, Any], new_probes: dict[str, Any]) -> dict:
    ocr_array = json.dumps([{"text": "Notepad"}])
    entry = _probed(["ocr_runner"], [_record(ocr_array, "notepad")])
    old = {**_run_doc({"paddleocr": entry}), "probes": old_probes}
    new = {**_run_doc({"paddleocr": json.loads(json.dumps(entry))}), "probes": new_probes}
    return {"old": old, "new": new}


def test_t6_a_differing_probe_definition_is_refused_exit_5_without_the_flag(
    tmp_path: Path,
) -> None:
    base = PROBES["kinds"]["ocr_runner"]["max_tokens"]
    pair = _ocr_pair_with_definitions(_with_max_tokens(base), _with_max_tokens(base + 1))
    assert VALIDATE.main(["compare", *_write_pair(tmp_path, pair["old"], pair["new"])]) == 5


def test_t6_with_the_flag_each_side_is_judged_under_its_own_definition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = PROBES["kinds"]["ocr_runner"]["max_tokens"]
    pair = _ocr_pair_with_definitions(_with_max_tokens(base), _with_max_tokens(base + 1))
    seen: list[tuple[dict[str, Any], dict[str, Any] | None]] = []

    def stub(old_kind: dict[str, Any], old_rec: Any, new_rec: Any, new_kind: Any = None) -> str:
        seen.append((old_kind, new_kind))
        return "PASS"

    monkeypatch.setattr(VALIDATE, "judge_case", stub)
    args = ["compare", *_write_pair(tmp_path, pair["old"], pair["new"]), "--allow-probe-mismatch"]
    VALIDATE.main(args)
    assert len(seen) == 1
    old_kind, new_kind = seen[0]
    assert old_kind["max_tokens"] == base
    assert new_kind is not None and new_kind["max_tokens"] == base + 1


def test_t6_with_the_flag_differing_definitions_are_not_a_silent_pass(tmp_path: Path) -> None:
    # Two definitions ask different things, so the answers are not compared across them: the
    # entry is UNTESTED, which blocks unless adjudicated.
    base = PROBES["kinds"]["ocr_runner"]["max_tokens"]
    pair = _ocr_pair_with_definitions(_with_max_tokens(base), _with_max_tokens(base + 1))
    code = VALIDATE.main(
        ["compare", *_write_pair(tmp_path, pair["old"], pair["new"]), "--allow-probe-mismatch"]
    )
    assert code == 3


# T7: unreadable or unparseable run files, and an unknown probe id, each exit with a typed code.


def test_t7_compare_exits_5_on_an_unreadable_run(tmp_path: Path) -> None:
    present = tmp_path / "present.json"
    present.write_text("{}", encoding="utf-8")
    assert VALIDATE.main(["compare", str(tmp_path / "missing.json"), str(present)]) == 5


def test_t7_compare_exits_5_on_an_unparseable_or_non_run_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert VALIDATE.main(["compare", str(bad), str(bad)]) == 5
    listing = tmp_path / "listing.json"
    listing.write_text("[]", encoding="utf-8")
    assert VALIDATE.main(["compare", str(listing), str(listing)]) == 5


def test_t7_run_exits_2_when_the_probes_file_names_an_undefined_probe(tmp_path: Path) -> None:
    probes = json.loads(json.dumps(PROBES))
    probes["entries"] = {"paddleocr": ["no_such_probe"]}
    probes_path = tmp_path / "probes.json"
    probes_path.write_text(json.dumps(probes), encoding="utf-8")
    code = VALIDATE.main(
        [
            "run",
            "--base-url",
            "http://127.0.0.1:1",
            "--live-url",
            "http://127.0.0.1:2",
            "--label",
            "t",
            "--probes",
            str(probes_path),
            "--out",
            str(tmp_path / "out.json"),
        ]
    )
    assert code == 2


def test_t7_run_entry_refuses_an_unknown_probe_id_with_exit_2() -> None:
    with pytest.raises(VALIDATE.Refusal) as info:
        VALIDATE._run_entry(
            "http://127.0.0.1:1",
            "paddleocr",
            ["no_such_probe"],
            PROBES["kinds"],
            {},
            1.0,
            False,
        )
    assert info.value.code == 2


# ---------------------------------------------------------------------------
# Phase 1 review round 6. Each block names the finding it pins (U1-U7).
# ---------------------------------------------------------------------------


# U1: a NEW-only entry whose answered reload is over 300 s is LATENCY, and it blocks compare.


def test_u1_a_new_only_reload_over_300s_is_latency_and_compare_exits_3(tmp_path: Path) -> None:
    ocr_array = json.dumps([{"text": "Notepad"}])
    qwen = _probed(["ocr_runner"], [_record(ocr_array, "notepad")], reload_s=None)
    paddle = _probed(["ocr_runner"], [_record(ocr_array, "notepad")], reload_s=900.0)
    paddle["reload"] = _record(ocr_array, "notepad")
    old = _run_doc({"qwen": qwen})
    new = _run_doc({"qwen": qwen, "paddleocr": paddle})
    assert VALIDATE.compare_docs(old, new)["entries"]["paddleocr"]["verdict"] == "LATENCY"
    old_path, new_path = _write_pair(tmp_path, old, new)
    assert VALIDATE.main(["compare", old_path, new_path]) == 3


# U2: an unscorable severity vector present on a record makes that record UNRATED, whatever its
# label says, unless a CRITICAL or HIGH rating (label or scoreable band) governs upward.


def test_u2_a_low_label_with_a_cvss_v4_entry_is_unrated() -> None:
    record = {
        "database_specific": {"severity": "LOW"},
        "severity": [
            {
                "type": "CVSS_V4",
                "score": "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N",
            }
        ],
    }
    assert OSV._severity_of(record) == "UNRATED"


def test_u2_a_low_label_with_a_malformed_v3_vector_is_unrated() -> None:
    record = {
        "database_specific": {"severity": "LOW"},
        "severity": [{"type": "CVSS_V3", "score": "not a vector"}],
    }
    assert OSV._severity_of(record) == "UNRATED"


@pytest.mark.parametrize(
    "vector",
    [CVSS_CRITICAL + "/E", "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/E:P", None],
)
def test_u2_a_low_label_with_an_unscorable_v3_entry_is_unrated(vector: str | None) -> None:
    entry: dict[str, Any] = {"type": "CVSS_V3"}
    if vector is not None:
        entry["score"] = vector
    record = {"database_specific": {"severity": "LOW"}, "severity": [entry]}
    assert OSV._severity_of(record) == "UNRATED"


def test_u2_a_high_label_with_a_cvss_v4_vector_stays_high() -> None:
    record = {
        "database_specific": {"severity": "HIGH"},
        "severity": [
            {
                "type": "CVSS_V4",
                "score": "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N",
            }
        ],
    }
    assert OSV._severity_of(record) == "HIGH"


def test_u2_a_scoreable_critical_band_governs_over_an_unscorable_entry() -> None:
    record = {
        "database_specific": {"severity": "LOW"},
        "severity": [
            {
                "type": "CVSS_V4",
                "score": "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N",
            },
            {"type": "CVSS_V3", "score": CVSS_CRITICAL},
        ],
    }
    assert OSV._severity_of(record) == "CRITICAL"


def test_u2_osv_check_exits_4_for_a_low_label_with_a_cvss_v4_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record = {
        "id": "GHSA-v4",
        "aliases": [],
        "database_specific": {"severity": "LOW"},
        "severity": [
            {
                "type": "CVSS_V4",
                "score": "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N",
            }
        ],
    }
    fake = _FakeOsv(vulns={"somelib==1.0.0": ["GHSA-v4"]}, records={"GHSA-v4": record})
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake) == 4
    assert "UNRATED" in capsys.readouterr().out


def test_u2_an_alias_with_an_unscorable_entry_makes_the_finding_unrated(tmp_path: Path) -> None:
    fake = _FakeOsv(
        vulns={"somelib==1.0.0": ["PYSEC-u"]},
        records={
            "PYSEC-u": {
                "id": "PYSEC-u",
                "aliases": ["GHSA-u"],
                "database_specific": {"severity": "LOW"},
            },
            "GHSA-u": {
                "id": "GHSA-u",
                "aliases": ["PYSEC-u"],
                "severity": [{"type": "CVSS_V3", "score": "not a vector"}],
            },
        },
    )
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake) == 4


# U3: a plain scalar whose text differs from its canonical re-emission is refused with exit 5.


@pytest.mark.parametrize("scalar", ["1.10", "0x1F", ".5", "2001-12-14t21:59:43.10-05:00"])
def test_u3_a_plain_scalar_that_re_emits_differently_is_refused_with_exit_5(
    scalar: str, tmp_path: Path
) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        f"models:\n  m:\n    cmd: llama-server --host 127.0.0.1 --port 1\n    flag: {scalar}\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.yaml"
    assert RENDER.main(["--source", str(source), "--source-ref", "fixture", "--out", str(out)]) == 5
    assert not out.exists()


# U4: a URL-valued argument is refused as non-loopback by design, and the refusal says so.


def test_u4_a_url_argument_in_cmd_is_refused_and_named_as_a_url_argument(tmp_path: Path) -> None:
    models = {
        "m": {
            "cmd": "llama-server --host 127.0.0.1 --port 1 --hf-repo https://huggingface.co/x/y",
            "proxy": "http://127.0.0.1:${PORT}",
        }
    }
    with pytest.raises(RENDER.Refusal) as info:
        RENDER._check_entries(models, set())
    assert info.value.code == 5
    assert "URL-valued argument" in info.value.message


# U5: every listener flag must name loopback, not only --host.


@pytest.mark.parametrize("flag", ["--bind", "--listen", "--addr", "--host-ip"])
@pytest.mark.parametrize("form", ["{f} 192.168.8.192", "{f}=192.168.8.192:8080", "{f} 0.0.0.0"])
def test_u5_a_second_listener_flag_off_loopback_is_refused_with_exit_5(
    flag: str, form: str
) -> None:
    cmd = "srv --host 127.0.0.1 " + form.format(f=flag) + " --port 1"
    with pytest.raises(RENDER.Refusal) as info:
        RENDER._check_entries({"m": {"cmd": cmd}}, set())
    assert info.value.code == 5


def test_u5_a_loopback_listener_flag_is_accepted() -> None:
    RENDER._check_entries({"m": {"cmd": "srv --host 127.0.0.1 --bind 127.0.0.1 --port 1"}}, set())


def test_u5_render_refuses_a_bind_to_a_lan_address_beside_a_loopback_host(tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        "models:\n  m:\n    cmd: llama-server --host 127.0.0.1 --bind 192.168.8.192 --port 1\n",
        encoding="utf-8",
    )
    assert _render_main(source, tmp_path) == 5
    assert not (tmp_path / "out.yaml").exists()


# U6: every malformed input has a typed refusal, never a traceback.


@pytest.mark.parametrize(
    "content",
    [
        b"models: [unclosed\n",
        b"",
        b"models: [1, 2]\n",
        b"settings: {}\n",
        b"models:\n  m: just-a-string\n",
        b"\xff\xfe not utf-8\n",
    ],
    ids=[
        "unparseable",
        "empty",
        "models-not-a-mapping",
        "no-models",
        "entry-not-a-mapping",
        "not-utf8",
    ],
)
def test_u6_render_refuses_a_malformed_source_with_exit_5(content: bytes, tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_bytes(content)
    assert _render_main(source, tmp_path) == 5
    assert not (tmp_path / "out.yaml").exists()


def test_u6_render_refuses_an_unreadable_source_with_exit_5(tmp_path: Path) -> None:
    assert _render_main(tmp_path / "missing.yaml", tmp_path) == 5


def test_u6_osv_refuses_a_missing_requirements_file_with_exit_5(tmp_path: Path) -> None:
    fake = _FakeOsv(vulns={}, records={})
    assert OSV.main([str(tmp_path / "missing.txt")], client=fake) == 5


def test_u6_osv_refuses_an_unreadable_ignore_file_with_exit_5(tmp_path: Path) -> None:
    fake = _FakeOsv(vulns={}, records={})
    reqs = _requirements(tmp_path, "somelib==1.0.0\n")
    assert OSV.main([str(reqs), "--ignore-file", str(tmp_path)], client=fake) == 5


def test_u6_osv_refuses_a_non_utf8_ignore_file_with_exit_5(tmp_path: Path) -> None:
    fake = _FakeOsv(vulns={}, records={})
    reqs = _requirements(tmp_path, "somelib==1.0.0\n")
    ignore = tmp_path / "bad.ignore"
    ignore.write_bytes(b"\xff\xfe\n")
    assert OSV.main([str(reqs), "--ignore-file", str(ignore)], client=fake) == 5


@pytest.mark.parametrize(
    "reply",
    [{"vulns": [{"no_id": 1}]}, {"vulns": "nope"}],
    ids=["id-missing", "vulns-not-a-list"],
)
def test_u6_osv_a_malformed_query_reply_is_unknown_exit_5(
    reply: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(OSV.OsvClient, "_call", lambda self, method, path, body: reply)
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))]) == 5


@pytest.mark.parametrize(
    "record",
    [{"id": "GHSA-m", "aliases": [1]}, {"id": "GHSA-m", "database_specific": "HIGH"}],
    ids=["alias-not-a-string", "database-specific-not-a-mapping"],
)
def test_u6_osv_a_malformed_vuln_record_is_unknown_exit_5(
    record: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def call(self: Any, method: str, path: str, body: Any) -> dict[str, Any]:
        return {"vulns": [{"id": "GHSA-m"}]} if path == "/query" else record

    monkeypatch.setattr(OSV.OsvClient, "_call", call)
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))]) == 5


def test_u6_compare_a_listed_id_with_no_record_is_unknown_exit_5(tmp_path: Path) -> None:
    ocr_array = json.dumps([{"text": "Notepad"}])
    qwen = _probed(["ocr_runner"], [_record(ocr_array, "notepad")])
    old = _run_doc({"qwen": qwen})
    new = _run_doc({"qwen": qwen}, listed=["qwen", "ghost"])
    old_path, new_path = _write_pair(tmp_path, old, new)
    assert VALIDATE.main(["compare", old_path, new_path]) == 5


@pytest.mark.parametrize(
    "doc",
    [
        {"entries": []},
        {"entries": {"qwen": "a string, not a record"}},
    ],
    ids=["entries-not-a-mapping", "entry-not-a-mapping"],
)
def test_u6_compare_a_malformed_run_file_is_unknown_exit_5(
    doc: dict[str, Any], tmp_path: Path
) -> None:
    run = {"probes": PROBES, "listed": ["qwen"], **doc}
    path = tmp_path / "run.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    assert VALIDATE.main(["compare", str(path), str(path)]) == 5


# U7: a sibling alias reachable only through another alias is fetched, and its rating counts.


class _SiblingOsv(_FakeOsv):
    """Counts the record fetches it serves, so a bound can be asserted."""

    def __init__(self, vulns: dict[str, list[str]], records: dict[str, dict[str, Any]]) -> None:
        super().__init__(vulns, records)
        self.fetched: list[str] = []

    def vuln(self, vuln_id: str) -> dict[str, Any]:
        self.fetched.append(vuln_id)
        return super().vuln(vuln_id)


def test_u7_a_sibling_reachable_only_through_an_alias_is_fetched_and_rated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _SiblingOsv(
        vulns={"somelib==1.0.0": ["PYSEC-1"]},
        records={
            "PYSEC-1": {
                "id": "PYSEC-1",
                "aliases": ["GHSA-x"],
                "database_specific": {"severity": "LOW"},
            },
            "GHSA-x": {"id": "GHSA-x", "aliases": ["PYSEC-2"], "database_specific": {}},
            "PYSEC-2": {
                "id": "PYSEC-2",
                "aliases": ["GHSA-x"],
                "database_specific": {"severity": "HIGH"},
            },
        },
    )
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake) == 3
    assert "PYSEC-2" in fake.fetched
    assert "HIGH" in capsys.readouterr().out


def test_u7_a_low_top_record_with_a_high_direct_alias_is_high(tmp_path: Path) -> None:
    fake = _SiblingOsv(
        vulns={"somelib==1.0.0": ["GHSA-top"]},
        records={
            "GHSA-top": {
                "id": "GHSA-top",
                "aliases": ["PYSEC-d"],
                "database_specific": {"severity": "LOW"},
            },
            "PYSEC-d": {"id": "PYSEC-d", "aliases": [], "database_specific": {"severity": "HIGH"}},
        },
    )
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake) == 3


def test_u7_an_alias_chain_that_never_ends_is_unknown_exit_5(tmp_path: Path) -> None:
    class _Chain(_FakeOsv):
        def vuln(self, vuln_id: str) -> dict[str, Any]:
            number = int(vuln_id.rsplit("-", 1)[1])
            return {
                "id": vuln_id,
                "aliases": [f"GHSA-{number + 1}"],
                "database_specific": {"severity": "LOW"},
            }

    fake = _Chain(vulns={"somelib==1.0.0": ["GHSA-0"]}, records={})
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake) == 5


# ---------------------------------------------------------------------------
# Phase 1 review round 7. Each test names the finding it pins (V1-V11).
# ---------------------------------------------------------------------------

OCR_EXPECTED: list[str] = PROBES["kinds"]["ocr_runner"]["expected"]


def _ocr_answer(*texts: str) -> str:
    return json.dumps([{"text": text} for text in texts])


# V1: inside an alias group, a record with no rating is UNRATED, never dropped.


def test_v1_a_moderate_alias_beside_an_unrated_alias_is_unrated_and_exits_4(
    tmp_path: Path,
) -> None:
    fake = _FakeOsv(
        vulns={"somelib==1.0.0": ["PYSEC-1"]},
        records={
            "PYSEC-1": {
                "id": "PYSEC-1",
                "aliases": ["GHSA-x"],
                "database_specific": {"severity": "MODERATE"},
            },
            "GHSA-x": {"id": "GHSA-x", "aliases": ["PYSEC-1"], "database_specific": {}},
        },
    )
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake) == 4


def test_v1_a_high_alias_still_governs_over_an_unrated_alias(tmp_path: Path) -> None:
    fake = _FakeOsv(
        vulns={"somelib==1.0.0": ["PYSEC-1"]},
        records={
            "PYSEC-1": {"id": "PYSEC-1", "aliases": ["GHSA-x"], "database_specific": {}},
            "GHSA-x": {
                "id": "GHSA-x",
                "aliases": ["PYSEC-1"],
                "database_specific": {"severity": "HIGH"},
            },
        },
    )
    assert OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))], client=fake) == 3


def test_v1_a_lone_record_with_no_rating_stays_unrated(tmp_path: Path) -> None:
    fake = _FakeOsv(
        vulns={"plainlib==2.0.0": ["PYSEC-9"]},
        records={"PYSEC-9": {"id": "PYSEC-9", "aliases": [], "database_specific": {}}},
    )
    assert OSV.main([str(_requirements(tmp_path, "plainlib==2.0.0\n"))], client=fake) == 4


# V2: a bind-ish flag (host, bind, listen, addr, address, ip, hostname, server) whose value is a
# foreign address or hostname is refused. 127.0.0.1 and localhost are the loopback values.


@pytest.mark.parametrize(
    "cmd",
    [
        "srv --host 127.0.0.1 --server-host 10.0.0.5 --port 1",
        "srv --host 127.0.0.1 --hostname 192.168.8.192 --port 1",
        "srv --host 127.0.0.1 --server-host=10.0.0.5 --port 1",
        "srv --host 127.0.0.1 --server-host box.lan --port 1",
        "srv --host 127.0.0.1 --server-host 10.0.0.5:8080 --port 1",
    ],
)
def test_v2_a_bind_ish_flag_naming_a_foreign_address_is_refused_with_exit_5(cmd: str) -> None:
    with pytest.raises(RENDER.Refusal) as info:
        RENDER._check_entries({"m": {"cmd": cmd}}, set())
    assert info.value.code == 5


@pytest.mark.parametrize(
    "cmd",
    [
        "srv --host 127.0.0.1 --server-host localhost --port 1",
        "srv --host 127.0.0.1 --seed 10 --port 1",
        "srv --host 127.0.0.1 --server-port 8080 --port 1",
        "srv --host 127.0.0.1 --port 1",
    ],
)
def test_v2_loopback_values_and_non_bind_flags_are_not_refused(cmd: str) -> None:
    RENDER._check_entries({"m": {"cmd": cmd}}, set())


def test_v2_render_refuses_a_hostname_flag_naming_a_lan_address(tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        "models:\n  m:\n    cmd: srv --host 127.0.0.1 --hostname 192.168.8.192 --port 1\n",
        encoding="utf-8",
    )
    assert _render_main(source, tmp_path) == 5
    assert not (tmp_path / "out.yaml").exists()


# V3: every string value holding "://" is loopback-checked at any depth, not only top-level fields.


def test_v3_a_lan_url_nested_under_env_is_refused_with_exit_5(tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "m": {
                        "cmd": "srv --host 127.0.0.1 --port 1",
                        "env": {"UPSTREAM": "http://192.168.8.192:9"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert _render_main(source, tmp_path) == 5
    assert not (tmp_path / "out.yaml").exists()


def test_v3_a_loopback_url_nested_under_env_renders(tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "m": {
                        "cmd": "srv --host 127.0.0.1 --port 1",
                        "env": {"UPSTREAM": "http://127.0.0.1:9"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert _render_main(source, tmp_path) == 0


@pytest.mark.parametrize(
    "env",
    [{"LIST": ["http://localhost:9"]}, {"DEEP": {"x": {"y": "https://127.0.0.1:9"}}}],
)
def test_v3_check_entries_refuses_a_non_loopback_url_at_any_depth(env: dict) -> None:
    models = {"m": {"cmd": "srv --host 127.0.0.1 --port 1", "env": env}}
    with pytest.raises(RENDER.Refusal) as info:
        RENDER._check_entries(models, set())
    assert info.value.code == 5


# V4: a port out of range, or any scheme but http, is refused with exit 2 and no traceback.


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:99999", "https://127.0.0.1:8100", "ftp://127.0.0.1:8100"]
)
def test_v4_check_loopback_refuses_a_bad_port_or_scheme_with_exit_2(url: str) -> None:
    with pytest.raises(VALIDATE.Refusal) as info:
        VALIDATE._check_loopback("--base-url", url)
    assert info.value.code == 2


def test_v4_smoke_with_an_out_of_range_port_exits_2_not_a_traceback() -> None:
    code = VALIDATE.main(
        [
            "smoke",
            "--base-url",
            "http://127.0.0.1:99999",
            "--probes",
            str(PROBES_PATH),
            "--entries",
            "paddleocr",
        ]
    )
    assert code == 2


def test_v4_check_loopback_accepts_the_http_loopback_literal() -> None:
    VALIDATE._check_loopback("--base-url", "http://127.0.0.1:8101")


# V5: the entry id is one percent-encoded path segment in the upstream route.


def test_v5_an_entry_id_with_query_or_fragment_characters_is_percent_encoded() -> None:
    kind = PROBES["kinds"]["gguf_upstream"]
    case_id, case = next(iter(kind["cases"].items()))
    assert case_id
    path, _body = VALIDATE._request("a?b#c", kind, case, {})
    assert path == "/upstream/a%3Fb%23c/completion"


# V6: a probe kind with no cases is refused at probes load, before any instance is contacted.


@pytest.mark.parametrize("cases", [{}, None], ids=["empty", "missing"])
def test_v6_a_probe_kind_with_no_cases_is_refused_at_load_with_exit_2(
    cases: dict | None, tmp_path: Path
) -> None:
    doc = json.loads(json.dumps(PROBES))
    if cases is None:
        del doc["kinds"]["gguf_chat"]["cases"]
    else:
        doc["kinds"]["gguf_chat"]["cases"] = cases
    path = tmp_path / "probes.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(VALIDATE.Refusal) as info:
        VALIDATE._load_probes(path)
    assert info.value.code == 2


# V7: an OCR probe passes only when OLD found every expected string and NEW still has them all.


def test_v7_ocr_passes_when_old_found_every_expected_string_and_new_keeps_them() -> None:
    kind = PROBES["kinds"]["ocr_runner"]
    old = _record(_ocr_answer(*OCR_EXPECTED), "notepad")
    assert VALIDATE.judge_case(kind, old, _record(_ocr_answer(*OCR_EXPECTED), "notepad")) == "PASS"


def test_v7_ocr_old_matching_one_of_three_is_untested_even_if_new_matches_all() -> None:
    kind = PROBES["kinds"]["ocr_runner"]
    old = _record(_ocr_answer(OCR_EXPECTED[0]), "notepad")
    new = _record(_ocr_answer(*OCR_EXPECTED), "notepad")
    assert VALIDATE.judge_case(kind, old, new) == "UNTESTED"


def test_v7_ocr_old_matching_all_three_and_new_matching_one_is_fail() -> None:
    kind = PROBES["kinds"]["ocr_runner"]
    old = _record(_ocr_answer(*OCR_EXPECTED), "notepad")
    new = _record(_ocr_answer(OCR_EXPECTED[0]), "notepad")
    assert VALIDATE.judge_case(kind, old, new) == "FAIL"


def test_v7_the_untested_detail_names_the_strings_old_did_not_find() -> None:
    old = _run_doc(
        {"paddleocr": _probed(["ocr_runner"], [_record(_ocr_answer(OCR_EXPECTED[0]), "notepad")])}
    )
    new = _run_doc(
        {"paddleocr": _probed(["ocr_runner"], [_record(_ocr_answer(*OCR_EXPECTED), "notepad")])}
    )
    report = VALIDATE.compare_docs(old, new)
    detail = report["entries"]["paddleocr"]["detail"]
    assert report["entries"]["paddleocr"]["verdict"] == "UNTESTED"
    assert OCR_EXPECTED[1] in detail and OCR_EXPECTED[2] in detail


# V8: a duplicate (probe, case) in one run is a malformed run, not a last-one-wins collapse.


def test_v8_a_duplicate_probe_case_in_a_run_is_refused_with_exit_5(tmp_path: Path) -> None:
    ok = _ocr_answer(*OCR_EXPECTED)
    old = _run_doc({"paddleocr": _probed(["ocr_runner"], [_record(ok, "notepad")])})
    new = _run_doc(
        {
            "paddleocr": _probed(
                ["ocr_runner"],
                [_record(None, "notepad", error="HTTP 500"), _record(ok, "notepad")],
            )
        }
    )
    assert VALIDATE.main(["compare", *_write_pair(tmp_path, old, new)]) == 5


# V9: an empty plain value is refused with its own message; an explicit null or ~ renders.


def test_v9_an_empty_plain_value_is_refused_with_the_explicit_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        "models:\n  m:\n    cmd: srv --host 127.0.0.1 --port 1\n    ttl:\n", encoding="utf-8"
    )
    assert _render_main(source, tmp_path) == 5
    assert "empty plain value is refused: write it explicitly" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["null", "~"])
def test_v9_an_explicit_null_or_tilde_renders_with_the_value_kept(
    value: str, tmp_path: Path
) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        f"models:\n  m:\n    cmd: srv --host 127.0.0.1 --port 1\n    ttl: {value}\n",
        encoding="utf-8",
    )
    assert _render_main(source, tmp_path) == 0
    _text, doc = _rendered(tmp_path / "out.yaml")
    assert doc["models"]["m"]["ttl"] is None


# V10: the exit precedence the docstring states is the one the code takes: 3, then 4, then 5, 0.


def test_v10_unrated_and_unscanned_together_exit_4(tmp_path: Path) -> None:
    fake = _FakeOsv(
        vulns={"plainlib==2.0.0": ["PYSEC-2"]},
        records={"PYSEC-2": {"id": "PYSEC-2", "aliases": [], "database_specific": {}}},
    )
    reqs = _requirements(tmp_path, "plainlib==2.0.0\nother>=1.0\n")
    assert OSV.main([str(reqs)], client=fake) == 4


def test_v10_blocking_beats_unrated_and_unscanned_exit_3(tmp_path: Path) -> None:
    fake = _FakeOsv(
        vulns={
            "plainlib==2.0.0": ["PYSEC-2"],
            "highlib==1.0.0": ["GHSA-h"],
        },
        records={
            "PYSEC-2": {"id": "PYSEC-2", "aliases": [], "database_specific": {}},
            "GHSA-h": {"id": "GHSA-h", "aliases": [], "database_specific": {"severity": "HIGH"}},
        },
    )
    reqs = _requirements(tmp_path, "plainlib==2.0.0\nhighlib==1.0.0\nother>=1.0\n")
    assert OSV.main([str(reqs), "--ignore-file", str(tmp_path / "none")], client=fake) == 3


# V11: an OSV reply over 8 MiB is UNKNOWN (exit 5); one exactly at the cap is read.


class _SizedResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> _SizedResponse:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self, size: int = -1) -> bytes:
        return self.body if size < 0 else self.body[:size]


class _SizedOpener:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def open(self, request: Any, timeout: float | None = None) -> _SizedResponse:
        return _SizedResponse(self.body)


OSV_CAP = 8 * 1024 * 1024


def test_v11_an_osv_reply_over_8_mib_is_unknown_exit_5(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = b'{"vulns": []}' + b" " * OSV_CAP
    monkeypatch.setattr(OSV, "_OPENER", _SizedOpener(body))
    code = OSV.main(["--commit", "a" * 40, "--ignore-file", str(tmp_path / "none")])
    assert code == 5


def test_v11_an_osv_reply_exactly_at_the_cap_is_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = b'{"vulns": []}' + b" " * (OSV_CAP - len(b'{"vulns": []}'))
    monkeypatch.setattr(OSV, "_OPENER", _SizedOpener(body))
    code = OSV.main(["--commit", "a" * 40, "--ignore-file", str(tmp_path / "none")])
    assert code == 0


# ---------------------------------------------------------------------------
# Phase 1 review follow-ups. Each block names the item it pins (W1-W8).
# ---------------------------------------------------------------------------

VALIDATE_SCRIPT = VALIDATION / "validate_entries.py"
OK_CHAT = (200, {"choices": [{"message": {"content": "OK"}}]})
GGUF_CHAT_KIND = {"kind": "gguf_chat", "max_tokens": 512, "cases": {"ok": {"prompt": "OK?"}}}


def _side_routes(listed: list[str], **extra: Any) -> dict[tuple[str, str], Any]:
    """A side instance that lists `listed`, is idle, unloads, and answers chat with OK."""
    routes: dict[tuple[str, str], Any] = {
        ("GET", "/v1/models"): (200, {"data": [{"id": entry} for entry in listed]}),
        ("GET", "/running"): (200, {"running": []}),
        ("GET", "/unload"): (200, {}),
        ("POST", "/v1/chat/completions"): OK_CHAT,
    }
    routes.update(extra)
    return routes


def _write_probes(tmp_path: Path, doc: Any, name: str = "probes.json") -> Path:
    path = tmp_path / name
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return path


def _main_run(
    tmp_path: Path,
    probes: Path,
    extra: list[str],
    side_routes: dict[tuple[str, str], Any],
) -> tuple[int, list[str], Path]:
    """Run `run` against a stub side and an idle stub live; return (code, side hits, out path)."""
    side, side_url = _serve(side_routes)
    live, live_url = _serve({("GET", "/running"): (200, {"running": []})})
    out = tmp_path / "out.json"
    try:
        code = VALIDATE.main(
            [
                "run",
                "--base-url",
                side_url,
                "--live-url",
                live_url,
                "--label",
                "w",
                "--probes",
                str(probes),
                "--out",
                str(out),
                *extra,
            ]
        )
        hits = list(side.RequestHandlerClass.hits)
    finally:
        side.shutdown()
        live.shutdown()
    return code, hits, out


def _main_smoke(
    probes: Path, entries: str, routes: dict[tuple[str, str], Any]
) -> tuple[int, list[str]]:
    server, url = _serve(routes)
    try:
        code = VALIDATE.main(
            ["smoke", "--base-url", url, "--probes", str(probes), "--entries", entries]
        )
        hits = list(server.RequestHandlerClass.hits)
    finally:
        server.shutdown()
    return code, hits


def _compare_subprocess(old_path: str, new_path: str) -> subprocess.CompletedProcess[str]:
    """compare as the operator runs it, so a traceback would show in stderr."""
    return subprocess.run(
        [sys.executable, str(VALIDATE_SCRIPT), "compare", old_path, new_path],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


# W5: a malformed probes file is exit 2 before any request; a malformed run file is exit 5. Neither
# is a traceback.

OCR_KIND_MISSING_IMAGE = {
    "kind": "ocr_runner",
    "system": "s",
    "user_text": "u",
    "max_tokens": 16,
    "expected": [],
    "cases": {"c": {"image": "absent.png"}},
}

BAD_PROBES = {
    "bad-json": "{not json",
    "kinds-a-list": {"images_dir": ".", "kinds": [], "entries": {"a": []}},
    "kind-missing-a-field": {
        "images_dir": ".",
        "kinds": {"gguf_chat": {"kind": "gguf_chat", "cases": {"ok": {"prompt": "OK?"}}}},
        "entries": {"a": ["gguf_chat"]},
    },
    "missing-image": {
        "images_dir": ".",
        "kinds": {"ocr": OCR_KIND_MISSING_IMAGE},
        "entries": {"a": ["ocr"]},
    },
    "no-images-dir": {"kinds": {"gguf_chat": GGUF_CHAT_KIND}, "entries": {"a": ["gguf_chat"]}},
    "no-entries": {"images_dir": ".", "kinds": {"gguf_chat": GGUF_CHAT_KIND}},
}


@pytest.mark.parametrize("bad", list(BAD_PROBES.values()), ids=list(BAD_PROBES))
def test_w5_run_refuses_a_malformed_probes_file_with_exit_2_before_any_request(
    bad: Any, tmp_path: Path
) -> None:
    probes = _write_probes(tmp_path, bad)
    code, hits, out = _main_run(tmp_path, probes, [], _side_routes(["a"]))
    assert code == 2
    assert hits == []
    assert not out.exists()


@pytest.mark.parametrize("bad", list(BAD_PROBES.values()), ids=list(BAD_PROBES))
def test_w5_smoke_refuses_a_malformed_probes_file_with_exit_2_before_any_request(
    bad: Any, tmp_path: Path
) -> None:
    probes = _write_probes(tmp_path, bad)
    code, hits = _main_smoke(probes, "a", _side_routes(["a"]))
    assert code == 2
    assert hits == []


def _ocr_pair_entry() -> dict[str, Any]:
    ok = _ocr_answer(*OCR_EXPECTED)
    return _probed(["ocr_runner"], [_record(ok, "notepad")])


def _break_run_pair(broken: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """An OLD/NEW pair whose OLD run is malformed in the one way `broken` names."""
    if broken in ("probes.image_size-three-items", "probes.coord_scale-zero"):
        # Judging a grounding hit unpacks image_size into (width, height) and divides by
        # coord_scale.
        probes = json.loads(json.dumps(PROBES))
        if broken == "probes.image_size-three-items":
            probes["kinds"]["ground_click_vga"]["image_size"] = [2560, 1440, 1]
        else:
            probes["kinds"]["ground_click_vga"]["coord_scale"] = 0
        hit = _record("<point>770 935</point>", "just_once", probe="ground_click_vga")
        entry = _probed(["ground_click_vga"], [hit])
        old = _run_doc({"qontinui-grounding-v1": entry})
        new = _run_doc({"qontinui-grounding-v1": json.loads(json.dumps(entry))})
        old["probes"] = new["probes"] = probes
        return old, new
    entry = _ocr_pair_entry()
    if broken == "result.answer-not-a-string":
        entry["results"][0]["answer"] = 5
    elif broken.startswith("result."):
        del entry["results"][0][broken.split(".", 1)[1]]
    else:
        del entry[broken]
    return _run_doc({"paddleocr": entry}), _run_doc({"paddleocr": _ocr_pair_entry()})


@pytest.mark.parametrize(
    "broken",
    [
        "reload_s",
        "first_load_s",
        "reload",
        "result.http_status",
        "result.elapsed_s",
        "result.answer-not-a-string",
        "probes.image_size-three-items",
        "probes.coord_scale-zero",
    ],
)
def test_w5_compare_refuses_a_malformed_run_record_with_exit_5_and_no_traceback(
    broken: str, tmp_path: Path
) -> None:
    old, new = _break_run_pair(broken)
    result = _compare_subprocess(*_write_pair(tmp_path, old, new))
    assert result.returncode == 5
    assert "Traceback" not in result.stdout + result.stderr


@pytest.mark.parametrize(
    "error",
    [AttributeError, ValueError, ZeroDivisionError],
    ids=["attribute", "value", "arithmetic"],
)
def test_w5_compare_backstop_also_turns_attribute_and_value_errors_into_exit_5(
    error: type[Exception],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def judging_fails(*_args: object, **_kwargs: object) -> None:
        raise error("a shape the run-file checks did not cover")

    monkeypatch.setattr(VALIDATE, "compare_docs", judging_fails)
    old, new = _passing_pair()
    assert VALIDATE.main(["compare", *_write_pair(tmp_path, old, new)]) == 5
    # The backstop cannot tell a malformed run from a judging bug, so it says both.
    err = capsys.readouterr().err
    assert error.__name__ in err
    assert "if both run files look well-formed, this is a validator defect" in err


def test_w5_compare_backstop_turns_a_judging_key_error_into_exit_5_naming_the_path(
    tmp_path: Path,
) -> None:
    # Both runs carry the same probes, with an ocr_runner kind that has no "expected": judging
    # reads it, and the KeyError must surface as a named exit 5, not a traceback.
    probes = json.loads(json.dumps(PROBES))
    del probes["kinds"]["ocr_runner"]["expected"]
    old, new = (
        _run_doc({"paddleocr": _ocr_pair_entry()}),
        _run_doc({"paddleocr": _ocr_pair_entry()}),
    )
    old["probes"] = new["probes"] = probes
    old_path, new_path = _write_pair(tmp_path, old, new)
    result = _compare_subprocess(old_path, new_path)
    assert result.returncode == 5
    assert "Traceback" not in result.stdout + result.stderr
    assert "old.json" in result.stderr


# W2: run records the sha256 of every image a case names; compare refuses a run with no images map,
# or two runs whose shared image names hash differently.


def test_w2_run_records_the_sha256_of_every_image_a_case_names(tmp_path: Path) -> None:
    images = {"one.png": b"\x89PNG first", "two.png": b"\x89PNG second"}
    for name, data in images.items():
        (tmp_path / name).write_bytes(data)
    (tmp_path / "unrelated.png").write_bytes(b"\x89PNG not named by any case")
    probes = _write_probes(
        tmp_path,
        {
            "images_dir": ".",
            "kinds": {
                "ocr": {**OCR_KIND_MISSING_IMAGE, "cases": {"c": {"image": "one.png"}}},
                "wsm": {
                    "kind": "wsm_pair",
                    "model": "m",
                    "system": "s",
                    "user_template": "{goal_section}{intent}",
                    "goal_section": "",
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "cases": {"c": {"intent": "i", "pre": "one.png", "post": "two.png"}},
                },
                "gguf_chat": GGUF_CHAT_KIND,
            },
            "entries": {"a": ["gguf_chat"]},
        },
    )
    code, _hits, out = _main_run(tmp_path, probes, [], _side_routes(["a"]))
    assert code == 0
    recorded = json.loads(out.read_text(encoding="utf-8"))["images"]
    assert recorded == {
        "one.png": hashlib.sha256(b"\x89PNG first").hexdigest(),
        "two.png": hashlib.sha256(b"\x89PNG second").hexdigest(),
    }


def _passing_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    return _run_doc({"paddleocr": _ocr_pair_entry()}), _run_doc({"paddleocr": _ocr_pair_entry()})


def test_w2_compare_exits_5_when_a_shared_image_hashes_differently(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old, new = _passing_pair()
    assert VALIDATE.main(["compare", *_write_pair(tmp_path, old, new)]) == 0
    new["images"]["notepad_file_menu.png"] = "0" * 64
    assert VALIDATE.main(["compare", *_write_pair(tmp_path, old, new)]) == 5
    assert "notepad_file_menu.png" in capsys.readouterr().err


@pytest.mark.parametrize("side", ["old", "new"])
def test_w2_compare_exits_5_when_a_run_has_no_images_map(side: str, tmp_path: Path) -> None:
    old, new = _passing_pair()
    del (old if side == "old" else new)["images"]
    assert VALIDATE.main(["compare", *_write_pair(tmp_path, old, new)]) == 5


# W1: a --reload id that would be silently dropped (skipped, outside --only, or with no probe) is
# refused with exit 2 before any request, naming the id and the reason.


@pytest.mark.parametrize(
    ("extra", "probes_doc", "reason"),
    [
        (["--reload", "a", "--skip", "a"], None, "--skip"),
        (["--only", "b", "--reload", "a"], None, "--only"),
        (
            ["--reload", "b"],
            {
                "images_dir": ".",
                "kinds": {"gguf_chat": GGUF_CHAT_KIND},
                "entries": {"a": ["gguf_chat"], "b": []},
            },
            "no probe",
        ),
    ],
    ids=["reload-also-skipped", "reload-outside-only", "reload-with-empty-probes"],
)
def test_w1_run_refuses_a_reload_id_it_would_drop_with_exit_2_before_any_request(
    extra: list[str],
    probes_doc: dict[str, Any] | None,
    reason: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    probes = (
        FIXTURES / "probes_stub.json" if probes_doc is None else _write_probes(tmp_path, probes_doc)
    )
    code, hits, out = _main_run(tmp_path, probes, extra, _side_routes(["a", "b"]))
    assert code == 2
    assert not any(hit.startswith("POST ") for hit in hits)
    assert hits == []
    assert not out.exists()
    err = capsys.readouterr().err
    assert "--reload" in err and reason in err


# W4: run checks the SIDE instance is idle (/running, not /v1/models) before each probed entry.


def test_w4_run_exits_4_when_the_side_instance_is_not_idle_and_sends_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    routes = _side_routes(["a"])
    routes[("GET", "/running")] = (200, {"running": [{"model": "other"}]})
    code, hits, out = _main_run(tmp_path, FIXTURES / "probes_stub.json", [], routes)
    assert code == 4
    assert not any(hit.startswith("POST ") for hit in hits)
    assert "GET /unload" not in hits
    assert not out.exists()
    assert "side instance not idle" in capsys.readouterr().err


def test_w4_run_exits_5_when_the_side_instance_running_cannot_be_read(tmp_path: Path) -> None:
    routes = _side_routes(["a"])
    routes[("GET", "/running")] = (500, {"error": "boom"})
    code, hits, out = _main_run(tmp_path, FIXTURES / "probes_stub.json", [], routes)
    assert code == 5
    assert not any(hit.startswith("POST ") for hit in hits)
    assert "GET /unload" not in hits
    assert not out.exists()


# W3: smoke sends each entry's first probe, first case, and nothing else (intended; pinned here).


def test_w3_smoke_sends_only_the_first_probe_first_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    probes = _write_probes(
        tmp_path,
        {
            "images_dir": ".",
            "kinds": {
                "gguf_upstream": {
                    "kind": "gguf_upstream",
                    "n_predict": 8,
                    "cases": {"first": {"prompt": "one"}, "second": {"prompt": "two"}},
                },
                "gguf_chat": GGUF_CHAT_KIND,
            },
            "entries": {"a": ["gguf_upstream", "gguf_chat"]},
        },
    )
    routes = _side_routes(["a"])
    routes[("POST", "/upstream/a/completion")] = (200, {"content": "OK"})
    code, hits = _main_smoke(probes, "a", routes)
    assert code == 0
    assert [hit for hit in hits if hit.startswith("POST ")] == ["POST /upstream/a/completion"]
    assert "gguf_upstream/first" in capsys.readouterr().out


# W6: --accept and ignore-file entries match only the finding's own id and its root record's direct
# aliases, not every record the alias walk reached.


def _alias_chain_osv() -> _FakeOsv:
    """PYSEC-1 -> GHSA-a -> GHSA-b, with the HIGH rating only on GHSA-b."""
    return _FakeOsv(
        vulns={"somelib==1.0.0": ["PYSEC-1"]},
        records={
            "PYSEC-1": {"id": "PYSEC-1", "aliases": ["GHSA-a"], "database_specific": {}},
            "GHSA-a": {"id": "GHSA-a", "aliases": ["GHSA-b"], "database_specific": {}},
            "GHSA-b": {
                "id": "GHSA-b",
                "aliases": ["GHSA-a"],
                "database_specific": {"severity": "HIGH"},
            },
        },
    )


@pytest.mark.parametrize(
    ("accepted", "expected"),
    [("GHSA-b", 3), ("GHSA-a", 0), ("PYSEC-1", 0)],
    ids=["transitive-alias-does-not-silence", "direct-alias-accepts", "own-id-accepts"],
)
def test_w6_accept_matches_only_the_direct_aliases(
    accepted: str, expected: int, tmp_path: Path
) -> None:
    reqs = _requirements(tmp_path, "somelib==1.0.0\n")
    argv = [str(reqs), "--ignore-file", str(tmp_path / "none"), "--accept", f"{accepted}=reviewed"]
    assert OSV.main(argv, client=_alias_chain_osv()) == expected


def test_w6_ignore_file_matches_only_the_direct_aliases(tmp_path: Path) -> None:
    reqs = _requirements(tmp_path, "somelib==1.0.0\n")
    transitive = tmp_path / "transitive.ignore"
    transitive.write_text("GHSA-b exp:2099-01-01\n", encoding="utf-8")
    assert OSV.main([str(reqs), "--ignore-file", str(transitive)], client=_alias_chain_osv()) == 3
    direct = tmp_path / "direct.ignore"
    direct.write_text("GHSA-a exp:2099-01-01\n", encoding="utf-8")
    assert OSV.main([str(reqs), "--ignore-file", str(direct)], client=_alias_chain_osv()) == 0


# W7: a flag whose last -/_ segment is an address word (host, bind, listen, addr, address, ip,
# hostname, server) takes only 127.0.0.1 or localhost; a bare number there is inet_aton shorthand.


@pytest.mark.parametrize(
    "flag", ["--ip 0", "--grpc-host 2130706433", "--bind-addr 10.1", "--listen-ip=0"]
)
def test_w7_an_address_flag_with_a_bare_numeric_value_is_refused_with_exit_5(flag: str) -> None:
    with pytest.raises(RENDER.Refusal) as info:
        RENDER._check_entries({"m": {"cmd": f"srv --host 127.0.0.1 {flag} --port 1"}}, set())
    assert info.value.code == 5


@pytest.mark.parametrize("flag", ["--pipeline-parallel-size 2", "--server-port 8080", "--seed 10"])
def test_w7_a_number_on_a_non_address_flag_still_renders(flag: str, tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        f"models:\n  m:\n    cmd: srv --host 127.0.0.1 {flag} --port 1\n", encoding="utf-8"
    )
    assert _render_main(source, tmp_path) == 0
    assert (tmp_path / "out.yaml").exists()


@pytest.mark.parametrize(
    "flag", ["--ip 0", "--grpc-host 2130706433", "--bind-addr 10.1", "--listen-ip=0"]
)
def test_w7_render_refuses_a_bare_numeric_address_flag_with_exit_5(
    flag: str, tmp_path: Path
) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        f"models:\n  m:\n    cmd: srv --host 127.0.0.1 {flag} --port 1\n", encoding="utf-8"
    )
    assert _render_main(source, tmp_path) == 5
    assert not (tmp_path / "out.yaml").exists()


# W8: every --rpc server (scheme-less host:port[,host:port]) must be on loopback.


@pytest.mark.parametrize(
    "rpc",
    ["--rpc 192.168.1.5:50052", "--rpc 127.0.0.1:50052,10.0.0.2:50052", "--rpc=box.lan:1"],
)
def test_w8_an_rpc_server_off_loopback_is_refused_with_exit_5(rpc: str, tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        f"models:\n  m:\n    cmd: llama-server --host 127.0.0.1 {rpc} --port 1\n", encoding="utf-8"
    )
    assert _render_main(source, tmp_path) == 5
    assert not (tmp_path / "out.yaml").exists()


@pytest.mark.parametrize("rpc", ["--rpc 127.0.0.1:50052", "--rpc localhost:50052"])
def test_w8_a_loopback_rpc_server_renders(rpc: str, tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        f"models:\n  m:\n    cmd: llama-server --host 127.0.0.1 {rpc} --port 1\n", encoding="utf-8"
    )
    assert _render_main(source, tmp_path) == 0
    assert (tmp_path / "out.yaml").exists()


# A2: a result naming a probe id its own run's probes do not define is a malformed run (exit 5).


@pytest.mark.parametrize("where", ["result", "reload"])
def test_a2_compare_refuses_a_result_whose_probe_its_run_does_not_define_with_exit_5(
    where: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = _run_doc({"paddleocr": _ocr_pair_entry()})
    fresh = _ocr_pair_entry()
    ghost = _record(_ocr_answer(*OCR_EXPECTED), "notepad", probe="ghost_probe")
    if where == "result":
        fresh["results"] = [ghost]
    else:
        fresh["reload"] = ghost
    new = _run_doc({"paddleocr": _ocr_pair_entry(), "fresh": fresh})
    assert VALIDATE.main(["compare", *_write_pair(tmp_path, old, new)]) == 5
    err = capsys.readouterr().err
    assert "new.json" in err and "ghost_probe" in err


# A3: the image bytes run sends are the bytes it hashed at load, never a later re-read.


def test_a3_run_sends_the_image_bytes_it_hashed_even_if_the_file_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original, replaced = b"\x89PNG the bytes at load", b"\x89PNG swapped after load"
    image = tmp_path / "one.png"
    image.write_bytes(original)
    probes = _write_probes(
        tmp_path,
        {
            "images_dir": ".",
            "kinds": {"ocr": {**OCR_KIND_MISSING_IMAGE, "cases": {"c": {"image": "one.png"}}}},
            "entries": {"a": ["ocr"]},
        },
    )
    real_load, real_http = VALIDATE._load_probes, VALIDATE._http
    sent: list[str] = []

    def load_then_swap(path: Path) -> Any:
        loaded = real_load(path)
        image.write_bytes(replaced)
        return loaded

    def recording_http(method: str, url: str, body: Any, timeout: float) -> Any:
        if body is not None:
            sent.append(json.dumps(body))
        return real_http(method, url, body, timeout)

    monkeypatch.setattr(VALIDATE, "_load_probes", load_then_swap)
    monkeypatch.setattr(VALIDATE, "_http", recording_http)
    code, _hits, out = _main_run(tmp_path, probes, [], _side_routes(["a"]))
    assert code == 0
    assert len(sent) == 1
    assert base64.b64encode(original).decode("ascii") in sent[0]
    assert base64.b64encode(replaced).decode("ascii") not in sent[0]
    recorded = json.loads(out.read_text(encoding="utf-8"))["images"]
    assert recorded == {"one.png": hashlib.sha256(original).hexdigest()}


# A4: a template placeholder _request does not supply is refused at load (exit 2), not mid-run.


def _probes_with_template(tmp_path: Path, which: str) -> Path:
    (tmp_path / "one.png").write_bytes(b"\x89PNG template")
    if which.startswith("ground_click"):
        template = {
            "ground_click": "Locate {description} near {landmark}",
            # A string indexed by a name: str.format raises TypeError, not KeyError.
            "ground_click_str_subscript": "find {description[x]}",
        }[which]
        kind = {
            "kind": "ground_click",
            "template": template,
            "max_tokens": 16,
            "coord_scale": None,
            "image_size": [10, 10],
            "cases": {"c": {"image": "one.png", "target": "x"}},
        }
    else:
        kind = {
            "kind": "wsm_pair",
            "model": "m",
            "system": "s",
            "user_template": "{goal_section}{intent} then {mystery}",
            "goal_section": "",
            "max_tokens": 16,
            "temperature": 0.0,
            "cases": {"c": {"intent": "i", "pre": "one.png", "post": "one.png"}},
        }
        if which == "wsm_pair_int_subscript":
            # An int indexed: str.format raises TypeError, not KeyError.
            kind["user_template"] = "{goal_section[0]} {intent}"
            kind["goal_section"] = 5
    return _write_probes(
        tmp_path, {"images_dir": ".", "kinds": {"k": kind}, "entries": {"a": ["k"]}}
    )


TEMPLATE_FAULTS = [
    "ground_click",
    "wsm_pair",
    "ground_click_str_subscript",
    "wsm_pair_int_subscript",
]


@pytest.mark.parametrize("which", TEMPLATE_FAULTS)
def test_a4_run_refuses_an_unknown_template_placeholder_with_exit_2_before_any_request(
    which: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, hits, out = _main_run(
        tmp_path, _probes_with_template(tmp_path, which), [], _side_routes(["a"])
    )
    assert code == 2
    assert hits == []
    assert not out.exists()
    err = capsys.readouterr().err
    assert "probe kind k template cannot be filled" in err


@pytest.mark.parametrize("which", TEMPLATE_FAULTS)
def test_a4_smoke_refuses_an_unknown_template_placeholder_with_exit_2_before_any_request(
    which: str, tmp_path: Path
) -> None:
    code, hits = _main_smoke(_probes_with_template(tmp_path, which), "a", _side_routes(["a"]))
    assert code == 2
    assert hits == []


# A5: an unseparated compound whose last segment ENDS WITH an address word is an address flag too.


@pytest.mark.parametrize("flag", ["--hostaddr 0", "--bindip 0"], ids=["hostaddr", "bindip"])
def test_a5_an_unseparated_address_compound_with_a_bare_number_is_refused_with_exit_5(
    flag: str, tmp_path: Path
) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        f"models:\n  m:\n    cmd: srv --host 127.0.0.1 {flag} --port 1\n", encoding="utf-8"
    )
    assert _render_main(source, tmp_path) == 5
    assert not (tmp_path / "out.yaml").exists()


# Round 2 A1: only an exact address segment or a listed compound is an address flag.


@pytest.mark.parametrize(
    "flag", ["--skip 1", "--clip-skip 2", "--observer 1"], ids=["skip", "clip-skip", "observer"]
)
def test_r2a1_a_number_on_a_word_merely_ending_in_an_address_word_renders(
    flag: str, tmp_path: Path
) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        f"models:\n  m:\n    cmd: srv --host 127.0.0.1 {flag} --port 1\n", encoding="utf-8"
    )
    assert _render_main(source, tmp_path) == 0
    assert (tmp_path / "out.yaml").exists()


# Round 2 A3: an --rpc port must be 1..65535.


@pytest.mark.parametrize("port", ["99999", "0"], ids=["above-range", "zero"])
def test_r2a3_an_rpc_port_out_of_range_is_refused_with_exit_5(port: str, tmp_path: Path) -> None:
    source = tmp_path / "src.yaml"
    source.write_text(
        f"models:\n  m:\n    cmd: llama-server --host 127.0.0.1 --rpc 127.0.0.1:{port} --port 1\n",
        encoding="utf-8",
    )
    assert _render_main(source, tmp_path) == 5
    assert not (tmp_path / "out.yaml").exists()


# Round 3 A3: a grounding kind with a numeric coord_scale must record image_size (named fault).


def test_r3a3_compare_names_a_missing_image_size_beside_a_numeric_coord_scale(
    tmp_path: Path,
) -> None:
    probes = json.loads(json.dumps(PROBES))
    del probes["kinds"]["ground_click_vga"]["image_size"]
    hit = _record("<point>770 935</point>", "just_once", probe="ground_click_vga")
    entry = _probed(["ground_click_vga"], [hit])
    old = _run_doc({"qontinui-grounding-v1": entry})
    new = _run_doc({"qontinui-grounding-v1": json.loads(json.dumps(entry))})
    old["probes"] = new["probes"] = probes
    result = _compare_subprocess(*_write_pair(tmp_path, old, new))
    assert result.returncode == 5
    assert "Traceback" not in result.stdout + result.stderr
    assert "image_size is missing" in result.stderr


# Round 3 A4: an empty --rpc element is named as <empty>, not as an empty string.


@pytest.mark.parametrize(
    "rpc",
    ["--rpc 127.0.0.1:50052,", "--rpc 127.0.0.1:50052,,localhost:1", "--rpc= "],
    ids=["trailing-comma", "doubled-comma", "valueless"],
)
def test_r3a4_an_empty_rpc_element_is_named_as_empty(rpc: str) -> None:
    with pytest.raises(RENDER.Refusal) as info:
        RENDER._check_entries({"m": {"cmd": f"srv --host 127.0.0.1 {rpc} --port 1"}}, set())
    assert info.value.code == 5
    assert "<empty>" in info.value.message


# Round 4 A1: an image name that resolves outside images_dir is refused at load (exit 2).


def _probes_escaping_images_dir(tmp_path: Path, how: str) -> Path:
    (tmp_path / "imgs").mkdir()
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"\x89PNG outside images_dir")
    name = "../secret.png" if how == "dotdot" else str(secret.resolve())
    return _write_probes(
        tmp_path,
        {
            "images_dir": "imgs",
            "kinds": {"ocr": {**OCR_KIND_MISSING_IMAGE, "cases": {"c": {"image": name}}}},
            "entries": {"a": ["ocr"]},
        },
    )


@pytest.mark.parametrize("how", ["dotdot", "absolute"])
def test_r4a1_run_refuses_an_image_outside_images_dir_before_any_request(
    how: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    probes = _probes_escaping_images_dir(tmp_path, how)
    code, hits, out = _main_run(tmp_path, probes, [], _side_routes(["a"]))
    assert code == 2
    assert hits == []
    assert not out.exists()
    err = capsys.readouterr().err
    assert "ocr/c" in err and "image" in err and "outside" in err


@pytest.mark.parametrize("how", ["dotdot", "absolute"])
def test_r4a1_smoke_refuses_an_image_outside_images_dir_before_any_request(
    how: str, tmp_path: Path
) -> None:
    probes = _probes_escaping_images_dir(tmp_path, how)
    code, hits = _main_smoke(probes, "a", _side_routes(["a"]))
    assert code == 2
    assert hits == []


# Round 4 A2: every recorded-kind key judging indexes must be present, or a named exit 5.


def _grounding_pair(mutate: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    probes = json.loads(json.dumps(PROBES))
    hit = _record("<point>770 935</point>", "just_once", probe="ground_click_vga")
    entry = _probed(["ground_click_vga"], [hit])
    mutate(probes, entry)
    old = _run_doc({"qontinui-grounding-v1": entry})
    new = _run_doc({"qontinui-grounding-v1": json.loads(json.dumps(entry))})
    old["probes"] = new["probes"] = probes
    return old, new


def _ocr_pair_with(mutate: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    probes = json.loads(json.dumps(PROBES))
    entry = _ocr_pair_entry()
    mutate(probes, entry)
    old, new = (
        _run_doc({"paddleocr": entry}),
        _run_doc({"paddleocr": json.loads(json.dumps(entry))}),
    )
    old["probes"] = new["probes"] = probes
    return old, new


def _drop_kind_key(probe: str, key: str) -> Any:
    def mutate(probes: dict[str, Any], _entry: dict[str, Any]) -> None:
        del probes["kinds"][probe][key]

    return mutate


def _null_kind_key(probe: str, key: str) -> Any:
    def mutate(probes: dict[str, Any], _entry: dict[str, Any]) -> None:
        probes["kinds"][probe][key] = None

    return mutate


def _unknown_case(probes: dict[str, Any], entry: dict[str, Any]) -> None:
    entry["results"][0]["case"] = "no_such_case"


R4A2_CASES = {
    "ground-click-no-coord-scale": (
        lambda: _grounding_pair(_drop_kind_key("ground_click_vga", "coord_scale")),
        "coord_scale is missing",
    ),
    "ocr-no-expected": (
        lambda: _ocr_pair_with(_drop_kind_key("ocr_runner", "expected")),
        "expected is missing",
    ),
    "ocr-null-expected": (
        lambda: _ocr_pair_with(_null_kind_key("ocr_runner", "expected")),
        "expected is not a list of strings",
    ),
    "ground-click-unknown-case": (
        lambda: _grounding_pair(_unknown_case),
        "no_such_case",
    ),
}


@pytest.mark.parametrize("name", list(R4A2_CASES), ids=list(R4A2_CASES))
def test_r4a2_compare_names_a_missing_judging_key_with_exit_5(name: str, tmp_path: Path) -> None:
    build, expected_message = R4A2_CASES[name]
    old, new = build()
    result = _compare_subprocess(*_write_pair(tmp_path, old, new))
    assert result.returncode == 5
    assert "Traceback" not in result.stdout + result.stderr
    assert expected_message in result.stderr
    assert "validator defect" not in result.stderr


# Round 4 A3: an absent images map and a malformed one are refused with different messages.


@pytest.mark.parametrize(
    ("images", "message"),
    [
        (None, "records no images map"),
        ({"notepad_file_menu.png": 5}, "images map is malformed"),
        (["notepad_file_menu.png"], "images map is malformed"),
    ],
    ids=["absent", "digest-not-a-string", "not-a-mapping"],
)
def test_r4a3_compare_tells_an_absent_images_map_from_a_malformed_one(
    images: Any, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old, new = _passing_pair()
    if images is None:
        del old["images"]
    else:
        old["images"] = images
    assert VALIDATE.main(["compare", *_write_pair(tmp_path, old, new)]) == 5
    err = capsys.readouterr().err
    assert message in err
    other = "images map is malformed" if images is None else "records no images map"
    assert other not in err


# Round 5 A1: a probes file compare could not judge is refused at load (exit 2), not after a run.


def _drop_expected(kinds: dict[str, Any]) -> str:
    del kinds["ocr_runner"]["expected"]
    return "ocr_runner"


def _drop_coord_scale(kinds: dict[str, Any]) -> str:
    del kinds["ground_click_vga"]["coord_scale"]
    return "ground_click_vga"


def _drop_a_box(kinds: dict[str, Any]) -> str:
    kind = kinds["ground_click_vga"]
    assert kind["coord_scale"] is not None
    del next(iter(kind["cases"].values()))["box"]
    return "ground_click_vga"


def _zero_coord_scale(kinds: dict[str, Any]) -> str:
    kinds["ground_click_vga"]["coord_scale"] = 0
    return "ground_click_vga"


R5A1_CASES = {
    "no-expected": (_drop_expected, "expected is missing"),
    "no-coord-scale": (_drop_coord_scale, "coord_scale is missing"),
    "no-box": (_drop_a_box, "box is not four numbers"),
    "coord-scale-zero": (_zero_coord_scale, "coord_scale is not a positive number"),
}


@pytest.mark.parametrize("name", list(R5A1_CASES), ids=list(R5A1_CASES))
def test_r5a1_run_refuses_an_unjudgeable_probe_kind_before_any_request(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mutate, message = R5A1_CASES[name]
    doc = json.loads(json.dumps(PROBES))
    doc["images_dir"] = str((PROBES_PATH.parent / PROBES["images_dir"]).resolve())
    probe = mutate(doc["kinds"])
    doc["entries"] = {"a": [probe]}
    code, hits, out = _main_run(tmp_path, _write_probes(tmp_path, doc), [], _side_routes(["a"]))
    assert code == 2
    assert hits == []
    assert not out.exists()
    err = capsys.readouterr().err
    assert message in err and probe in err


def test_r5a1_the_checked_in_probes_file_still_loads() -> None:
    doc, image_bytes, digests = VALIDATE._load_probes(PROBES_PATH)
    assert set(doc["kinds"]) == set(PROBES["kinds"])
    assert image_bytes and set(digests) == set(image_bytes)


# Round 5 A2: a valueless --rpc followed by another flag is named <empty>, not that flag.


def test_r5a2_a_valueless_rpc_before_a_flag_is_named_empty() -> None:
    with pytest.raises(RENDER.Refusal) as info:
        RENDER._check_entries({"m": {"cmd": "srv --host 127.0.0.1 --rpc --port 1"}}, set())
    assert info.value.code == 5
    assert "<empty>" in info.value.message
    assert "--port" not in info.value.message


# X1: an alias OSV lists but does not serve (404 on GET /vulns/<id>) is rated UNRATED and named,
# not read as an outage. Measured 2026-12-12: PYSEC-2026-4403 (orjson 3.13.0) names
# GHSA-8w9h-qcf8-jg86, which OSV answered 404 for, and the whole lock check exited 5 (UNKNOWN).


def _serve_osv_with_an_unserved_alias(root_severity: str | None) -> tuple[ThreadingHTTPServer, str]:
    root: dict[str, Any] = {"id": "PYSEC-9", "aliases": ["CVE-2099-1", "GHSA-gone"]}
    root["database_specific"] = {"severity": root_severity} if root_severity else {}
    return _serve(
        {
            ("POST", "/v1/query"): (200, {"vulns": [{"id": "PYSEC-9"}]}),
            ("GET", "/v1/vulns/PYSEC-9"): (200, root),
            # GET /v1/vulns/GHSA-gone is unrouted, so the stub answers 404.
        }
    )


def test_x1_osv_an_unserved_alias_is_unrated_exit_4_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    server, url = _serve_osv_with_an_unserved_alias(None)
    monkeypatch.setattr(OSV, "OSV_API", f"{url}/v1")
    try:
        code = OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))])
    finally:
        server.shutdown()
    out = capsys.readouterr().out
    assert code == 4
    assert "UNRATED" in out
    assert "alias not served by OSV (rated UNRATED): GHSA-gone" in out


@pytest.mark.parametrize("root_severity", ["MODERATE", "LOW"])
def test_x1_osv_an_unserved_alias_raises_a_lower_root_to_unrated(
    root_severity: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The root alone rates MODERATE or LOW (exit 0); only the unserved alias makes it UNRATED.
    server, url = _serve_osv_with_an_unserved_alias(root_severity)
    monkeypatch.setattr(OSV, "OSV_API", f"{url}/v1")
    try:
        code = OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))])
    finally:
        server.shutdown()
    out = capsys.readouterr().out
    assert code == 4
    assert "alias not served by OSV (rated UNRATED): GHSA-gone" in out


def test_x1_osv_an_unserved_alias_does_not_lower_a_high_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, url = _serve_osv_with_an_unserved_alias("HIGH")
    monkeypatch.setattr(OSV, "OSV_API", f"{url}/v1")
    try:
        code = OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))])
    finally:
        server.shutdown()
    assert code == 3


def test_x1_osv_an_ignored_direct_id_clears_a_finding_with_an_unserved_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, url = _serve_osv_with_an_unserved_alias(None)
    monkeypatch.setattr(OSV, "OSV_API", f"{url}/v1")
    ignore = tmp_path / "ignore"
    ignore.write_text("CVE-2099-1 exp:2099-01-01\n", encoding="utf-8")
    try:
        code = OSV.main(
            [str(_requirements(tmp_path, "somelib==1.0.0\n")), "--ignore-file", str(ignore)]
        )
    finally:
        server.shutdown()
    assert code == 0


def test_x1_osv_an_unserved_root_record_is_still_unknown_exit_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The query listed PYSEC-9 itself, so a 404 for it is OSV contradicting itself: UNKNOWN.
    server, url = _serve({("POST", "/v1/query"): (200, {"vulns": [{"id": "PYSEC-9"}]})})
    monkeypatch.setattr(OSV, "OSV_API", f"{url}/v1")
    try:
        code = OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))])
    finally:
        server.shutdown()
    assert code == 5


def test_x1_osv_a_404_on_the_query_is_still_unknown_exit_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, url = _serve({})  # every route answers 404, /v1/query included
    monkeypatch.setattr(OSV, "OSV_API", f"{url}/v1")
    try:
        code = OSV.main([str(_requirements(tmp_path, "somelib==1.0.0\n"))])
    finally:
        server.shutdown()
    assert code == 5


# X2: pip's index options at the top of a `uv pip compile --emit-index-url` lock name no
# requirement, so they are skipped; a line that does pull requirements in stays UNSCANNED.


@pytest.mark.parametrize(
    "option",
    [
        "--index-url https://pypi.org/simple",
        "--extra-index-url https://download.pytorch.org/whl/cu128",
        "-i https://pypi.org/simple",
        "--trusted-host pypi.org",
        "--no-index",
        "--find-links=/wheels",
    ],
)
def test_x2_osv_skips_an_index_option_line(
    option: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reqs = _requirements(tmp_path, f"{option}\n\nsomelib==1.0.0 \\\n    --hash=sha256:00\n")
    assert OSV.main([str(reqs)], client=_FakeOsv({}, {})) == 0
    # Skipped, but named: the run says which source line it assumed away.
    assert f"NOTE: index option skipped ({reqs}:1): {option}" in capsys.readouterr().out


@pytest.mark.parametrize(
    "line", ["-r other.txt", "-e ./pkg", "-c constraints.txt", "--index-urlx https://x"]
)
def test_x2_osv_still_refuses_a_line_that_is_not_an_index_option(line: str, tmp_path: Path) -> None:
    reqs = _requirements(tmp_path, f"{line}\nsomelib==1.0.0\n")
    assert OSV.main([str(reqs)], client=_FakeOsv({}, {})) == 5


# P2 (plan 2026-12-13-llama-swap-vision-entries-refuse-full-frames-and-the-ab-cannot-judge-them,
# Phase 2): every vision probe judges a real recorded answer as its consumer reads it. Each recorded
# answer below is verbatim from the 2026-12-15 A/B on notepad_file_menu.png; a recorded answer
# PASSes against itself (OLD vs OLD) and a mutated one FAILs.

RECORDED_UITARS = {
    "UI-TARS-2B-SFT": {
        "notepad_option": "(674,684)",
        "just_once": "(810,936)",
        "terminal_tab": "(330,55)",
    },
    "UI-TARS-7B-SFT": {
        "notepad_option": "(770,685)",
        "just_once": "(808,936)",
        "terminal_tab": "(331,56)",
    },
    "UI-TARS-1.5-7B": {"terminal_tab": "Action: click(840, 80)"},
}
# Both grounding checkpoints' recorded <point>s miss every box (the scale mismatch coord finding
# records), so they are judged by parity.
RECORDED_VGA = {
    "qontinui-grounding-v1": {"notepad_option": "<point>778 968</point>"},
    "qontinui-grounding-v5": {
        "notepad_option": "<point>0.7680 0.7741</point>",
        "just_once": "<point>0.7680 0.9796</point>",
        "terminal_tab": "<point>0.3984 0.0648</point>",
    },
}
RECORDED_V5_CAPTION = (
    "A terminal window displays a log of a software build process, with output from a Bash command"
    " and various status messages. The terminal is part of a development environment, likely a code"
    " editor or IDE, as indicated by the sidebar on the left, which contains a list of files and a"
    " file explorer. A pop-up dialog in the bottom right corner asks to select an app to open"
    " 'notepad', with options including Notepad, Visual Studio Code, and others. The overall layout"
    " suggests a focus on software development and debugging."
)


@pytest.mark.parametrize(
    ("model", "case", "answer"),
    [(m, c, a) for m, cases in RECORDED_UITARS.items() for c, a in cases.items()],
)
def test_p2_recorded_uitars_answer_hits_its_box_and_passes(
    model: str, case: str, answer: str
) -> None:
    kind = PROBES["kinds"]["ground_click_uitars"]
    rec = _record(answer, case, probe="ground_click_uitars")
    assert VALIDATE._contract(kind, rec), model
    assert VALIDATE._hit(kind, kind["cases"][case]["box"], answer), model
    assert VALIDATE.judge_case(kind, rec, rec) == "PASS"
    # Mutated: the element moved out of the box, then the reply lost its coordinate.
    moved = _record("(100,100)" if answer.startswith("(") else "Action: click(100, 100)", case)
    assert VALIDATE.judge_case(kind, rec, moved) == "FAIL"
    assert VALIDATE.judge_case(kind, rec, _record("Action: click(x1, 976)", case)) == "FAIL"


def test_p2_bare_uitars_reply_maps_to_pixels_inside_just_once() -> None:
    kind = PROBES["kinds"]["ground_click_uitars"]
    assert VALIDATE._click_xy("(810,936)", kind) == (2073.0, 1347.0)
    assert VALIDATE._hit(kind, kind["cases"]["just_once"]["box"], "(810,936)")


def test_p2_overflowing_bare_reply_is_no_coordinate_not_a_crash() -> None:
    kind = PROBES["kinds"]["ground_click_uitars"]
    huge = "(" + "9" * 400 + ",1)"
    assert VALIDATE._click_xy(huge, kind) is None
    old = _record("(810,936)", "just_once")
    assert VALIDATE.judge_case(kind, old, _record(huge, "just_once")) == "FAIL"


def test_p2_malformed_uitars_15_replies_are_no_baseline() -> None:
    kind = PROBES["kinds"]["ground_click_uitars"]
    for answer in ("Action: click(x1, 976)", "Action: click(x='2064,1337)"):
        rec = _record(answer, "just_once")
        assert VALIDATE._contract(kind, rec) is False
        assert VALIDATE.judge_case(kind, rec, rec) == "UNTESTED"


def test_p2_uitars_kind_recorded_before_bare_replies_takes_no_bare_coordinate() -> None:
    kind = dict(PROBES["kinds"]["ground_click_uitars"], coord_scale=None)
    kind["cases"] = {
        c: {k: v for k, v in case.items() if k != "box"} for c, case in kind["cases"].items()
    }
    assert VALIDATE._click_xy("(810,936)", kind) is None
    old = _record("Action: click(1000, 500)", "just_once")
    assert (
        VALIDATE.judge_case(kind, old, _record("Action: click(1004, 503)", "just_once")) == "PASS"
    )


@pytest.mark.parametrize(
    ("model", "case", "answer"),
    [(m, c, a) for m, cases in RECORDED_VGA.items() for c, a in cases.items()],
)
def test_p2_recorded_vga_point_passes_by_parity(model: str, case: str, answer: str) -> None:
    kind = PROBES["kinds"]["ground_click_vga"]
    rec = _record(answer, case, probe="ground_click_vga")
    assert not VALIDATE._hit(kind, kind["cases"][case]["box"], answer), model
    assert VALIDATE.judge_case(kind, rec, rec) == "PASS"
    # Mutated: the reply lost its point (v1's recorded malformed form), or moved by parity.
    broken = _record("<point>7695 133760)", case)
    assert VALIDATE.judge_case(kind, rec, broken) == "FAIL"
    assert VALIDATE.judge_case(kind, broken, rec) == "UNTESTED"


def test_p2_vga_parity_mixing_scales_is_diff() -> None:
    kind = PROBES["kinds"]["ground_click_vga"]
    v1 = _record("<point>778 968</point>", "notepad_option")
    v5 = _record("<point>0.7680 0.7741</point>", "notepad_option")
    assert VALIDATE.judge_case(kind, v1, v5) == "DIFF"


def test_p2_parity_verdict_says_parity_only_in_the_report() -> None:
    entry = "qontinui-grounding-v5"
    recs = [_record(a, c, probe="ground_click_vga") for c, a in RECORDED_VGA[entry].items()]
    old = _run_doc({entry: _probed(["ground_click_vga"], recs)})
    new = _run_doc({entry: _probed(["ground_click_vga"], [dict(r) for r in recs])})
    report = VALIDATE.compare_docs(old, new)["entries"][entry]
    assert report["verdict"] == "PASS"
    assert "parity only: OLD misses the box" in report["detail"]


def test_p2_recorded_describe_caption_passes_and_a_mutation_fails() -> None:
    kind = PROBES["kinds"]["describe_runner"]
    envelope_head = json.dumps({"description": RECORDED_V5_CAPTION})[:-1] + ', "structured": {'
    for answer in (TRUNCATED_DESCRIBE, envelope_head, RECORDED_V5_CAPTION):
        rec = _record(answer, "notepad", probe="describe_runner")
        assert VALIDATE.judge_case(kind, rec, rec) == "PASS"
        lost = _record("A dark code editor.", "notepad", probe="describe_runner")
        assert VALIDATE.judge_case(kind, rec, lost) == "FAIL"
        assert VALIDATE.judge_case(kind, rec, _record("", "notepad")) == "FAIL"


def test_p2_describe_untested_names_the_strings_old_did_not_find() -> None:
    entry = "qontinui-grounding-v1"
    rec = _record("A Notepad window.", "notepad", probe="describe_runner")
    old = _run_doc({entry: _probed(["describe_runner"], [rec])})
    new = _run_doc({entry: _probed(["describe_runner"], [dict(rec)])})
    report = VALIDATE.compare_docs(old, new)["entries"][entry]
    assert report["verdict"] == "UNTESTED"
    assert "OLD did not find: select an app, terminal" in report["detail"]
