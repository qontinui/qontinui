"""Every host port a docker/ compose publishes is bound to loopback by default.

A compose `ports:` item with no host address (`"8080:8080"`) publishes on every
interface, so on a box with a LAN adapter the service answers the LAN. Each
item in every compose file under `docker/` must therefore carry an explicit
loopback host address: `127.0.0.1:` or a `${<SERVICE>_BIND:-127.0.0.1}:`
override whose default is loopback (or, in long form, `host_ip: 127.0.0.1`).
Binding another interface is then a deliberate, visible override (plan
2026-12-07-spaceship-docker-published-ports-reach-the-lan, Phase 6).

The files are read with a YAML parser, so every YAML spelling of a ports list
(block, flow, multi-line flow, same-indent block, anchors) reaches the rule,
and so do compose's merge tags `!override` and `!reset`, which a host-local
override file (such as the one docker/llama-swap/README.md describes) uses.

The rule is about the committed DEFAULT: a `<NAME>_BIND` set in the shell or
in a host-local `.env` is the deliberate override this rule leaves visible, and
is not read here. A host-local override FILE is different: every compose file
in the working tree is checked, gitignored ones included, so a box whose
override file deliberately binds the LAN fails this test locally.

The bind is IPv4 loopback only. A client that dials `localhost` may try `::1`
first and fall back; point such clients at `127.0.0.1` rather than relying on
the fallback.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

DOCKER_DIR = Path(__file__).resolve().parents[1] / "docker"

# `${ANY_NAME_BIND:-127.0.0.1}:` or `127.0.0.1:` at the start of a short-form item.
ALLOWED_HOST = r"(?:\$\{[A-Z][A-Z0-9_]*_BIND:-127\.0\.0\.1\}|127\.0\.0\.1)"
ALLOWED_PREFIX = re.compile(rf"^{ALLOWED_HOST}:")

# llama-swap's item is owned by plan
# 2026-12-07-spaceship-llama-swap-serves-a-vllm-with-sixty-advisories (its
# Phase 2). Exactly this one item is exempt, and only while it is written as
# this bare `host:container` pair; once that plan changes it in any way, the
# exemption assertion below fails, and whichever of the two changes lands
# second removes the exemption so the main rule covers it.
LLAMA_SWAP = (Path("llama-swap/docker-compose.yml"), "llama-swap", "8100:8100")


class _ComposeLoader(yaml.SafeLoader):
    """SafeLoader that reads compose's merge tags as their plain values."""


def _construct_merge_tag(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if node.tag == "!override":
        # `!override host` replaces the key with that scalar.
        return loader.construct_scalar(node)
    # A scalar under `!reset` (`!reset null`, `!reset ""`) empties the key.
    return None


for _tag in ("!override", "!reset"):
    _ComposeLoader.add_constructor(_tag, _construct_merge_tag)


SKIPPED_TREES = frozenset({".git", ".venv", "venv", "node_modules", ".mypy_cache", ".pytest_cache"})


def _compose_files() -> list[Path]:
    # Every compose file at any depth: compose.yaml, docker-compose.yml,
    # override files such as docker-compose.override.yml (which compose merges
    # in automatically) and hyphenated variants such as docker-compose-gpu.yml
    # (passed with -f).
    files = sorted(
        p
        for p in DOCKER_DIR.rglob("*")
        # Skip dependency and tool trees: a third-party compose file there is
        # not this repo's. Every other directory, hidden or not, is read.
        if not any(part in SKIPPED_TREES for part in p.relative_to(DOCKER_DIR).parts[:-1])
        and p.is_file()
        and re.fullmatch(r"(docker-)?compose([.-][\w-]+)*\.ya?ml", p.name)
    )
    assert files, f"no compose files found under {DOCKER_DIR}"
    return files


def _port_items(text: str) -> list[tuple[str, Any]]:
    """Return (service, item) for every entry of every service's `ports:`."""
    doc = yaml.load(text, Loader=_ComposeLoader) or {}
    services = doc.get("services") or {}
    assert isinstance(services, dict), f"services is not a mapping: {services!r}"
    items: list[tuple[str, Any]] = []
    for name, service in services.items():
        if not isinstance(service, dict) or not service.get("ports"):
            continue
        ports = service["ports"]
        assert isinstance(ports, list), f"{name}: ports is not a list: {ports!r}"
        items.extend((name, item) for item in ports)
    return items


def _is_loopback(item: Any) -> bool:
    if isinstance(item, dict):
        # Long form: the same host addresses the short form allows.
        return bool(re.fullmatch(ALLOWED_HOST, str(item.get("host_ip", ""))))
    return isinstance(item, str) and bool(ALLOWED_PREFIX.match(item))


def _all_items() -> list[tuple[Path, str, Any]]:
    return [
        (path.relative_to(DOCKER_DIR), service, item)
        for path in _compose_files()
        for service, item in _port_items(path.read_text(encoding="utf-8"))
    ]


def test_every_base_compose_file_yields_its_ports_items() -> None:
    # Negative control: a reader that found nothing would pass the rule below
    # vacuously. Every base docker-compose.yml under docker/ publishes at least
    # one port today, so each must yield at least one item. (Override files may
    # legitimately carry none.)
    found = {path for path, _, _ in _all_items()}
    expected = {
        path.relative_to(DOCKER_DIR)
        for path in _compose_files()
        if re.fullmatch(r"(docker-)?compose\.ya?ml", path.name)
    }
    assert expected, "no base docker-compose.yml found"
    assert expected <= found, f"no ports: items read from {sorted(expected - found)}"


# `host`, or an interpolation whose default is `host` (${NET:-host},
# ${NET-host}, nested ${NET:-${ALT:-host}}). Deliberately lenient about the
# number of closing braces: it may flag a malformed value, never miss one.
_VAR = r"\$\{[A-Za-z_][A-Za-z0-9_]*:?-"
HOST_NETWORK = re.compile(rf"host|{_VAR}(?:{_VAR})*host\}}+")


def _is_host_network(value: Any) -> bool:
    return isinstance(value, str) and bool(HOST_NETWORK.fullmatch(value.strip()))


@pytest.mark.parametrize(
    "value,host",
    [
        ("host", True),
        (" host ", True),
        ("${NET:-host}", True),
        ("${NET-host}", True),
        ("${NET:-${ALT:-host}}", True),
        ("${NET:-hostile}", False),
        ("${NET:-bridge-host}", False),
        ("bridge", False),
        ("service:asr", False),
        ("${NET:-bridge}", False),
        (None, False),
    ],
)
def test_host_network_detection(value: Any, host: bool) -> None:
    assert _is_host_network(value) is host


def test_override_tag_keeps_a_scalar_value() -> None:
    doc = yaml.load(
        "services:\n  a:\n    network_mode: !override host\n  b:\n    network_mode: !reset null\n",
        Loader=_ComposeLoader,
    )
    assert doc["services"]["a"]["network_mode"] == "host"
    assert _is_host_network(doc["services"]["a"]["network_mode"])
    assert doc["services"]["b"]["network_mode"] is None


def test_no_committed_env_file_sets_a_bind() -> None:
    # compose reads a .env beside the compose file automatically, so a
    # COMMITTED one could move a <NAME>_BIND default off loopback. A host-local
    # untracked .env is the deliberate override and is not read.
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "--", "."],
        cwd=DOCKER_DIR,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    env_files = [DOCKER_DIR / rel for rel in tracked if rel and Path(rel).name == ".env"]
    offenders = [
        f"{path.relative_to(DOCKER_DIR)}: {line.strip()}"
        for path in env_files
        for line in path.read_text(encoding="utf-8").splitlines()
        if re.match(r"\s*(?:export\s+)?[A-Z][A-Z0-9_]*_BIND\s*=", line)
        and not re.match(
            r"\s*(?:export\s+)?[A-Z][A-Z0-9_]*_BIND\s*=\s*[\"']?127\.0\.0\.1[\"']?\s*$", line
        )
    ]
    assert not offenders, f".env files moving a bind off loopback: {offenders}"


def test_no_service_uses_host_networking() -> None:
    # network_mode: host publishes every listening container port on every
    # host interface with no ports: entry, so the rule below would never see
    # it.
    offenders = [
        f"{path.relative_to(DOCKER_DIR)}: {name}"
        for path in _compose_files()
        for name, service in (
            (yaml.load(path.read_text(encoding="utf-8"), Loader=_ComposeLoader) or {}).get(
                "services"
            )
            or {}
        ).items()
        if isinstance(service, dict) and _is_host_network(service.get("network_mode"))
    ]
    assert not offenders, f"services on host networking: {offenders}"


def test_reader_sees_every_yaml_spelling() -> None:
    text = (
        "x-p: &p\n"
        '  - "7777:7777"\n'
        "services:\n"
        "  a:\n"
        "    ports:\n"
        '    - "1:1"\n'  # block list at the key's own indent
        "  b:\n"
        "    ports: [\n"
        '      "127.0.0.1:2:2",\n'
        '      "3:3"]\n'  # multi-line flow list
        "  c:\n"
        "    ports:\n"
        "      - target: 80\n"
        "        host_ip: 127.0.0.1\n"
        "      - target: 81\n"
        "      -\n"
        '        "4:4"\n'  # dash with its value on the next line
        "  d:\n"
        "    ports: *p\n"
        "  e:\n"
        '    "ports": [5]\n'
        "  f:\n"
        "    ports: !override\n"
        '      - "6:6"\n'
        "  g:\n"
        "    ports: !reset []\n"
        "  h:\n"
        "    ports: !reset null\n"
    )
    assert _port_items(text) == [
        ("a", "1:1"),
        ("b", "127.0.0.1:2:2"),
        ("b", "3:3"),
        ("c", {"target": 80, "host_ip": "127.0.0.1"}),
        ("c", {"target": 81}),
        ("c", "4:4"),
        ("d", "7777:7777"),
        ("e", 5),
        ("f", "6:6"),
    ]


@pytest.mark.parametrize(
    "item,ok",
    [
        ("127.0.0.1:8080:8080", True),
        ("${OMNIPARSER_BIND:-127.0.0.1}:8080:8080", True),
        ({"target": 80, "host_ip": "127.0.0.1"}, True),
        ({"target": 80, "host_ip": "${X_BIND:-127.0.0.1}"}, True),
        ({"target": 80, "host_ip": "${X_BIND:-0.0.0.0}"}, False),
        ({"target": 80}, False),
        ({"target": 80, "host_ip": "0.0.0.0"}, False),
        ({"target": 80, "host_ip": "127.0.0.1:junk"}, False),
        (8080, False),
        ("8080:8080", False),
        ("0.0.0.0:8080:8080", False),
        ("${OMNIPARSER_BIND:-0.0.0.0}:8080:8080", False),
        ("${OMNIPARSER_BIND}:8080:8080", False),
    ],
)
def test_loopback_rule(item: Any, ok: bool) -> None:
    assert _is_loopback(item) is ok


def test_every_docker_compose_port_binds_loopback_by_default() -> None:
    offenders = [
        f"docker/{path} service {service}: {item!r}"
        for path, service, item in _all_items()
        if (path, service, item) != LLAMA_SWAP and not _is_loopback(item)
    ]
    assert not offenders, (
        "ports: items publishing on every interface (give each a host address, "
        "`${<SERVICE>_BIND:-127.0.0.1}:` or `127.0.0.1:`):\n" + "\n".join(offenders)
    )


def test_llama_swap_exemption_is_still_needed() -> None:
    path, service, value = LLAMA_SWAP
    items = [i for p, s, i in _all_items() if (p, s) == (path, service)]
    assert items.count(value) <= 1, (
        f"docker/{path} service {service} publishes {value!r} more than once; the "
        f"exemption covers exactly one item (items now: {items})"
    )
    if value not in items:
        pytest.fail(
            f"docker/{path} service {service} no longer publishes the bare {value!r}: "
            "remove LLAMA_SWAP's exemption from "
            "test_every_docker_compose_port_binds_loopback_by_default so the main rule "
            f"covers it (items now: {items})"
        )
