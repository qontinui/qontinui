"""Render a host's llama-swap deploy config from the repository's source config.

The source is docker/llama-swap/config.yaml at a named commit. Drops remove entries a host does
not serve. The output is a rendered artifact: a host's rendered config lives in qontinui-stack at
local/llama-swap/<host>/config.yaml and changes by a PR there (README, "Rendering a host's deploy
config"). Needs PyYAML.

The header's blob is the one git holds at --source-ref (`<sha>:<path>`), not one computed from
the file. The file's own bytes must hash to that blob, or the render is refused: a modified copy
never gets the clean ref's blob stamped on it.

Exit codes: 2 an argument holds a newline or carriage return, or --out is the --source file; 3 a
--drop id is absent from the source; 4 an entry carries a metadata.qontinui_capability key (null
included) that --allow-capability does not name (by model id); 5 an entry's cmd does not bind
--host 127.0.0.1 in every --host form it uses, names 0.0.0.0, or holds a newline; a cmd that
carries a URL-valued argument (refused by design, see the README); a cmd whose other listener flag
(--bind, --listen, --addr, --host-ip) does not name 127.0.0.1; a cmd with any bind-ish flag whose
value is a foreign address (see "Bind-ish flags" below); an entry's proxy
(the upstream llama-swap sends requests to) is not http://127.0.0.1:<port> or ${PORT}; any other
string in an entry, at any depth (env included), that holds "://" and is not that loopback URL
form; a mapping repeats a key (PyYAML would keep the last and drop the rest); or git cannot
name the blob at --source-ref, or the file's bytes are not that blob; or the source holds a plain
scalar that YAML 1.1 and 1.2 read differently (yes, no, on, off, y, n in any case; a leading-zero
integer such as 0755; an underscored or sexagesimal number). PyYAML reads those as 1.1 does, and
re-emitting them would change their value, so such a source is refused and the scalar must be
quoted. Also 5: a plain scalar whose text is not its canonical re-emission (1.10, 0x1F, .5, a
timestamp in another form), since re-emitting it would rewrite the text; an empty plain value
(`key:` with nothing after it), which is refused with "empty plain value is refused: write it
explicitly" (write `null` or `~`, which render and keep the value null); and a source that cannot
be read, is not UTF-8 or YAML, has no models mapping, or has an entry that is not a mapping. A cmd
is written verbatim: no whitespace inside it is altered.

Bind-ish flags. A flag whose name contains one of host, bind, listen, addr, address, ip, hostname
or server is bind-ish. Its value, in `--flag VALUE` or `--flag=VALUE` form, is refused (exit 5)
when it is an address or hostname other than the loopback values 127.0.0.1 and localhost: a dotted
IPv4 quad, anything with a colon (IPv6, host:port), or a hostname with a letter in it. A value
that is not address-like (a path, a number, a word after a flag that is not a bind-ish flag) is not
refused, so `--seed 10` and `--pipeline-parallel-size 2` render. Address flags are narrower and
stricter: a flag whose LAST `-`/`_`-separated segment EQUALS one of those words (`--ip`,
`--grpc-host`, `--bind-addr`, `--listen-ip`), or is one of the listed unseparated compounds of them
(`--hostaddr`, `--bindip`, `--listenaddr`, `--serverip`, ...; _ADDRESS_COMPOUNDS), must have the
value 127.0.0.1 or localhost exactly, so a bare number, which inet_aton reads as an address
(`--ip 0` is 0.0.0.0), is refused there. A word that merely ends in one of them is not an address
flag: `--skip 1`, `--clip-skip 2` and `--observer 1` render, and so does `--server-port 8080`
(its last segment is `port`).

RPC servers. llama.cpp's `--rpc` takes scheme-less servers, `host:port[,host:port]` (llama.cpp
`common/arg.cpp`, whose `--rpc SERVERS` help reads "comma-separated list of RPC servers
(host:port)"), which the URL check cannot see. Each server of `--rpc X` or `--rpc=X` (split on
commas) must be `host:port` with host 127.0.0.1 or localhost and a port in 1..65535, or the render
exits 5 (`--rpc 192.168.1.5:50052`, a LAN server after a loopback one, `--rpc=box.lan:1`,
`--rpc 127.0.0.1:99999`). An empty element (a trailing or doubled comma, or a valueless `--rpc`)
is refused too, and named `<empty>` in the message. No scheme is required. The `--host` flag keeps its stricter rule: every
`--host` value must be exactly 127.0.0.1.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from yaml.resolver import Resolver

HEADER = "# RENDERED by docker/llama-swap/render_deploy_config.py - do not edit; re-render instead."
LOOPBACK = "127.0.0.1"

EXIT_REFUSED = 2
EXIT_ABSENT_DROP = 3
EXIT_CAPABILITY = 4
EXIT_NON_LOOPBACK = 5
EXIT_UNVERIFIED_BLOB = 5
EXIT_YAML11_SCALAR = 5
EXIT_DUPLICATE_KEY = 5
EXIT_NONCANONICAL = 5
EXIT_MALFORMED_SOURCE = 5
EXIT_UNREADABLE_SOURCE = 5
GIT_TIMEOUT_S = 30
_BLOB_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# Plain scalars that YAML 1.1 (PyYAML's resolver) and YAML 1.2 read differently. A bool word is a
# YAML 1.1 bool; a number is refused when PyYAML resolves it as an int or float and it carries an
# underscore or a sexagesimal colon; a leading-zero integer is refused by its text.
_YAML11_BOOL_WORD = re.compile(r"yes|no|on|off|y|n", re.IGNORECASE)
_YAML11_LEADING_ZERO = re.compile(r"[-+]?0\d[\d_]*")
_NUMBER_TAGS = frozenset({"tag:yaml.org,2002:int", "tag:yaml.org,2002:float"})
_PYYAML_RESOLVER = Resolver()
# The loopback upstream llama-swap proxies to: a literal 127.0.0.1, a port or ${PORT}, and an
# optional path. Anything else (a LAN address, localhost, 0.0.0.0, a userinfo@ trick) is refused.
_LOOPBACK_URL = re.compile(r"http://127\.0\.0\.1:(\$\{PORT\}|\d{1,5})(/\S*)?")
# Flags beside --host that also choose a listening address. Each must name the loopback literal too,
# or the cmd would listen off-loopback while --host looks clean.
_LISTENER_FLAGS = ("--bind", "--listen", "--addr", "--host-ip")
# A flag whose name holds one of these words is bind-ish: its value, if it is an address or a
# hostname, must be a loopback value. The loopback values for these flags are 127.0.0.1 and localhost.
_BIND_WORDS = ("host", "bind", "listen", "addr", "address", "ip", "hostname", "server")
_LOOPBACK_VALUES = frozenset({LOOPBACK, "localhost"})
# A flag whose LAST `-`/`_` segment is one of these words names an address outright (--ip,
# --grpc-host, --bind-addr, --listen-ip). Its value must be exactly a loopback value: a bare number
# there is inet_aton shorthand for an address (`--ip 0` is 0.0.0.0, 2130706433 is 127.0.0.1, 10.1 is
# 10.0.0.1), which the address-like test below would let through. A flag that only CONTAINS a word
# (--pipeline-parallel-size, --server-port) keeps the address-like test, so its numbers render.
_ADDRESS_SEGMENT = re.compile(r"[-_]")
# Unseparated compounds of the address words that name an address too (--hostaddr, --bindip).
# Listed, not matched by suffix: a suffix rule would catch --skip, --clip-skip and --observer.
_ADDRESS_COMPOUNDS = frozenset(
    prefix + suffix
    for prefix in ("host", "bind", "listen", "server", "ip")
    for suffix in ("addr", "address", "ip", "host")
    if prefix != suffix
)
# llama.cpp's --rpc takes scheme-less servers, `host:port[,host:port]` (llama.cpp common/arg.cpp:
# `--rpc SERVERS`, "comma-separated list of RPC servers (host:port)"): no "://" for the URL check to
# see, so each server is checked here. The host must be a loopback value and the port 1..65535.
_RPC_SERVER = re.compile(r"(127\.0\.0\.1|localhost):(\d{1,5})")
_MAX_PORT = 65535
_IPV4 = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}")
_HOSTNAME = re.compile(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*")


class Refusal(Exception):
    """A refusal the spec names: the exit code and the reason printed to stderr."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class _OneLineDumper(yaml.SafeDumper):
    """A SafeDumper that writes a string holding a newline double-quoted (one physical line)."""


def _represent_text(dumper: yaml.SafeDumper, data: str) -> yaml.ScalarNode:
    style = '"' if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


_OneLineDumper.add_representer(str, _represent_text)


def blob_id(data: bytes) -> str:
    """The git blob id of `data`: sha1 over the header "blob <len>\\0" and the bytes."""
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def _git_blob(source_ref: str, source: Path) -> str | None:
    """The blob id git holds at `<sha>:<path>`, or None when git cannot name a blob there.

    A ref that names a tree or a commit is refused: its object type must be `blob`. Runs in the
    source's own directory, so the repository is the one the file lives in; no shell is involved.
    """

    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=source.parent,
                capture_output=True,
                text=True,
                timeout=GIT_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    blob = git("rev-parse", "--verify", "--quiet", source_ref)
    if blob is None or not _BLOB_ID.fullmatch(blob):
        return None
    return blob if git("cat-file", "-t", blob) == "blob" else None


def _drop(
    models: dict[str, Any], drop: list[str], drop_if_present: list[str]
) -> tuple[list[str], list[str]]:
    dropped: list[str] = []
    for model_id in drop:
        if model_id not in models:
            raise Refusal(EXIT_ABSENT_DROP, f"--drop {model_id}: the source does not hold it")
        del models[model_id]
        dropped.append(model_id)
    absent: list[str] = []
    for model_id in drop_if_present:
        if model_id in models:
            del models[model_id]
            dropped.append(model_id)
        else:
            absent.append(model_id)
    return dropped, absent


def _flag_values(cmd: str, flags: tuple[str, ...]) -> list[str] | None:
    """Every value the cmd gives one of `flags`, in the `--flag X` or `--flag=X` form.

    A value is the inline form or the next token, unless that token is itself a flag (or there is
    none): then the value is empty, as in _foreign_bind_values, so `--rpc --port 1` reads as a
    valueless --rpc rather than an --rpc whose value is `--port`.
    None when the cmd cannot be split into tokens, which no flag reading can vouch for.
    """
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        return None
    values: list[str] = []
    for index, token in enumerate(tokens):
        name, sep, inline = token.partition("=")
        if name not in flags:
            continue
        if sep:
            values.append(inline)
        else:
            following = tokens[index + 1] if index + 1 < len(tokens) else ""
            values.append("" if following.startswith("-") else following)
    return values


def _binds_loopback_only(cmd: str) -> bool:
    values = _flag_values(cmd, ("--host",))
    return values is not None and bool(values) and all(value == LOOPBACK for value in values)


def _listens_only_on_loopback(cmd: str) -> bool:
    """Whether every other listener flag the cmd names is the loopback literal. A flag it does not
    name is no reason to refuse, so an absent flag passes."""
    values = _flag_values(cmd, _LISTENER_FLAGS)
    return values is not None and all(value == LOOPBACK for value in values)


def _foreign_bind_values(cmd: str) -> list[str]:
    """Every bind-ish flag the cmd gives an address or hostname other than a loopback value.

    Each is named as `flag=value`. A value is the inline form or the next token, unless that token
    is itself a flag. A cmd that cannot be split into tokens is refused by _binds_loopback_only
    before this runs, so a split failure here reads as no values.
    """
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        return []
    foreign: list[str] = []
    for index, token in enumerate(tokens):
        if not token.startswith("-"):
            continue
        name, sep, inline = token.partition("=")
        if not any(word in name.lower() for word in _BIND_WORDS):
            continue
        if sep:
            value = inline
        elif index + 1 < len(tokens) and not tokens[index + 1].startswith("-"):
            value = tokens[index + 1]
        else:
            continue
        if _is_address_flag(name):
            if value not in _LOOPBACK_VALUES:
                foreign.append(f"{name}={value}")
        elif _is_foreign_address(value):
            foreign.append(f"{name}={value}")
    return foreign


def _is_address_flag(name: str) -> bool:
    """Whether a flag's last `-`/`_`-separated segment is an address word or a listed compound.

    Equality, not a suffix or substring: --ip, --grpc-host, --hostaddr and --bindip are address
    flags; --skip, --clip-skip, --observer, --server-port and --pipeline-parallel-size are not.
    """
    last = _ADDRESS_SEGMENT.split(name.lstrip("-").lower())[-1]
    return last in _BIND_WORDS or last in _ADDRESS_COMPOUNDS


def _is_foreign_address(value: str) -> bool:
    """Whether a bind-ish flag's value is an address or hostname other than a loopback value."""
    if value in _LOOPBACK_VALUES:
        return False
    if _IPV4.fullmatch(value) or ":" in value:
        return True
    return _HOSTNAME.fullmatch(value) is not None and re.search(r"[A-Za-z]", value) is not None


def _foreign_rpc_servers(cmd: str) -> list[str]:
    """Every --rpc server (`--rpc X` or `--rpc=X`, X split on commas) that is not loopback host:port.

    A cmd that cannot be split into tokens is refused by _binds_loopback_only before this runs.
    """
    values = _flag_values(cmd, ("--rpc",)) or []
    # An empty element (a trailing or doubled comma, a valueless --rpc) is named <empty>, so the
    # refusal never lists a blank.
    return [
        server.strip() or "<empty>"
        for value in values
        for server in value.split(",")
        if not _is_loopback_rpc_server(server.strip())
    ]


def _is_loopback_rpc_server(server: str) -> bool:
    """`127.0.0.1:<port>` or `localhost:<port>` with the port in 1..65535."""
    match = _RPC_SERVER.fullmatch(server)
    return match is not None and 1 <= int(match.group(2)) <= _MAX_PORT


def _string_leaves(value: Any, path: str) -> list[tuple[str, str]]:
    """Every string in a parsed value at any depth, with the path that names it."""
    if isinstance(value, str):
        return [(path, value)]
    if isinstance(value, dict):
        found: list[tuple[str, str]] = []
        for key, item in value.items():
            found.extend(_string_leaves(item, f"{path}.{key}"))
        return found
    if isinstance(value, list):
        found = []
        for index, item in enumerate(value):
            found.extend(_string_leaves(item, f"{path}[{index}]"))
        return found
    return []


def _is_yaml11_only(value: str) -> bool:
    """Whether a plain scalar reads differently under YAML 1.1 (PyYAML) and YAML 1.2."""
    if _YAML11_BOOL_WORD.fullmatch(value) or _YAML11_LEADING_ZERO.fullmatch(value):
        return True
    # PyYAML's own resolver decides what is a number, so the rule tracks what PyYAML loads.
    tag = _PYYAML_RESOLVER.resolve(yaml.ScalarNode, value, (True, False))
    return tag in _NUMBER_TAGS and ("_" in value or ":" in value)


def _canonical_text(value: str) -> str | None:
    """What PyYAML writes back for the value a plain scalar resolves to, or None when it does not
    load at all. A scalar root is emitted as `<text>\\n...\\n`; the document-end marker is dropped."""
    try:
        resolved = yaml.safe_load(value)
    except yaml.YAMLError:
        return None
    emitted = yaml.safe_dump(resolved, width=float("inf"), allow_unicode=True)
    return emitted.removesuffix("...\n").removesuffix("\n")


def _plain_scalars(root: yaml.Node) -> list[yaml.ScalarNode]:
    """The plain scalar nodes of a composed tree (style None; quoted and block ones are strings in
    both YAML versions). A node reached twice through an alias is walked once."""
    found: list[yaml.ScalarNode] = []
    seen: set[int] = set()

    def walk(node: yaml.Node) -> None:
        if id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                walk(key)
                walk(value)
        elif isinstance(node, yaml.SequenceNode):
            for item in node.value:
                walk(item)
        elif isinstance(node, yaml.ScalarNode) and node.style is None:
            found.append(node)

    walk(root)
    return found


def _yaml11_only_scalars(root: yaml.Node) -> list[str]:
    """The plain scalars that YAML 1.1 reads differently from YAML 1.2."""
    return [node.value for node in _plain_scalars(root) if _is_yaml11_only(node.value)]


def _non_canonical_scalars(root: yaml.Node, source_text: str) -> list[str]:
    """The plain scalars whose written text is not what PyYAML would write back for their value.

    Re-emitting such a scalar rewrites it (1.10 becomes 1.1, 0x1F becomes 31, .5 becomes 0.5), so
    the source must hold the canonical spelling. The comparison is against the source text itself,
    so a plain scalar folded over several lines is non-canonical too. An empty plain value is not
    judged here (_empty_plain_scalars refuses it), and `~` is accepted: it is null, and re-emitting
    it as `null` keeps the value.
    """
    found: list[str] = []
    for node in _plain_scalars(root):
        written = source_text[node.start_mark.index : node.end_mark.index]
        if written in ("", "~"):
            continue
        if _canonical_text(node.value) != written:
            found.append(written)
    return found


def _empty_plain_scalars(root: yaml.Node) -> list[int]:
    """The 1-based source lines of each empty plain value (`key:` with nothing after it)."""
    return [node.start_mark.line + 1 for node in _plain_scalars(root) if node.value == ""]


def _duplicate_keys(root: yaml.Node) -> list[str]:
    """Every mapping key that a composed tree repeats within one mapping.

    Walks the node tree before construction, because the constructed dict has already dropped
    the earlier value. A node reached twice through an alias is walked once.
    """
    found: list[str] = []
    seen: set[int] = set()

    def walk(node: yaml.Node | None) -> None:
        if node is None or id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, yaml.MappingNode):
            names: list[str] = []
            for key, value in node.value:
                if isinstance(key, yaml.ScalarNode):
                    if key.value in names:
                        found.append(key.value)
                    names.append(key.value)
                walk(key)
                walk(value)
        elif isinstance(node, yaml.SequenceNode):
            for item in node.value:
                walk(item)

    walk(root)
    return found


def _check_entries(models: dict[str, Any], allow_capability: set[str]) -> None:
    for model_id, entry in models.items():
        if not isinstance(entry, dict):
            raise Refusal(EXIT_MALFORMED_SOURCE, f"{model_id} is not a mapping")
        metadata = entry.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise Refusal(EXIT_MALFORMED_SOURCE, f"{model_id}: metadata is not a mapping")
        # Key presence, not value: an explicit null is still a declared capability.
        if "qontinui_capability" in metadata and model_id not in allow_capability:
            raise Refusal(
                EXIT_CAPABILITY,
                f"{model_id} carries qontinui_capability={metadata['qontinui_capability']!r}; "
                f"pass --allow-capability {model_id}",
            )
        cmd = entry.get("cmd")
        if not isinstance(cmd, str):
            raise Refusal(EXIT_NON_LOOPBACK, f"{model_id}: cmd is missing")
        # A folded `cmd: >` scalar ends in one newline that YAML keeps; only a newline INSIDE the
        # command would break the one-physical-line rule. The value itself is never rewritten.
        inner = cmd.strip()
        if "\n" in inner or "\r" in inner:
            raise Refusal(
                EXIT_NON_LOOPBACK, f"{model_id}: cmd holds a newline; one physical line is required"
            )
        if "0.0.0.0" in cmd or not _binds_loopback_only(cmd):
            raise Refusal(EXIT_NON_LOOPBACK, f"{model_id}: cmd does not bind --host 127.0.0.1")
        # --bind, --listen, --addr and --host-ip choose a listening address too: --host alone is not
        # enough. A flag naming anything but the loopback literal is refused.
        if not _listens_only_on_loopback(cmd):
            raise Refusal(
                EXIT_NON_LOOPBACK,
                f"{model_id}: cmd names a listener flag ({', '.join(_LISTENER_FLAGS)}) "
                "that does not bind 127.0.0.1",
            )
        # Any bind-ish flag (host, bind, listen, addr, address, ip, hostname, server) naming a
        # foreign address or hostname is refused, whichever flag it is.
        foreign = _foreign_bind_values(cmd)
        if foreign:
            raise Refusal(
                EXIT_NON_LOOPBACK,
                f"{model_id}: cmd gives a bind flag a non-loopback address: {', '.join(foreign)}; "
                "only 127.0.0.1 and localhost are allowed",
            )
        # --rpc offloads layers to remote servers named host:port with no scheme, so the URL check
        # below never sees them: each server must be loopback too.
        rpc = _foreign_rpc_servers(cmd)
        if rpc:
            raise Refusal(
                EXIT_NON_LOOPBACK,
                f"{model_id}: cmd names --rpc server(s) off loopback: {', '.join(rpc)}; each must "
                "be 127.0.0.1:<port> or localhost:<port>",
            )
        # `proxy` is where llama-swap sends the inference requests, so it must be the loopback URL
        # whether or not it holds "://": a LAN proxy beside a loopback cmd is a non-loopback upstream.
        if "proxy" in entry and not (
            isinstance(entry["proxy"], str) and _LOOPBACK_URL.fullmatch(entry["proxy"])
        ):
            raise Refusal(
                EXIT_NON_LOOPBACK,
                f"{model_id}: proxy is {entry['proxy']!r}; it must be http://127.0.0.1:<port> "
                "or http://127.0.0.1:${PORT}",
            )
        # Every string that holds "://" is checked at any depth, so a URL under env is no exception.
        for field, value in entry.items():
            if field == "proxy":
                continue
            for path, text in _string_leaves(value, field):
                if "://" not in text or _LOOPBACK_URL.fullmatch(text):
                    continue
                if path == "cmd":
                    # A URL argument (--hf-repo https://...) is refused by design, not by accident.
                    raise Refusal(
                        EXIT_NON_LOOPBACK,
                        f"{model_id}: cmd carries a URL-valued argument, which is refused by "
                        "design (README, Rendering a host's deploy config)",
                    )
                raise Refusal(
                    EXIT_NON_LOOPBACK,
                    f"{model_id}: {path} is {text!r}; a URL in an entry must be "
                    "http://127.0.0.1:<port> or http://127.0.0.1:${PORT}",
                )


def _read_source(source: Path) -> bytes:
    try:
        return source.read_bytes()
    except OSError as exc:
        raise Refusal(EXIT_UNREADABLE_SOURCE, f"cannot read {source}: {exc}") from exc


def _models_of(doc: Any, source: Path) -> dict[str, Any]:
    """The models mapping of a parsed source, every entry of which is a mapping; else refused."""
    models = doc.get("models") if isinstance(doc, dict) else None
    if not isinstance(models, dict):
        raise Refusal(EXIT_MALFORMED_SOURCE, f"{source} holds no models mapping")
    for model_id, entry in models.items():
        if not isinstance(entry, dict):
            raise Refusal(EXIT_MALFORMED_SOURCE, f"{model_id} is not a mapping")
    return models


def _render(args: argparse.Namespace) -> str:
    source_bytes = _read_source(args.source)
    try:
        source_text = source_bytes.decode("utf-8")
        root = yaml.compose(source_text, Loader=yaml.SafeLoader)
        doc = yaml.safe_load(source_text)
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise Refusal(
            EXIT_MALFORMED_SOURCE, f"{args.source} is not a readable YAML document: {exc}"
        ) from exc
    repeated = _duplicate_keys(root)
    if repeated:
        raise Refusal(
            EXIT_DUPLICATE_KEY,
            f"the source repeats key(s) {sorted(set(repeated))}; PyYAML keeps the last value and "
            "drops the others, so the render refuses",
        )
    flagged = _yaml11_only_scalars(root)
    if flagged:
        raise Refusal(
            EXIT_YAML11_SCALAR,
            f"the source holds plain scalar(s) {flagged} that YAML 1.1 and 1.2 read differently; "
            "quote each one in the source",
        )
    empty_lines = _empty_plain_scalars(root)
    if empty_lines:
        raise Refusal(
            EXIT_NONCANONICAL,
            f"the source holds an empty plain value at line(s) {empty_lines}: empty plain value is "
            "refused: write it explicitly (null or ~)",
        )
    drifted = _non_canonical_scalars(root, source_text)
    if drifted:
        raise Refusal(
            EXIT_NONCANONICAL,
            f"the source holds plain scalar(s) {drifted} whose text is not what PyYAML writes "
            "back (re-emitting would change them); write each in its canonical form or quote it",
        )
    models = _models_of(doc, args.source)
    dropped, absent = _drop(models, args.drop, args.drop_if_present)
    _check_entries(models, set(args.allow_capability))
    # The stamp is git's blob for the ref. The file must be that blob, or the header would name
    # a clean commit for bytes it does not hold.
    ref_blob = _git_blob(args.source_ref, args.source)
    if ref_blob is None:
        raise Refusal(
            EXIT_UNVERIFIED_BLOB,
            f"git cannot name a blob at {args.source_ref}; refusing to stamp an unverified blob",
        )
    file_blob = blob_id(source_bytes)
    if file_blob != ref_blob:
        raise Refusal(
            EXIT_UNVERIFIED_BLOB,
            f"{args.source} is blob {file_blob}, but {args.source_ref} is blob {ref_blob}; "
            "the file is not the committed source",
        )
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    header = (
        f"# source: {args.source_ref} blob {ref_blob}; "
        f"dropped: {', '.join(dropped) or 'none'}; "
        f"absent: {', '.join(absent) or 'none'}; rendered_at: {stamp}"
    )
    # width=inf stops folding; _OneLineDumper keeps the trailing newline of a folded `cmd: >`
    # inside double quotes, so the cmd stays on one physical line with its value intact.
    body = yaml.dump(doc, Dumper=_OneLineDumper, sort_keys=False, width=float("inf"))
    return f"{HEADER}\n{header}\n{body}"


def _header_arguments(args: argparse.Namespace) -> list[str]:
    """Every argument that can land in the output header, or in a refusal message."""
    return [args.source_ref, *args.drop, *args.drop_if_present, *args.allow_capability]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-ref", required=True, metavar="SHA:PATH")
    parser.add_argument("--drop", action="append", default=[], metavar="ID")
    parser.add_argument("--drop-if-present", action="append", default=[], metavar="ID")
    parser.add_argument("--allow-capability", action="append", default=[], metavar="ID")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if any("\n" in value or "\r" in value for value in _header_arguments(args)):
        print(
            "render_deploy_config: an argument holds a newline or carriage return", file=sys.stderr
        )
        return EXIT_REFUSED
    # Rendering to the source would overwrite the committed file the header is about.
    if os.path.normcase(str(args.out.resolve())) == os.path.normcase(str(args.source.resolve())):
        print(
            "render_deploy_config: --out is the --source file; refusing to overwrite it",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    try:
        rendered = _render(args)
    except Refusal as exc:
        print(f"render_deploy_config: {exc.message}", file=sys.stderr)
        return exc.code
    args.out.write_text(rendered, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
