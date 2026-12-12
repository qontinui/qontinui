"""Check pinned Python packages and git commits against the OSV database.

Inputs are `name==version` lines (pip freeze, or `uv export --format requirements-txt
--no-hashes` for a uv lock) and `--commit SHA` values. Extras (`name[extra]==1.0`), a trailing
environment marker, a trailing backslash continuation and its `--hash` lines are accepted. A
local version label such as `2.10.0+cu128` is stripped before the query, and each stripped label
is named in the output. Any other requirement line (a range such as `name>=1.0`, a direct
reference `name @ url`, `-e`, `-r`, a wildcard) is UNSCANNED: it is named in the output and the
run cannot exit clean. pip's index options (`--index-url`, `--extra-index-url`, `-i`,
`--trusted-host`, `--no-index`, `--find-links`, `-f`), which `uv pip compile --emit-index-url` writes
at the top of a lock, say where packages come from and name no requirement, so they are skipped,
each with a `NOTE: index option skipped` line: OSV is asked about the PyPI package either way.

Each finding takes the highest rating across the record and every GHSA and PYSEC alias record
reachable through aliases, followed breadth-first and bounded to MAX_RECORDS records (a longer
chain is UNKNOWN). An alias that OSV lists but does not serve (GET /vulns/<id> answers 404 for an
id another record names) is rated UNRATED and named in the output: OSV imports advisory databases
on its own schedule, so a fresh GHSA can be listed as an alias days before its record exists, and
that is a known gap in the rating, not an outage. A 404 for the finding's own id, which the query
itself listed, is still UNKNOWN. A record's rating is the HIGHEST of its database_specific.severity label and
the CVSS v3 base-score band of each scoreable entry in its top-level `severity` list (bands: 9.0+
CRITICAL, 7.0-8.9 HIGH, 4.0-6.9 MODERATE, 0.1-3.9 LOW). The score is computed from the eight base
metrics only: a temporal or environmental metric (E, RL, RC, CR, IR, AR, MAV..MA) after them is
ignored, not a reason to discard the vector. A record that carries a severity entry which is not
CVSS v3, or a CVSS v3 vector that cannot be scored, is UNRATED whatever its label says, unless a
CRITICAL or HIGH rating (from the label or a scoreable band) governs upward. Across records,
UNRATED ranks above MODERATE and LOW, so an unscorable entry on an alias is never cleared by a
lower rating. A record with no rating anywhere is UNRATED. Inside a finding's alias group of more
than one record, a record with no rating at all is UNRATED too, so an unrated alias is never
cleared by a MODERATE or LOW sibling; a lone record with no rating is UNRATED as before. An
ignore-file entry (`ID exp:YYYY-MM-DD`) applies only while its date is in the future; an
`--accept ID=REASON` applies for good, and an `--accept` with no reason is refused. Both match a
finding only through its DIRECT ids: the finding's own id and the aliases its own record lists.
An id reached only through another alias is rated with the finding but does not accept or ignore
it, so one accepted alias never silences every record in its closure. An OSV reply
over 8 MiB is UNKNOWN: the read stops one byte past the cap and the run refuses rather than parse
a partial or oversized document.

Exit codes. The exit is the first of these that applies, in this order: 3 when any ACTIVE finding
is CRITICAL or HIGH; else 4 when any ACTIVE finding is UNRATED; else 5 when any requirement line
was UNSCANNED; else 0. The UNKNOWN paths that stop before any finding is judged (an unreadable
input, OSV unreachable or incomplete, zero scannable inputs) exit 5 at once. A refused argument
exits 2 before any OSV request. So a run with a blocking finding, an unrated one and an unscanned
line exits 3, and one with an unrated finding and an unscanned line exits 4. Standard library only.
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

OSV_API = "https://api.osv.dev/v1"
TIMEOUT_S = 30
MAX_PAGES = 100
MAX_RECORDS = 50
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MODERATE": 2, "LOW": 1}
# Across the records of one finding, UNRATED sits above MODERATE and LOW: an unscorable entry on an
# alias is not cleared by a lower rating elsewhere in the group. CRITICAL and HIGH still govern.
FINDING_RANK = {"CRITICAL": 5, "HIGH": 4, "UNRATED": 3, "MODERATE": 2, "LOW": 1}
BLOCKING = ("CRITICAL", "HIGH")
ALIAS_PREFIXES = ("GHSA-", "PYSEC-")

EXIT_OK = 0
EXIT_REFUSED = 2
EXIT_BLOCKED = 3
EXIT_UNRATED = 4
EXIT_UNKNOWN = 5

# name, optional [extras], ==, version. Anything else on a requirement line is unscannable.
_PIN = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9._-]*)(\[[A-Za-z0-9._,\s-]*\])?==([A-Za-z0-9][A-Za-z0-9._+!-]*)$"
)
_HASH_CONTINUATION = re.compile(r"^--hash[=\s]")
_INDEX_OPTION = re.compile(
    r"^(--index-url|--extra-index-url|-i|--trusted-host|--no-index|--find-links|-f)(\s|=|$)"
)
_COMMENT_TAIL = re.compile(r"\s+#.*$")
_LOCAL_LABEL = re.compile(r"\+[A-Za-z0-9.]+$")
_IGNORE = re.compile(r"^(\S+)\s+exp:(\d{4}-\d{2}-\d{2})")
_CVSS_V3 = re.compile(r"^CVSS:3\.[01]/")

# CVSS v3.x base-score weights (FIRST, CVSS v3.1 specification section 7.4).
_AV = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2}
_AC = {"L": 0.77, "H": 0.44}
_UI = {"N": 0.85, "R": 0.62}
_PR = {"N": (0.85, 0.85), "L": (0.62, 0.68), "H": (0.27, 0.5)}  # (scope unchanged, scope changed)
_CIA = {"H": 0.56, "L": 0.22, "N": 0.0}
# Only these eight are scored. Temporal (E, RL, RC) and environmental (CR, IR, AR and the modified
# MAV..MA) metrics may follow them in a vector, and are ignored.
_CVSS_BASE_METRICS = ("AV", "AC", "PR", "UI", "S", "C", "I", "A")


class OsvUnreachable(Exception):
    """OSV could not be asked, did not answer, answered a partial page, or answered a malformed
    record: the result is UNKNOWN."""


class RecordNotServed(Exception):
    """OSV answered 404 for one vuln id: it does not hold that record. Distinct from an outage, so
    an alias OSV lists but has not imported yet is rated UNRATED instead of stopping the run."""


class InputUnreadable(Exception):
    """A requirements or ignore file that cannot be read as UTF-8 text: the result is UNKNOWN."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuses every redirect. Returning None makes urllib raise HTTPError with the 3xx status, so
    a Location is never requested: a redirected POST must not become a GET to another target."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


# No proxy handler: an environment proxy would see the query. Same opener as validate_entries.py.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


class OsvClient:
    """The three OSV calls this check makes. Tests substitute an object with the same methods."""

    def query(self, name: str, version: str) -> list[str]:
        return self._all_ids({"version": version, "package": {"name": name, "ecosystem": "PyPI"}})

    def query_commit(self, sha: str) -> list[str]:
        return self._all_ids({"commit": sha})

    def vuln(self, vuln_id: str) -> dict[str, Any]:
        # One path segment: a "/" or "?" in an id is percent-encoded, never read as path or query.
        return self._call("GET", f"/vulns/{urllib.parse.quote(vuln_id, safe='')}", None)

    def _all_ids(self, body: dict[str, Any]) -> list[str]:
        """Follow next_page_token until it is absent. A token that never ends is UNKNOWN."""
        ids: list[str] = []
        for _ in range(MAX_PAGES):
            response = self._call("POST", "/query", body)
            ids.extend(_vuln_ids(response))
            token = response.get("next_page_token")
            if not token:
                return ids
            body = {**body, "page_token": token}
        raise OsvUnreachable(f"/query: more than {MAX_PAGES} pages; the result is incomplete")

    def _call(self, method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            OSV_API + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with _OPENER.open(request, timeout=TIMEOUT_S) as response:
                # One byte past the cap tells an over-long reply from one exactly at it.
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise OsvUnreachable(
                    f"{path}: reply is over {MAX_RESPONSE_BYTES} bytes; the result is incomplete"
                )
            parsed = json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Only a GET of one record can be "not served"; a 404 on /query, or any other status
            # (a refused redirect included), is UNKNOWN like every other failed call.
            if exc.code == 404 and method == "GET":
                raise RecordNotServed(path) from exc
            raise OsvUnreachable(f"{path}: {type(exc).__name__}: {exc}") from exc
        except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
            # A truncated or malformed reply (IncompleteRead, BadStatusLine) is UNKNOWN, as is a
            # refused connection: the check must not exit with a traceback.
            raise OsvUnreachable(f"{path}: {type(exc).__name__}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise OsvUnreachable(f"{path}: response is not an object")
        return parsed


def _vuln_ids(response: dict[str, Any]) -> list[str]:
    vulns = response.get("vulns", [])
    if not isinstance(vulns, list) or not all(
        isinstance(item, dict) and isinstance(item.get("id"), str) for item in vulns
    ):
        raise OsvUnreachable("/query: malformed reply; vulns is not a list of records with an id")
    return [item["id"] for item in vulns]


def _read_text(path: Path) -> str:
    """The file's text. A file that cannot be read as UTF-8 is an input UNKNOWN, not a traceback."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise InputUnreadable(f"{path}: {type(exc).__name__}: {exc}") from exc


@dataclass(frozen=True)
class Finding:
    """One vulnerability on one subject.

    `group` is every id the alias walk reached, and the rating is taken across it. `direct` is the
    finding's own id and its root record's own aliases: an --accept or ignore-file entry matches
    `direct` only, so accepting one id never silences a different record reached transitively.
    `unserved` is every alias OSV listed but answered 404 for; each one counts as UNRATED.
    """

    subject: str
    vuln_id: str
    severity: str
    group: frozenset[str]
    direct: frozenset[str]
    unserved: frozenset[str] = frozenset()


def _roundup(value: float) -> float:
    """CVSS v3.1 Roundup: the smallest one-decimal number not below `value`."""
    as_int = round(value * 100000)
    if as_int % 10000 == 0:
        return as_int / 100000.0
    return (as_int // 10000 + 1) / 10.0


def _cvss3_base(vector: Any) -> float | None:
    """The CVSS v3.0/v3.1 BASE score of a vector, or None when the vector is not a valid one.

    A valid vector carries the eight base metrics. Any temporal or environmental metric after them
    is permitted and ignored, so it can neither hide the base score nor invalidate the vector. A
    vector missing a base metric, or repeating one, is invalid.
    """
    if not isinstance(vector, str) or not _CVSS_V3.match(vector):
        return None
    metrics: dict[str, str] = {}
    for part in vector.split("/")[1:]:
        key, sep, value = part.partition(":")
        if not sep or key in metrics:
            return None
        metrics[key] = value
    if not set(_CVSS_BASE_METRICS) <= set(metrics) or metrics["S"] not in ("U", "C"):
        return None
    changed = metrics["S"] == "C"
    try:
        exploitability_parts = [
            _AV[metrics["AV"]],
            _AC[metrics["AC"]],
            _PR[metrics["PR"]][1 if changed else 0],
            _UI[metrics["UI"]],
        ]
        cia = [_CIA[metrics[key]] for key in ("C", "I", "A")]
    except KeyError:
        return None
    iss = 1.0 - (1.0 - cia[0]) * (1.0 - cia[1]) * (1.0 - cia[2])
    if changed:
        impact = 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15
    else:
        impact = 6.42 * iss
    exploitability = 8.22 * exploitability_parts[0] * exploitability_parts[1]
    exploitability *= exploitability_parts[2] * exploitability_parts[3]
    if impact <= 0:
        return 0.0
    total = impact + exploitability
    if changed:
        total *= 1.08
    return _roundup(min(total, 10.0))


def _band(score: float) -> str | None:
    if score >= 9.0:
        return "CRITICAL"
    if score >= 7.0:
        return "HIGH"
    if score >= 4.0:
        return "MODERATE"
    if score >= 0.1:
        return "LOW"
    return None


def _severity_of(record: dict[str, Any]) -> str | None:
    """The record's rating: the highest of the label and each scoreable CVSS v3 band.

    None when nothing rates the record. UNRATED when a severity entry is present that cannot be
    scored (not CVSS v3, or a v3 vector that is invalid): such an entry makes the label untrusted,
    so the label alone never clears the record. A CRITICAL or HIGH rating still governs upward.
    """
    candidates: list[str] = []
    database = record.get("database_specific")
    value = database.get("severity") if isinstance(database, dict) else None
    if isinstance(value, str) and value.upper() in SEVERITY_RANK:
        candidates.append(value.upper())
    unscorable = False
    for entry in record.get("severity") or []:
        kind = entry.get("type") if isinstance(entry, dict) else None
        if not isinstance(kind, str) or not kind.startswith("CVSS_V3"):
            unscorable = True
            continue
        score = _cvss3_base(entry.get("score"))
        if score is None:
            unscorable = True
            continue
        band = _band(score)
        if band is not None:
            candidates.append(band)
    top = max(candidates, key=SEVERITY_RANK.__getitem__) if candidates else None
    if unscorable and top not in ("CRITICAL", "HIGH"):
        return "UNRATED"
    return top


def _check_record(record: Any, vuln_id: str) -> dict[str, Any]:
    """A vuln record must be an object whose aliases are strings and whose severity data is shaped."""
    if not isinstance(record, dict):
        raise OsvUnreachable(f"/vulns/{vuln_id}: malformed reply; it is not a record")
    aliases = record.get("aliases")
    if aliases is not None and (
        not isinstance(aliases, list) or not all(isinstance(alias, str) for alias in aliases)
    ):
        raise OsvUnreachable(f"/vulns/{vuln_id}: malformed reply; aliases is not a list of ids")
    database = record.get("database_specific")
    if database is not None and not isinstance(database, dict):
        raise OsvUnreachable(
            f"/vulns/{vuln_id}: malformed reply; database_specific is not an object"
        )
    severity = record.get("severity")
    if severity is not None and not isinstance(severity, list):
        raise OsvUnreachable(f"/vulns/{vuln_id}: malformed reply; severity is not a list")
    return record


def _finding(client: Any, subject: str, vuln_id: str) -> Finding:
    """The rating is the highest across the record and every alias record reachable from it.

    Breadth-first over the set of records, so a sibling reachable only through another alias is
    fetched and rated. The walk is bounded to MAX_RECORDS: a set that keeps growing is UNKNOWN.
    """
    group: set[str] = {vuln_id}
    direct: set[str] = {vuln_id}
    ratings: list[str | None] = []
    unserved: set[str] = set()
    fetched: set[str] = set()
    queue = [vuln_id]
    while queue:
        current = queue.pop(0)
        if current in fetched:
            continue
        if len(fetched) >= MAX_RECORDS:
            raise OsvUnreachable(
                f"{vuln_id}: more than {MAX_RECORDS} alias records; the rating is incomplete"
            )
        fetched.add(current)
        try:
            record = _check_record(client.vuln(current), current)
        except RecordNotServed as exc:
            if current == vuln_id:
                raise OsvUnreachable(
                    f"/vulns/{vuln_id}: the query listed it, but OSV does not serve the record"
                ) from exc
            # An alias OSV has not imported yet: its rating is unknown, so it cannot be cleared.
            unserved.add(current)
            ratings.append("UNRATED")
            continue
        aliases = record.get("aliases") or []
        if current == vuln_id:
            direct |= set(aliases)
        group |= {current, *aliases}
        ratings.append(_severity_of(record))
        queue.extend(alias for alias in aliases if alias.startswith(ALIAS_PREFIXES))
    # In a group of more than one record, a record nothing rates is UNRATED, not dropped: an
    # unrated alias must not be cleared by a MODERATE or LOW rating on a sibling record.
    if len(fetched) > 1:
        ratings = ["UNRATED" if rating is None else rating for rating in ratings]
    rated = [rating for rating in ratings if rating is not None]
    severity = max(rated, key=FINDING_RANK.__getitem__) if rated else "UNRATED"
    return Finding(
        subject, vuln_id, severity, frozenset(group), frozenset(direct), frozenset(unserved)
    )


def _load_ignores(path: Path, today: date) -> set[str]:
    """IDs whose ignore is still live. An entry with no exp: date never applies.

    Raises ValueError for an exp: date that is not a real calendar day (2026-02-30), so the caller
    refuses the run rather than reading the entry as absent or crashing.
    """
    if not path.exists():
        return set()
    live: set[str] = set()
    for line in _read_text(path).splitlines():
        match = _IGNORE.match(line.strip())
        if match and date.fromisoformat(match.group(2)) > today:
            live.add(match.group(1))
    return live


def _packages(path: Path) -> tuple[list[tuple[str, str]], list[str]]:
    """(scannable (name, query version) pairs, unscannable lines named as file:line)."""
    pins: list[tuple[str, str]] = []
    unscanned: list[str] = []
    for number, raw in enumerate(_read_text(path).splitlines(), start=1):
        line = _COMMENT_TAIL.sub("", raw).strip()
        if not line or line.startswith("#") or _HASH_CONTINUATION.match(line):
            continue
        if _INDEX_OPTION.match(line):
            # Named, not silent: an extra index, a wheel directory or --no-index means a pin may
            # come from somewhere other than PyPI, while OSV is asked about the PyPI package.
            print(f"NOTE: index option skipped ({path}:{number}): {line}")
            continue
        line = line.split(";", 1)[0].strip()  # an environment marker does not change the pin
        if line.endswith("\\"):
            line = line[:-1].strip()
        match = _PIN.match(line)
        if match is None:
            unscanned.append(f"{path}:{number}: {raw.strip()}")
            continue
        name, _extras, version = match.groups()
        clean = _LOCAL_LABEL.sub("", version)
        if clean != version:
            print(f"stripped local label: {name}=={version} queried as {name}=={clean}")
        pins.append((name, clean))
    return pins, unscanned


def _collect(pins: list[tuple[str, str]], commits: list[str], client: Any) -> list[Finding]:
    findings: list[Finding] = []
    for name, version in pins:
        subject = f"{name}=={version}"
        for vuln_id in client.query(name, version):
            findings.append(_finding(client, subject, vuln_id))
    for sha in commits:
        for vuln_id in client.query_commit(sha):
            findings.append(_finding(client, f"commit {sha[:12]}", vuln_id))
    return findings


def main(argv: list[str], client: Any | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--ignore-file", type=Path, default=Path(".trivyignore"))
    parser.add_argument("--accept", action="append", default=[], metavar="ID=REASON")
    parser.add_argument("--commit", action="append", default=[], metavar="SHA")
    args = parser.parse_args(argv)

    accepted: set[str] = set()
    for item in args.accept:
        entry_id, sep, reason = item.partition("=")
        entry_id, reason = entry_id.strip(), reason.strip()
        if not sep or not entry_id or not reason:
            print(f"REFUSED: --accept needs ID=REASON with a reason, got {item!r}", file=sys.stderr)
            return EXIT_REFUSED
        # Stored stripped, so "GHSA-y =reviewed" matches the finding whose id is GHSA-y.
        accepted.add(entry_id)

    # Read before any network call, so a refused ignore file costs no OSV requests.
    try:
        ignored = _load_ignores(args.ignore_file, date.today())
    except ValueError as exc:
        print(f"REFUSED: --ignore-file {args.ignore_file}: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except InputUnreadable as exc:
        print(f"UNKNOWN: unreadable --ignore-file: {exc}")
        return EXIT_UNKNOWN

    pins: list[tuple[str, str]] = []
    unscanned: list[str] = []
    try:
        for path in args.files:
            found, skipped = _packages(path)
            pins.extend(found)
            unscanned.extend(skipped)
    except InputUnreadable as exc:
        print(f"UNKNOWN: unreadable requirements file: {exc}")
        return EXIT_UNKNOWN
    for line in unscanned:
        print(f"UNSCANNED {line}")
    if not pins and not args.commit:
        print(
            "UNKNOWN: no scannable inputs (no name==version pins and no --commit); not a clean result"
        )
        return EXIT_UNKNOWN

    try:
        findings = _collect(pins, args.commit, client if client is not None else OsvClient())
    except OsvUnreachable as exc:
        print(f"UNKNOWN: OSV unreachable or incomplete: {exc}")
        return EXIT_UNKNOWN

    blocking = unrated = False
    for finding in findings:
        # Matched against the direct ids only: an alias of an alias is a different record, and an
        # acceptance of it says nothing about this one.
        if finding.direct & ignored:
            status = "IGNORED"
        elif finding.direct & accepted:
            status = "ACCEPTED"
        else:
            status = "ACTIVE"
            blocking |= finding.severity in BLOCKING
            unrated |= finding.severity == "UNRATED"
        print(f"{finding.severity:<9} {status:<9} {finding.vuln_id:<24} {finding.subject}")
        for alias in sorted(finding.unserved):
            print(f"          alias not served by OSV (rated UNRATED): {alias}")
    if not findings:
        print("no known vulnerabilities")
    if blocking:
        return EXIT_BLOCKED
    if unrated:
        return EXIT_UNRATED
    if unscanned:
        print(
            f"UNKNOWN: {len(unscanned)} requirement line(s) could not be scanned; not a clean result"
        )
        return EXIT_UNKNOWN
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
