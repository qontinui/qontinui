"""Static checks on the llama-swap image's Aria-UI backend: its venv, its supply-chain pins,
and the entries and images plan phase 2 removed.

The Aria venv (plan 2026-12-07-the-llama-swap-images-aria-venv-pins-a-transformers-with-six-
high-advisories-that-no-scanner-sees, Phase 1) is built from a hash-locked requirements file
on Stage 3's CPython, with no system site-packages, so Trivy and Dependabot see every
advisory and nothing is inherited from vLLM's install. The weights revision is pinned in the
Dockerfile download and in the llama-swap `cmd` for Aria-UI-base.
"""

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
DOCKER = REPO / "docker"
DOCKERFILE = REPO / "docker" / "llama-swap" / "Dockerfile"
CONFIG = REPO / "docker" / "llama-swap" / "config.yaml"
COMPOSE = REPO / "docker" / "llama-swap" / "docker-compose.yml"
CI = REPO / ".github" / "workflows" / "ci.yml"
LOCK = REPO / "docker" / "aria-ui" / "requirements-aria.txt"
RUNTIME_LOCK = REPO / "docker" / "imagegen" / "requirements-runtime.txt"

SHA_RE = re.compile(r"\b[0-9a-f]{40}\b")


def _logical_lines(path: Path) -> list[str]:
    """Join backslash continuations into one line per instruction."""
    out: list[str] = []
    buf = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.lstrip().startswith("#"):
            continue
        if raw.rstrip().endswith("\\"):
            buf += raw.rstrip()[:-1] + " "
            continue
        out.append((buf + raw).strip())
        buf = ""
    if buf:
        out.append(buf.strip())
    return out


def _lock_requirements(path: Path) -> list[tuple[str, str, bool]]:
    """(name, version spec, has_hash) for each requirement in a pip-compile style lock."""
    reqs: list[tuple[str, str, bool]] = []
    for line in _logical_lines(path):
        if not line or line.startswith(("-", "--")):
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)(==|>=|~=|<=|>|<)?([^\s;]*)", line)
        assert m, line
        reqs.append((m.group(1).lower(), (m.group(2) or "") + m.group(3), "--hash=sha256:" in line))
    return reqs


def _version(reqs, name: str) -> tuple[int, ...]:
    spec = {n: v for n, v, _ in reqs}[name]
    assert spec.startswith("=="), (name, spec)
    return tuple(int(p) for p in re.findall(r"\d+", spec[2:].split("+")[0]))


def test_aria_lock_is_hash_locked_with_lifted_floors():
    reqs = _lock_requirements(LOCK)
    assert reqs, "empty lock"
    for name, spec, has_hash in reqs:
        assert spec.startswith("=="), f"{name} is not pinned with ==: {spec!r}"
        assert has_hash, f"{name} carries no --hash="
    assert _version(reqs, "accelerate") >= (1, 15, 0)
    assert _version(reqs, "pillow") >= (13, 0, 0)


def test_aria_lock_lifts_transformers():
    """Phase 3: the Aria backend runs transformers' native Aria, at or above the plan's 5.10.0
    floor, off the 4.45.0 line and its advisories."""
    assert _version(_lock_requirements(LOCK), "transformers") >= (5, 10, 0)


def test_aria_backend_files_are_copied():
    """serve.py imports aria_inputs and reads aria_config.json beside it, so the image carries
    all three."""
    copies = [ln for ln in _logical_lines(DOCKERFILE) if ln.startswith("COPY aria-ui/")]
    copied = {Path(src).name for ln in copies for src in ln.split()[1:-1]}
    assert {"serve.py", "aria_inputs.py", "aria_config.json"} <= copied, copies


def test_aria_venv_is_isolated_on_the_stage3_interpreter():
    runs = [
        ln
        for ln in _logical_lines(DOCKERFILE)
        if "/opt/venvs/aria-ui" in ln and ln.startswith("RUN") and "venv /opt/venvs/aria-ui" in ln
    ]
    assert len(runs) == 1, runs
    run = runs[0]
    assert "/opt/python/cpython-${IMAGEGEN_PYTHON}-linux-x86_64-gnu/bin/python3" in run
    assert "--system-site-packages" not in run
    assert re.search(r"--require-hashes\s+-r\s+/tmp/aria-requirements\.txt", run), run
    assert any(
        ln.startswith("COPY")
        and "aria-ui/requirements-aria.txt" in ln
        and "/tmp/aria-requirements.txt" in ln
        for ln in _logical_lines(DOCKERFILE)
    )


def test_interpreter_is_copied_before_the_aria_venv_uses_it():
    lines = _logical_lines(DOCKERFILE)
    copy_idx = next(
        i for i, ln in enumerate(lines) if ln.startswith("COPY --from=imagegen-python /opt/python")
    )
    aria_idx = next(i for i, ln in enumerate(lines) if "venv /opt/venvs/aria-ui" in ln)
    assert copy_idx < aria_idx


def test_trivy_reads_every_requirements_lock():
    text = CI.read_text(encoding="utf-8")
    m = re.search(r"TRIVY_FILE_PATTERNS:\s*'pip:([^']+)'", text)
    assert m, "TRIVY_FILE_PATTERNS not found in ci.yml"
    pattern = re.compile(m.group(1))
    for lock in (LOCK, RUNTIME_LOCK):
        assert pattern.fullmatch(lock.name), f"{lock.name} not matched by {m.group(1)!r}"


def test_aria_weights_revision_is_pinned_everywhere():
    download = [
        ln for ln in _logical_lines(DOCKERFILE) if "snapshot_download('Aria-UI/Aria-UI-base'" in ln
    ]
    assert len(download) == 1
    docker_shas = set(re.findall(r"revision='([0-9a-f]{40})'", download[0]))
    assert len(docker_shas) == 1, download[0]
    config = CONFIG.read_text(encoding="utf-8")
    block = re.search(r"Aria-UI/Aria-UI-base:\n\s+cmd: >\n(.*?)\n\s+proxy:", config, re.S)
    assert block, "Aria-UI-base cmd not found"
    cmd_shas = set(re.findall(r"--revision\s+([0-9a-f]{40})\b", block.group(1)))
    assert cmd_shas == docker_shas, (cmd_shas, docker_shas)


def test_no_unlicensed_aria_entry():
    for name in ("llama-swap/config.yaml", "llama-swap/Dockerfile"):
        assert "Aria-UI-context-aware" not in (DOCKER / name).read_text(encoding="utf-8"), name


def test_no_standalone_aria_image():
    assert not (DOCKER / "aria-ui" / "Dockerfile").exists()
    assert not (DOCKER / "aria-ui" / "docker-compose.yml").exists()


def test_the_tracked_compose_publishes_8100_on_loopback_by_default():
    """The tracked compose binds :8100 to 127.0.0.1 unless LLAMA_SWAP_BIND widens it.

    Plan 2026-12-07-spaceship-llama-swap-serves-a-vllm-with-sixty-advisories, Phase 2: a bare
    "8100:8100" publishes on every host interface, so a `docker compose up` from this file
    would expose an unauthenticated model server to the LAN.
    """
    compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert compose["services"]["llama-swap"]["ports"] == ["${LLAMA_SWAP_BIND:-127.0.0.1}:8100:8100"]
