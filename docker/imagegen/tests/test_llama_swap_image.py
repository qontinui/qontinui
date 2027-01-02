"""Static checks on the llama-swap image: the Aria-UI and vLLM backend venvs, their
supply-chain pins, the CUDA base, the llama.cpp build, and the entries and images the Aria plan's
phase 2 removed.

The Aria venv (plan 2026-12-07-the-llama-swap-images-aria-venv-pins-a-transformers-with-six-
high-advisories-that-no-scanner-sees, Phase 1) is built from a hash-locked requirements file
on Stage 3's CPython, with no system site-packages, so Trivy and Dependabot see every
advisory and nothing is inherited from the system python3. The weights revision is pinned in
the Dockerfile download and in the llama-swap `cmd` for Aria-UI-base.

The vLLM venv (plan 2026-12-07-spaceship-llama-swap-serves-a-vllm-with-sixty-advisories, Phase 3)
has the same shape, from requirements-vllm.txt, on a CUDA 13.0 base whose major matches the
lock's torch build.
"""

import re
from pathlib import Path

import pytest
import yaml
from dockerfile_parse import instructions

REPO = Path(__file__).resolve().parents[3]
DOCKER = REPO / "docker"
DOCKERFILE = REPO / "docker" / "llama-swap" / "Dockerfile"
CONFIG = REPO / "docker" / "llama-swap" / "config.yaml"
COMPOSE = REPO / "docker" / "llama-swap" / "docker-compose.yml"
CI = REPO / ".github" / "workflows" / "ci.yml"
LOCK = REPO / "docker" / "aria-ui" / "requirements-aria.txt"
RUNTIME_LOCK = REPO / "docker" / "imagegen" / "requirements-runtime.txt"
VLLM_IN = REPO / "docker" / "llama-swap" / "requirements-vllm.in"
VLLM_LOCK = REPO / "docker" / "llama-swap" / "requirements-vllm.txt"
PADDLEOCR_LOCK = REPO / "docker" / "paddleocr" / "requirements-paddleocr.txt"

SHA_RE = re.compile(r"\b[0-9a-f]{40}\b")


def _dockerfile() -> list[str]:
    return instructions(DOCKERFILE.read_text(encoding="utf-8"))


def _lock_lines(path: Path) -> list[str]:
    """A requirements lock's lines with backslash continuations joined (not a Dockerfile)."""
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
    for line in _lock_lines(path):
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
    """The Aria backend runs transformers' native Aria, at or above 5.25.0, the release that
    fixes GHSA-p9cj-vqc4-6qf6 (and off the 4.45.0 line and its advisories)."""
    assert _version(_lock_requirements(LOCK), "transformers") >= (5, 25, 0)


def test_runtime_lock_lifts_transformers():
    """The facade runtime holds transformers at or above 5.25.0, the release that fixes
    GHSA-p9cj-vqc4-6qf6."""
    assert _version(_lock_requirements(RUNTIME_LOCK), "transformers") >= (5, 25, 0)


def test_runtime_lock_holds_the_transitive_advisory_floors():
    """filelock and opentelemetry-api reach the facade runtime only transitively, so nothing
    but the floors in requirements-runtime.in keeps a relock off their vulnerable releases."""
    reqs = _lock_requirements(RUNTIME_LOCK)
    assert _version(reqs, "filelock") >= (4, 3, 0)
    assert _version(reqs, "opentelemetry-api") >= (1, 45, 2)


@pytest.mark.parametrize("lock", [LOCK, RUNTIME_LOCK], ids=["aria", "imagegen"])
def test_the_torch_venv_locks_hold_the_torch_and_setuptools_fixes(lock: Path):
    """torch 2.13.0 fixes GHSA-rrmf-rvhw-rf47; setuptools 84.1.0 fixes GHSA-xmj3-9gf7-h52w (and
    83.0.0 GHSA-h35f-9h28-mq5c). torch caps setuptools below them again on the cu128 index."""
    reqs = _lock_requirements(lock)
    assert _version(reqs, "torch") >= (2, 13, 0)
    assert _version(reqs, "setuptools") >= (84, 1, 0)


def test_aria_backend_files_are_copied():
    """serve.py imports aria_inputs and reads aria_config.json beside it, so the image carries
    all three."""
    copies = [ln for ln in _dockerfile() if ln.startswith("COPY aria-ui/")]
    copied = {Path(src).name for ln in copies for src in ln.split()[1:-1]}
    assert {"serve.py", "aria_inputs.py", "aria_config.json"} <= copied, copies


def test_aria_venv_is_isolated_on_the_stage3_interpreter():
    runs = [
        ln
        for ln in _dockerfile()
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
        for ln in _dockerfile()
    )


def test_interpreter_is_copied_before_the_aria_venv_uses_it():
    lines = _dockerfile()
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
    for lock in (LOCK, RUNTIME_LOCK, VLLM_LOCK, PADDLEOCR_LOCK):
        assert pattern.fullmatch(lock.name), f"{lock.name} not matched by {m.group(1)!r}"


def test_aria_weights_revision_is_pinned_everywhere():
    download = [ln for ln in _dockerfile() if "snapshot_download('Aria-UI/Aria-UI-base'" in ln]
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


# --- Phase 3: the vLLM venv, the CUDA base, the llama.cpp build ---------------------------------
# Plan 2026-12-07-spaceship-llama-swap-serves-a-vllm-with-sixty-advisories. Every expected value is
# spelled as a literal, so a test cannot pass by reading back the constant it checks.


def _runs() -> list[str]:
    return [ln for ln in _dockerfile() if ln.startswith("RUN")]


# `[<interp> -m ]<path>pip[3[.x]] [<global option> [<value>]]... install`: pip takes global
# options, with `=value` or a separate value, before its subcommand.
PIP_INSTALL = re.compile(
    r"(?:(\S+)\s+-m\s+)?(\S*?)\bpip[\d.]*"
    r"(?:\s+--?[\w-]+(?:(?:=|\s+)(?!-)(?!install\b)\S+)?)*\s+install\b"
)


def _pip_runs() -> list[str]:
    return [ln for ln in _runs() if PIP_INSTALL.search(ln)]


def test_no_pip_run_line_installs_vllm():
    """vLLM is installed only from the hash lock, never from a `pip install vllm` line."""
    # A `vllm` package argument (bare, pinned or with extras) in the arguments of a pip install;
    # the venv's own path (/opt/venvs/vllm/bin/pip) and the lock's file name are not one.
    package = re.compile(r"[^&;]*?(?<![/\w-])vllm(?:\[[^\]]*\])?(?:[=<>~!]|\s|$)")
    for run in _pip_runs():
        for m in PIP_INSTALL.finditer(run):
            assert not package.match(run, m.end()), run


def test_no_pip_run_line_installs_outside_a_hash_lock():
    """Every pip install reads a lock with --require-hashes, so Trivy and the dependency graph see
    what the image installs. The system torch, the system vLLM and the PaddleOCR venv's bare pip
    line are gone."""
    for run in _pip_runs():
        assert re.search(r"--require-hashes\s+-r\s+/tmp/[a-z-]+requirements\.txt", run), run


def test_no_pip_install_into_the_system_python():
    """Every pip install runs through a venv's own pip, never the system python3's (Aria plan,
    Phase 5), and no RUN calls the system python3 at all: since the PaddleOCR venv moved to
    Stage 3's CPython (this plan's Phase 5), the system python3 is installed only for
    validation/stub_upstream.py, which llama-swap starts at run time, not at build time."""
    venv_bin = r"/opt/venvs/[a-z0-9_-]+/bin/"
    installs = 0
    for run in _runs():
        for m in PIP_INSTALL.finditer(run):
            installs += 1
            interp, path = m.group(1), m.group(2)
            if interp:
                assert re.fullmatch(venv_bin + r"python[\d.]*", interp) and not path, run
            else:
                assert re.fullmatch(venv_bin, path), run
    assert installs >= 4, installs  # the Aria, vLLM, PaddleOCR and facade venvs

    # The system python3 exactly: not python3-dev, not `uv python install`, not a venv's or
    # the standalone CPython's bin/python3 -- but /usr/bin/python3 and python3.10 are it.
    system_python = re.compile(r"(?<![\w./-])(?:/usr(?:/local)?/bin/)?python3(?:\.\d+)?(?![\w.-])")
    # An apt-get package list may name the python3 package; a command on the same RUN line may not.
    # The list ends at a shell separator, a command substitution or a newline.
    apt_list = re.compile(r"\bapt(?:-get)?\s+(?:-\S+\s+)*install\b[^&;|$`\n]*")
    for run in _runs():
        assert not system_python.search(apt_list.sub("", run)), run


# --- Phase 5: the PaddleOCR venv ----------------------------------------------------------------


def test_paddleocr_venv_is_isolated_on_the_venv_interpreter():
    """The PaddleOCR venv leaves the system python3 (3.10), whose newest Pillow is 12.3.0: it is
    built from Stage 3's CPython with no system site-packages and installed from its hash lock."""
    runs = [ln for ln in _runs() if "-m venv /opt/venvs/paddleocr" in ln]
    assert len(runs) == 1, runs
    run = runs[0]
    assert run.startswith(
        'RUN "/opt/python/cpython-${IMAGEGEN_PYTHON}-linux-x86_64-gnu/bin/python3"'
    ), run
    assert "--system-site-packages" not in run
    assert re.search(r"--require-hashes\s+-r\s+/tmp/paddleocr-requirements\.txt", run), run
    # An import-time break (numpy 2, OpenCV 5, Paddle 3) fails the build, not the first request.
    assert re.search(r"/opt/venvs/paddleocr/bin/python -c \"[^\"]*from paddleocr import", run), run
    lines = _dockerfile()
    copy = [
        ln
        for ln in lines
        if ln.startswith("COPY")
        and "paddleocr/requirements-paddleocr.txt" in ln
        and "/tmp/paddleocr-requirements.txt" in ln
    ]
    assert len(copy) == 1, copy
    interpreter_idx = next(
        i for i, ln in enumerate(lines) if ln.startswith("COPY --from=imagegen-python /opt/python")
    )
    assert interpreter_idx < lines.index(copy[0]) < lines.index(run)


def test_paddleocr_models_are_baked_and_checksummed():
    """PaddleOCR() otherwise fetches its models from a CDN on every container start, and that
    CDN truncated every in-container fetch on 2026-12-13 (the entry then answered HTTP 500)."""
    runs = [ln for ln in _runs() if "/root/.paddleocr/whl/" in ln]
    assert len(runs) == 1, runs
    run = runs[0]
    assert "sha256sum -c -" in run, run
    dests = set(re.findall(r"/root/\.paddleocr/whl/(?:det|rec|cls)/[\w./-]+", run))
    assert dests == {
        "/root/.paddleocr/whl/det/en/en_PP-OCRv3_det_infer",
        "/root/.paddleocr/whl/rec/en/en_PP-OCRv4_rec_infer",
        "/root/.paddleocr/whl/cls/ch_ppocr_mobile_v2.0_cls_infer",
    }, dests
    # Each tar must land in its own model's directory: a swapped pair passes the build's
    # `test -f` probes while PaddleOCR silently loads the wrong model.
    fetches = re.findall(
        r"\bfetch\s+([0-9a-f]{64})\s+(\S+\.tar)\s+(/root/\.paddleocr/whl/[^\s;]+)", run
    )
    assert fetches == [
        (
            "e740eb522521827cc83da3ba33e1c70ccfd9b3cf7d9a24a420ce4ca5ebb8794f",
            "PP-OCRv3/english/en_PP-OCRv3_det_infer.tar",
            "/root/.paddleocr/whl/det/en/en_PP-OCRv3_det_infer",
        ),
        (
            "d5ae153a6fbdacd5776543d3194c4258154ed6f83467d55de1cc345f7dd20322",
            "PP-OCRv4/english/en_PP-OCRv4_rec_infer.tar",
            "/root/.paddleocr/whl/rec/en/en_PP-OCRv4_rec_infer",
        ),
        (
            "507352585040d035da3b1e6374694ad679a850acb0a36a8d0d47984176357717",
            "dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar",
            "/root/.paddleocr/whl/cls/ch_ppocr_mobile_v2.0_cls_infer",
        ),
    ], fetches
    # PaddleOCR looks in $PADDLE_OCR_BASE_DIR, else ~/.paddleocr/: pin it to the baked tree.
    envs = [ln for ln in _dockerfile() if ln.startswith("ENV") and "PADDLE_OCR_BASE_DIR" in ln]
    assert envs and all("PADDLE_OCR_BASE_DIR=/root/.paddleocr/" in ln for ln in envs), envs


def test_paddleocr_lock_is_hash_locked_for_the_venv_interpreter():
    reqs = _lock_requirements(PADDLEOCR_LOCK)
    assert len(reqs) > 20, f"an implausibly small PaddleOCR lock: {len(reqs)} requirements"
    for name, spec, has_hash in reqs:
        assert spec.startswith("=="), f"{name} is not pinned with ==: {spec!r}"
        assert has_hash, f"{name} carries no --hash="
    pinned = {name: spec for name, spec, _ in reqs}
    assert pinned["paddleocr"] == "==2.10.0"
    assert _version(reqs, "paddlepaddle") >= (3, 0, 0)
    header = PADDLEOCR_LOCK.read_text(encoding="utf-8").split("\n--", 1)[0]
    assert re.search(r"--python-version 3\.12(\s|$)", header), header
    assert re.search(r"--exclude-newer \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", header), header


def test_paddleocr_lock_floors_pillow_at_13():
    """Pillow 12.3.0, the newest the system python3 (3.10) can install, carries CRITICAL and HIGH
    advisories in OSV; 13 is the first release fixing them, and serve.py decodes caller-supplied
    images with it."""
    assert _version(_lock_requirements(PADDLEOCR_LOCK), "pillow")[0] >= 13


def test_vllm_lock_is_hash_locked_and_pins_what_the_in_file_pins():
    reqs = _lock_requirements(VLLM_LOCK)
    assert len(reqs) > 100, f"an implausibly small vLLM lock: {len(reqs)} requirements"
    for name, spec, has_hash in reqs:
        assert spec.startswith("=="), f"{name} is not pinned with ==: {spec!r}"
        assert has_hash, f"{name} carries no --hash="
    pinned_in = {name: spec for name, spec, _ in _lock_requirements(VLLM_IN)}
    assert pinned_in["vllm"] == "==0.34.0"
    assert {name: spec for name, spec, _ in reqs}["vllm"] == pinned_in["vllm"]


def test_vllm_lock_targets_the_venv_interpreter_and_the_cooldown():
    header = VLLM_LOCK.read_text(encoding="utf-8").split("\n--", 1)[0]
    assert re.search(r"--python-version 3\.12(\s|$)", header), header
    assert re.search(r"--exclude-newer \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", header), header
    assert "--generate-hashes" in header, header
    interpreter = re.search(
        r"^ARG IMAGEGEN_PYTHON=(\d+\.\d+)\.\d+$", DOCKERFILE.read_text(encoding="utf-8"), re.M
    )
    assert interpreter and interpreter.group(1) == "3.12", interpreter


def test_vllm_venv_is_isolated_on_the_stage3_interpreter():
    runs = [ln for ln in _runs() if "-m venv /opt/venvs/vllm" in ln]
    assert len(runs) == 1, runs
    run = runs[0]
    assert run.startswith(
        'RUN "/opt/python/cpython-${IMAGEGEN_PYTHON}-linux-x86_64-gnu/bin/python3"'
    )
    assert "--system-site-packages" not in run
    assert re.search(r"--require-hashes\s+-r\s+/tmp/vllm-requirements\.txt", run), run
    assert any(
        ln.startswith("COPY")
        and "llama-swap/requirements-vllm.txt" in ln
        and "/tmp/vllm-requirements.txt" in ln
        for ln in _dockerfile()
    )
    lines = _dockerfile()
    copy_idx = next(
        i for i, ln in enumerate(lines) if ln.startswith("COPY --from=imagegen-python /opt/python")
    )
    assert copy_idx < lines.index(run)


def test_every_vllm_entry_runs_from_the_venv():
    models = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["models"]
    vllm_cmds = {mid: m["cmd"] for mid, m in models.items() if "vllm" in m["cmd"]}
    assert len(vllm_cmds) >= 6, sorted(vllm_cmds)
    for mid, cmd in vllm_cmds.items():
        assert cmd.strip().startswith("/opt/venvs/vllm/bin/vllm serve "), (mid, cmd)
    for name in ("config.yaml", "Dockerfile"):
        assert "vllm.entrypoints" not in (DOCKER / "llama-swap" / name).read_text(
            encoding="utf-8"
        ), name


def test_every_vllm_entry_sends_vllm_its_served_name():
    """llama-swap forwards the requested alias unless useModelName is set, and vLLM answers 404
    to any name but the one it serves: the runner's `cua-wsm` got 404 on every request."""
    models = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["models"]
    expected = {
        "ByteDance-Seed/UI-TARS-2B-SFT": "ByteDance-Seed/UI-TARS-2B-SFT",
        "ByteDance-Seed/UI-TARS-7B-SFT": "ByteDance-Seed/UI-TARS-7B-SFT",
        "ByteDance-Seed/UI-TARS-1.5-7B": "ByteDance-Seed/UI-TARS-1.5-7B",
        "qontinui-grounding-v1": "qontinui-grounding-v1",
        "qontinui-grounding-v5": "qontinui-grounding-v5",
        "Zery/CUA_World_State_Model": "Zery/CUA_World_State_Model",
    }
    vllm = {mid: m for mid, m in models.items() if "vllm serve" in m["cmd"]}
    assert sorted(vllm) == sorted(expected)
    for mid, entry in vllm.items():
        args = entry["cmd"].replace("--served-model-name=", "--served-model-name ").split()
        served = (
            args[args.index("--served-model-name") + 1]
            if "--served-model-name" in args
            else args[args.index("serve") + 1]
        )
        assert served == expected[mid], (mid, served)
        assert entry.get("useModelName") == expected[mid], (mid, entry.get("useModelName"))
    assert "cua-wsm" in models["Zery/CUA_World_State_Model"]["aliases"]


def test_the_shipping_alias_is_held_by_grounding_v5_alone():
    """The entry that holds the alias `qontinui-grounding` is the model that shipped."""
    models = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["models"]
    holders = [
        mid for mid, entry in models.items() if "qontinui-grounding" in entry.get("aliases", [])
    ]
    assert holders == ["qontinui-grounding-v5"]


def test_world_state_model_context_holds_two_full_frames():
    """A pre/post pair of 2560x1440 frames plus the judge prompt measured 9,648 prompt tokens on
    vLLM 0.34.0, so a context of 8192 answered every full-resolution pair with HTTP 400."""
    models = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["models"]
    args = models["Zery/CUA_World_State_Model"]["cmd"].split()
    assert int(args[args.index("--max-model-len") + 1]) >= 16384


def test_uitars_15_context_holds_one_full_frame():
    """One 2560x1440 frame plus the ground_click_uitars15 prompt (UI-TARS-1.5's grounding template)
    measured 4,728-4,734 prompt tokens on vLLM 0.34 (2026-12-17), and the SFT prompt 4,687 on vLLM
    0.19 and 0.34, so a context of 4096 answered every full-resolution frame with HTTP 400; 8192
    holds either prompt plus its 128-token reply."""
    models = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["models"]
    args = models["ByteDance-Seed/UI-TARS-1.5-7B"]["cmd"].split()
    assert int(args[args.index("--max-model-len") + 1]) >= 8192


@pytest.mark.parametrize("model", ["ByteDance-Seed/UI-TARS-2B-SFT", "ByteDance-Seed/UI-TARS-7B-SFT"])
def test_uitars_sft_context_holds_one_full_frame(model):
    """The SFT entries' ground_click_uitars prompt on the 1.5 model's frame size measured 4,687
    prompt tokens at 2560x1440, so they need the same 8192 floor."""
    models = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["models"]
    args = models[model]["cmd"].split()
    assert int(args[args.index("--max-model-len") + 1]) >= 8192


def test_cuda_bases_match_and_match_the_lock():
    """Both CUDA stages share one digest-pinned base whose major equals the lock's CUDA toolkit:
    FlashInfer and Triton JIT-compile through torch's cpp_extension, which refuses an nvcc of
    another CUDA major."""
    bases = [ln.split()[1] for ln in _dockerfile() if ln.startswith("FROM nvidia/cuda:")]
    assert len(bases) == 2, bases
    assert bases[0] == bases[1], bases
    m = re.fullmatch(
        r"nvidia/cuda:(\d+)\.(\d+)\.(\d+)-devel-ubuntu22\.04@sha256:[0-9a-f]{64}", bases[0]
    )
    assert m, bases[0]
    assert m.group(1) == "13"
    toolkit = {name: spec for name, spec, _ in _lock_requirements(VLLM_LOCK)}["cuda-toolkit"]
    assert re.fullmatch(r"==(\d+)\.(\d+)\..*", toolkit), toolkit
    assert toolkit.startswith(f"=={m.group(1)}.{m.group(2)}."), (toolkit, bases[0])


def test_llama_cpp_build_excludes_rpc():
    """GGML_RPC=OFF keeps ggml-rpc's advisories (CVE-2026-137567) inapplicable."""
    configure = [ln for ln in _runs() if "cmake -S /src/llama.cpp" in ln]
    assert len(configure) == 1, configure
    assert re.search(r"-DGGML_RPC=OFF(\s|$)", configure[0]), configure[0]
    assert "-DGGML_RPC=ON" not in configure[0]
    assert '-j"${LLAMA_CPP_JOBS:-$(nproc)}"' in configure[0]


def test_llama_cpp_pin_is_a_tag_and_a_full_commit():
    text = DOCKERFILE.read_text(encoding="utf-8")
    tag = re.search(r"^ARG LLAMA_CPP_TAG=(\S+)$", text, re.M)
    commit = re.search(r"^ARG LLAMA_CPP_COMMIT=([0-9a-f]{40})$", text, re.M)
    assert tag and commit, (tag, commit)
    assert tag.group(1) == "v1.1.0"
    assert commit.group(1) == "171527522610996f5f0acf12334e185156ca8f44"


def test_weights_prefetch_is_optional_and_never_uses_the_system_python():
    lines = _dockerfile()
    assert "ARG PREFETCH_WEIGHTS=1" in lines
    downloads = [ln for ln in _runs() if "snapshot_download(" in ln]
    assert len(downloads) == 2, downloads
    for run in downloads:
        assert run.startswith('RUN if [ "${PREFETCH_WEIGHTS}" = "1" ]; then'), run
        assert run.rstrip().endswith("fi"), run
        assert re.search(r"/opt/venvs/[a-z-]+/bin/python3? -c ", run), run
        assert not re.search(r"(^|[\s;])python3? -c ", run.split("then", 1)[1]), run


def test_binaries_are_copied_after_every_venv():
    """A llama-swap or llama.cpp bump rebuilds no venv and re-pulls no weights."""
    lines = _dockerfile()
    venvs = [
        i
        for i, ln in enumerate(lines)
        if ln.startswith("RUN")
        and re.search(r"-m venv /opt/venvs/(vllm|aria-ui|paddleocr|imagegen)\b", ln)
    ]
    assert len(venvs) == 4, venvs
    copies = [
        i
        for i, ln in enumerate(lines)
        if ln.startswith("COPY --from=llama-swap-download")
        or ln.startswith("COPY --from=llama-cpp-build")
    ]
    assert len(copies) == 4, copies
    assert min(copies) > max(venvs), (copies, venvs)


def test_vllm_lock_holds_every_cuda_compiler_component_on_the_base_minor():
    """nvcc runs its own crt headers and nvvm backend and compiles against CCCL; a lock that pairs
    nvcc 13.0 with 13.5 headers is a toolkit no NVIDIA release ships."""
    pins = {name: spec for name, spec, _ in _lock_requirements(VLLM_LOCK)}
    for name in (
        "nvidia-cuda-nvcc",
        "nvidia-cuda-crt",
        "nvidia-nvvm",
        "nvidia-cuda-cccl",
        "nvidia-cuda-nvrtc",
        "nvidia-cuda-runtime",
        "cuda-toolkit",
    ):
        assert pins[name].startswith("==13.0."), (name, pins[name])


def test_aria_weights_precede_the_vllm_venv():
    """A vLLM relock re-pulls the 4 GB UI-TARS layer, never Aria's 50.6 GB."""
    lines = _dockerfile()
    aria = next(i for i, ln in enumerate(lines) if "Aria-UI/Aria-UI-base" in ln and "RUN" in ln)
    vllm_lock = next(i for i, ln in enumerate(lines) if "/tmp/vllm-requirements.txt" in ln)
    uitars = next(i for i, ln in enumerate(lines) if "UI-TARS-2B-SFT" in ln and "RUN" in ln)
    assert aria < vllm_lock < uitars, (aria, vllm_lock, uitars)
