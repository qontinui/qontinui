# llama-swap Model Orchestration

Time-shares a single GPU across qontinui's vision / grounding / OCR models (and, since the llama.cpp stage, GGUF LLM candidates) using [llama-swap](https://github.com/mostlygeek/llama-swap). Only the active model occupies VRAM; idle models unload after their TTL.

## Models Served

Routed by the `model` field in the request body (see `config.yaml`):

| Model | Used by | Notes |
|-------|---------|-------|
| `qontinui-grounding-v1` / `-v5` | healing / grounding | LoRA-merged UI-TARS-1.5-7B, local `/models/*` checkpoints; the alias `qontinui-grounding` names the one that shipped, v5 |
| `ByteDance-Seed/UI-TARS-{2B,7B,1.5-7B}` | `uitars` provider | GUI grounding; sizes are mutually exclusive |
| `Zery/CUA_World_State_Model` | runner `WorldStateVerifier` | 7B action-verification judge (2 images/call) |
| `paddleocr` | runner `OcrClient` (Vision Pipeline Phase 4) | classical PP-OCR behind an OpenAI-compatible shim |
| `Aria-UI/Aria-UI-base` | healing (opt-in) | 25B MoE — **does not fit a 32GB GPU**, see VRAM note |
| `gemma-4-26b-a4b` / `qwen3-coder-30b-a3b` / `gpt-oss-20b` | local-LLM evaluation (see below) | GGUF via llama.cpp `llama-server`; weights bind-mounted under `/models/gguf/` |
| `qwen-image-2512` / `qwen-image-edit-2511` / `z-image-turbo` / `flux-1-schnell` / `real-esrgan-x2plus` / `real-esrgan-general-x4v3` | image provider (`/v1/images/*`, see "Image generation" below) | ONE entry, `qontinui-imagegen`: the image facade (`docker/imagegen`), FastAPI over diffusers; weights on a mounted volume at `/weights/imagegen` |

## Why

With llama-swap, peak VRAM = the largest single *loaded* model, because only the active model occupies the GPU — instead of running separate aria-ui / ui-tars / grounding containers simultaneously.

## Quick Start

```bash
cd qontinui/docker
docker compose -f llama-swap/docker-compose.yml up --build
```

(On a host that uses the loopback override or the GGUF LLM entries, use the
"Local LLM candidates" bring-up below instead — this single `-f` drops the
override and publishes on `${LLAMA_SWAP_BIND:-127.0.0.1}`, which the variable can
widen, with no listener attestation.)

AriaUI clients (`aria_ui_client.py`) continue to POST to `http://127.0.0.1:8100/v1/chat/completions` with no changes needed (the default endpoint is already port 8100).

For UI-TARS VLLMProvider, set the server URL to point at llama-swap instead of a standalone vLLM instance:
```bash
export QONTINUI_UITARS_VLLM_SERVER_URL=http://127.0.0.1:8100
```

llama-swap routes by the `model` field in the request body and auto-loads the correct backend.

## Fixed-Host Redeploy (prebuilt image, absolute paths)

On a dedicated host (e.g. the canonical GPU box serving `:8100`), redeploy the
**already-built** image without rebuilding, and pin config + weights to
**absolute** paths so the deploy can't silently grab the wrong files.

The tracked compose file publishes `:8100` on `127.0.0.1` by default (an
`LLAMA_SWAP_BIND` left in the shell or a compose `.env` widens it). If other machines
call this host's `:8100`, export `LLAMA_SWAP_BIND=<interface address>` before the
`up` on purpose: that is a port exposure of a server with no authentication of its
own (a security-surface change). The image facade answers `disabled` on this recipe
whatever the bind, since only the loopback override attests a listener.

> **If this host uses the loopback override or the GGUF LLM entries, do not use
> this recipe** — its single `-f` drops the override (an explicit `-f` also
> overrides an exported `COMPOSE_FILE`) and republishes on
> `${LLAMA_SWAP_BIND:-127.0.0.1}`, which the variable can widen, and it never
> rebuilds. Use the "Local LLM candidates" bring-up below instead.

```bash
cd qontinui
# Pin the config to a current source — the footgun below bites stale branches:
git fetch origin && git checkout main && git pull --ff-only

LLAMA_SWAP_CONFIG=$PWD/docker/llama-swap/config.yaml \
LLAMA_SWAP_MODELS=$PWD/../models \
docker compose -p llama-swap -f docker/llama-swap/docker-compose.yml up -d --no-build
```

Why each flag matters:

- **`-p llama-swap`** — a fixed project name, so a redeploy *replaces* the
  running container and reuses the same `llama-swap_llama-swap-hf-cache` volume
  (cached HF weights aren't re-pulled), instead of spawning a parallel stack
  that collides on port 8100.
- **`--no-build`** — reuse the image already built from the Dockerfile rather
  than rebuilding on every redeploy. Build it once with `... up -d --build`.
  (See the note above the command for hosts using the loopback override or the
  GGUF LLM entries.)
- **`LLAMA_SWAP_CONFIG` / `LLAMA_SWAP_MODELS`** — absolute paths. The compose
  defaults (`./config.yaml`, `../../../models`) resolve against the **compose
  file's directory**, so deploying from a *worktree* mounts an empty `/models`
  (grounding models silently fail to load) and deploying from a *stale branch*
  mounts a `config.yaml` without the `paddleocr` entry (OCR silently absent).
  Absolute paths + a fresh `git pull` to `main` remove that coupling.

## How It Works

1. Client sends request with `"model": "Aria-UI/Aria-UI-base"` to port 8100
2. llama-swap starts `serve.py` (AriaUI backend) on a dynamic port
3. Request is proxied to the backend, response returned to client
4. After 300s idle (TTL), AriaUI is unloaded to free VRAM
5. Next request for `"model": "ByteDance-Seed/UI-TARS-2B-SFT"` triggers AriaUI unload, UI-TARS load

## Configuration

Edit `config.yaml`, then restart the container. The file is mounted, so no rebuild is needed, but
llama-swap runs without `--watch-config` and does not notice a change by itself.

Key settings:
- `ttl`: Idle timeout in seconds before unloading (default: 300)
- `healthCheckTimeout`: Max wait for model to load (default: 120s)
- Groups: Uncomment the `groups` section in config.yaml to co-load two small models simultaneously (e.g. `UI-TARS-2B` + a 7B grounding model). Note the committed example names Aria-UI, which won't co-load on a 32GB GPU — see the VRAM Reality note.

## Pre-downloaded Models

The Dockerfile pre-downloads the HF-hosted models into the image's HF cache
(reused at runtime via the `llama-swap-hf-cache` volume). Local fine-tuned
checkpoints (`qontinui-grounding-v1/v5`) are bind-mounted from `/models`, not
baked in. `Aria-UI/Aria-UI-base` (50.6 GB on disk: `total_size` 50,614,617,824 bytes at revision `3de27f50…`) is pre-downloadable but will
not load on a 32GB GPU — see VRAM Reality.

For additional models, uncomment lines in the Dockerfile and rebuild.

Both downloads sit behind the build argument `PREFETCH_WEIGHTS` (default `1`). A deploy that mounts
`llama-swap-hf-cache` over `/root/.cache/huggingface` (both compose files do) only seeds an EMPTY
volume from the baked weights, so a host whose volume is already populated builds with
`--build-arg PREFETCH_WEIGHTS=0` and skips ~55 GB. `LLAMA_CPP_JOBS` sets llama.cpp's parallel
compile jobs (empty means `nproc`); halve it when nvcc or cc1plus is killed for memory:

```bash
docker build -f docker/llama-swap/Dockerfile -t qontinui-llama-swap:<tag> \
  --build-arg PREFETCH_WEIGHTS=0 --build-arg LLAMA_CPP_JOBS=8 docker/
```

## Backend interpreters and locks

| Venv | Interpreter | Installed from |
|---|---|---|
| `/opt/venvs/vllm` (UI-TARS, grounding, World-State) | Stage 3's uv CPython 3.12 | `llama-swap/requirements-vllm.txt`, `--require-hashes` |
| `/opt/venvs/aria-ui` | Stage 3's uv CPython 3.12 | `aria-ui/requirements-aria.txt`, `--require-hashes` |
| `/opt/venvs/imagegen` | Stage 3's uv CPython 3.12 | `imagegen/requirements-runtime.txt`, `--require-hashes` |
| `/opt/venvs/paddleocr` | Stage 3's uv CPython 3.12 | `paddleocr/requirements-paddleocr.txt`, `--require-hashes` |

vLLM runs from its own venv, not the base image's python3, because every vLLM release free of high
and critical advisories needs Python 3.11 or later. Its pin lives in a hash-locked lock file rather
than a `pip install` RUN line because Trivy (`TRIVY_FILE_PATTERNS` in `.github/workflows/ci.yml`)
and GitHub's dependency graph read a `requirements-*.txt` lock and read no RUN line. Each vLLM
entry in `config.yaml` starts with `/opt/venvs/vllm/bin/vllm serve`.

To move vLLM, pick the newest final release first published at least 14 days ago, set it in
`requirements-vllm.in`, and recompile from this directory with uv 0.13.7 (the Dockerfile's
`UV_VERSION`) and the same cutoff instant:

```bash
CUTOFF=$(date -u -d '14 days ago' +%Y-%m-%dT%H:%M:%SZ)
uv pip compile requirements-vllm.in --python-version 3.12 --python-platform x86_64-manylinux_2_35 \
  --generate-hashes --emit-index-url --exclude-newer "$CUTOFF" -o requirements-vllm.txt
python validation/osv_check.py --ignore-file ../../.trivyignore requirements-vllm.txt
```

**Deploy order: image before config.** Both composes bind-mount `config.yaml`, and
every vLLM entry now runs `/opt/venvs/vllm/bin/vllm`, which exists only in an image built from
this Dockerfile. On a host still running an older image, pulling the new `config.yaml` makes every
vLLM entry fail to start (after up to `healthCheckTimeout`). Check the driver floor below, rebuild
the image, and only then deploy the config; until the rebuild, keep rendering the host's config
from the revision its image was built from (`git show <sha>:docker/llama-swap/config.yaml` as
`render_deploy_config.py --source`, with `--source-ref <sha>:docker/llama-swap/config.yaml`).

The lock's `cuda-toolkit` major must equal the CUDA base image's major (both `FROM nvidia/cuda`
lines, one digest): FlashInfer and Triton JIT-compile kernels through torch's `cpp_extension`, which
refuses an nvcc of another CUDA major. `docker/imagegen/tests/test_llama_swap_image.py` checks it.

## Local LLM candidates (llama.cpp)

The image builds llama.cpp's `llama-server` from a pinned release tag
(`LLAMA_CPP_TAG` / `LLAMA_CPP_COMMIT` build args in the Dockerfile; the running
version is in `/etc/llama-cpp-version`). Three GGUF entries in `config.yaml` use
it, for the evaluation in qontinui-dev-notes plan
`2026-10-07-measure-which-ai-work-a-local-model-on-spaceships-5090-can-take-over`.
They swap exclusively with the vision models like every other entry: at most one
model is resident, so a vision request unloads a resident LLM and vice versa.

Bring them up in this order on the GPU box, in ONE shell, from the `qontinui`
checkout root (`git pull --ff-only` on `main` first, as in Fixed-Host above).
The exports below are what every later step reads — the Fixed-Host recipe sets
the two path variables only as one-command prefixes, which does not carry over:

```bash
mkdir -p ../models   # the grounding checkpoints and the GGUFs live here
export LLAMA_SWAP_CONFIG="$PWD/docker/llama-swap/config.yaml"
export LLAMA_SWAP_MODELS="$(cd ../models && pwd)"
# Both compose files on every command, including bare `ps` / `exec` calls
# (step 3 creates the override; a command without it republishes on
# ${LLAMA_SWAP_BIND:-127.0.0.1}, which the variable can widen, with no listener attestation).
export COMPOSE_PATH_SEPARATOR=:   # Compose defaults to ';' on Windows
export COMPOSE_FILE="docker/llama-swap/docker-compose.yml:docker/llama-swap/docker-compose.override.yml"
export COMPOSE_PROJECT_NAME=llama-swap
# When the evaluation is done, `unset COMPOSE_FILE COMPOSE_PROJECT_NAME` before
# running any other compose project from this shell.
```

**1. Stop `qontinui-gemma-server`.** It is always-on and holds ~26 GB of VRAM;
with it up, a vLLM vision entry (which reserves ~90% of the card by default) or
an LLM entry will OOM. `docker stop qontinui-gemma-server`, and note that it was
running so you can start it again afterwards.

**2. Put the weights under `$LLAMA_SWAP_MODELS/gguf/`.** Reuse gemma-server's
copy of the Gemma GGUF with a HARDLINK (same filesystem) — a symlink does not
resolve inside the container, because it points outside the bind mount, so the
loop replaces any symlink it finds. Files are checked against the size Hugging
Face reports (2026-10-08) and downloads resume.

| Entry | File (`<models>/gguf/…`) | Bytes | Source | Licence on the model card (2026-10-08) |
|-------|--------------------------|-------|--------|------------------|
| `gemma-4-26b-a4b` | `gemma-4-26B-A4B-it-UD-Q6_K.gguf` | 23172478688 | `unsloth/gemma-4-26B-A4B-it-GGUF` | apache-2.0 |
| `qwen3-coder-30b-a3b` | `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` | 18556689568 | `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` | apache-2.0 |
| `gpt-oss-20b` | `gpt-oss-20b-MXFP4.gguf` | 12109566624 | `ggml-org/gpt-oss-20b-GGUF` | apache-2.0 |

```bash
( set -eu   # a subshell: a SETUP failure stops the step; each download failure is reported and skipped
  [ -d "$LLAMA_SWAP_MODELS" ] || { echo "LLAMA_SWAP_MODELS is not a directory - run the exports above" >&2; exit 1; }
  M="$LLAMA_SWAP_MODELS/gguf"; mkdir -p "$M"
  size() { stat -c %s "$1" 2>/dev/null || echo 0; }   # GNU stat (Linux / WSL / Git Bash)
  G=docker/gemma-server/models/gemma-4-26B-A4B-it-UD-Q6_K.gguf
  if [ "$(size "$G")" = 23172478688 ] && [ "$(size "$M/${G##*/}")" != 23172478688 ]; then
    rm -f -- "$M/${G##*/}"
    ln "$G" "$M/" || echo "hardlink failed (different filesystem?) - downloading it instead" >&2
  fi
  while read -r repo file bytes; do
    [ -L "$M/$file" ] && rm -- "$M/$file"
    if [ "$(size "$M/$file")" = "$bytes" ]; then rm -f -- "$M/$file.part"; continue; fi
    if curl -fL -C - -o "$M/$file.part" "https://huggingface.co/$repo/resolve/main/$file" \
       && [ "$(size "$M/$file.part")" = "$bytes" ]; then
      mv "$M/$file.part" "$M/$file"
    else
      echo "FAILED: $file (re-run to resume)" >&2
    fi
  done <<'LIST'
unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-Q6_K.gguf 23172478688
unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf 18556689568
ggml-org/gpt-oss-20b-GGUF gpt-oss-20b-MXFP4.gguf 12109566624
LIST
)
```

**3. Bind loopback only (host-local override).** The tracked compose file
publishes `8100` on `${LLAMA_SWAP_BIND:-127.0.0.1}`, which an environment variable can
widen, so it does not attest a loopback listener; this override pins `127.0.0.1` and is
the only place that does. `ports` lists are *merged*
across compose files, so the override replaces the list with the `!override`
merge tag. Confirm your Compose honours it: the `config` check below must print a
list with exactly ONE entry, and that entry must carry `"host_ip": "127.0.0.1"`.

```bash
cat > docker/llama-swap/docker-compose.override.yml <<'YAML'
# host-local; gitignored — do not commit
services:
  llama-swap:
    ports: !override
      - "127.0.0.1:8100:8100"
    environment:
      # Attests the loopback bind above to the image facade (rule R-bind): without it the
      # facade answers `disabled` (listener_not_attested). Set it ONLY here, beside the bind.
      - QONTINUI_IMAGEGEN_LISTENER=loopback
YAML
docker compose config --format json | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin)["services"]["llama-swap"]["ports"]))'
```

**4. Rebuild once, then redeploy — a `--no-build` redeploy alone will NOT pick
these entries up.** `config.yaml` is bind-mounted, so without a rebuild the three
entries load into an image that has no `/usr/local/bin/llama-server` and every
request to them fails at exec time (the vision entries are unaffected). The
llama-swap binary is pinned in the Dockerfile (`LLAMA_SWAP_VERSION=277`, checked
against the release's sha256), so stage 1 no longer drifts with `latest` and no
longer invalidates the ~29 GB weight layers on a rebuild.

```bash
docker compose build
docker compose up -d --no-build
docker port "$(docker compose ps -q llama-swap)" 8100   # must print 127.0.0.1:8100 only
```

The llama-server layers sit after the weight downloads, so with stage 1 pinned
this re-uses the ~29 GB weight layers — **only if this box's build cache still
holds them**. If the cache was pruned, or the image was pulled rather than built
here, the build re-downloads them whatever the layer order: check that the build
log shows `CACHED` on the `snapshot_download` steps (or `docker buildx du`).

**5. Use them.** Each entry answers OpenAI `/v1/chat/completions` on `:8100`
with `"model": "<entry>"`. llama.cpp's native routes are reachable through
llama-swap's upstream passthrough, e.g. the raw completion endpoint the runner's
`gemma_local_warm` emitter uses:

```bash
curl -s http://127.0.0.1:8100/upstream/gemma-4-26b-a4b/completion \
  -d '{"prompt":"<user|>hi<turn|>\n<model|>\n","n_predict":16,"stop":["<turn|>","<user|>"]}'
```

Pointing `scripted_output.gemma_local_endpoint` at
`http://127.0.0.1:8100/upstream/gemma-4-26b-a4b` is what would let
`docker/gemma-server` be retired — but only once that passthrough is verified on
the box and the emitter's 5 s timeout survives a cold swap (the plan's Decision 2
conditions). Until then `docker/gemma-server` stays; when the evaluation is
done, `docker start qontinui-gemma-server` (not `docker compose up` from this
shell while `COMPOSE_PROJECT_NAME` is still exported).

## Image generation (the qontinui image facade)

Plan `2026-10-13-image-generation-and-visual-judgment` Phase 10 (qontinui-dev-notes).
One entry, `qontinui-imagegen`, serves every image alias (D1.1: one GPU owner). It runs
`docker/imagegen` (`python -m qontinui_imagegen.serve`) from its own venv,
`/opt/venvs/imagegen`, built from the hash-locked `docker/imagegen/requirements-runtime.txt`
on a uv-managed CPython 3.12 (the Dockerfile's `imagegen-python` stage), not on the image's
system Python 3.10, which now runs no backend venv, only `validation/stub_upstream.py` (see "Backend interpreters and
locks").

- **Wire:** OpenAI `POST /v1/images/generations` (JSON) and `POST /v1/images/edits`
  (multipart), `model` = an alias above, optional `recipe`, `seed`, `negative_prompt`,
  `size_preset`, `priority` (`interactive` | `bulk`), `parent_asset` (OpenAI clients send
  them through `extra_body`). Every result carries `b64_json` (a PNG, or an SVG for the
  `empty-state` recipe) with the IPTC `trainedAlgorithmicMedia` XMP marker inside, plus
  `qontinui_provenance`. `stream: true` answers SSE: `qontinui.queued`,
  `qontinui.running {step,total}`, then `image_generation.completed` /
  `image_edit.completed`, or `error`.
- **Refusals** are OpenAI-shaped and typed: `busy` (503, a job is running and the one
  waiting place is taken, or VRAM is held out of band), `deferred` (429, bulk work outside
  the 00:00-06:00 bulk window), `disabled` (503, `QONTINUI_IMAGEGEN=0`), `failed` (500,
  e.g. `weights_unverified`). `busy` and `deferred` always carry `retry_after_s` and a
  `Retry-After` header. Branch on `error.type`: llama-swap's own concurrency limit also
  answers 429, at v277 as JSON with `error.type` `rate_limit_error` (code
  `concurrency_limit`), never the facade's `deferred`.
- **Weights** are never baked in: mount the volume with
  `QONTINUI_IMAGEGEN_WEIGHTS=<absolute path>` (a stock Hugging Face hub cache under
  `hub/` plus `stamps.json`), then install and verify them with the facade's own tool,
  which refuses when the volume lacks room and stamps every file it verifies:

  ```bash
  docker compose run --rm --no-deps --entrypoint /opt/venvs/imagegen/bin/python3 \
    -w /opt/imagegen llama-swap -m qontinui_imagegen.weights install z-image-turbo
  ```

  FLUX.1-schnell's repo is gated (auto-approved terms): its install needs
  `-e HF_TOKEN` (no value: compose copies it from your shell's environment, so the token
  never lands on a command line or in shell history), with `HF_TOKEN` exported from an
  account that accepted them.
- **Loopback first (rule R-bind):** the facade has no authentication of its own, so it
  serves only when the deployment attests a loopback-only listener —
  `QONTINUI_IMAGEGEN_LISTENER=loopback`, set by the host-local override in step 3 of
  "Local LLM candidates" beside the `127.0.0.1:8100` bind. The tracked compose file
  publishes on `${LLAMA_SWAP_BIND:-127.0.0.1}`, which the variable can widen, and does not
  attest it, so a deploy without the override
  answers `disabled` (`listener_not_attested`) rather than open an unauthenticated image
  door to the network. Exposing it beyond the box needs the device-JWT front door
  (security content trigger 2).
- **Bulk window clock:** the 00:00-06:00 window is read in an explicit zone. Export
  `QONTINUI_IMAGEGEN_TIMEZONE=<the box's IANA zone>` before `docker compose up` (compose
  passes it through); unset, bulk work answers `deferred` (`bulk_window_timezone_unset`,
  retrying after the window's length, 6 h) instead of using the container's UTC clock,
  the facade prints a notice saying so at start, and interactive work is served as usual.
- **Timeouts:** the interactive cap (120 s) counts compute only, from the moment
  everything the job loads is loaded. Loads come on top: a cold start's (Phase 0:
  ~214-220 s for FP8 Z-Image-Turbo), and per-job loads: Z-Image-Turbo
  (`sequential_text_encoder`) loads its text encoder on EVERY job, warm or cold (Phase 0:
  52-55 s), and the Qwen models (`model_cpu_offload`) move their text encoder and then
  their transformer between host and card on every job. `facade.yaml` `load_estimate`
  turns the manifest's bytes into disk-load times, and `busy`'s `Retry-After` and
  `/qontinui/status` (`expected_end_in_s`) include them (the host<->card moves are not
  estimated). At llama-swap v277, two concurrent requests to a cold entry both
  reached the upstream at once (measured 2026-12-13 against stubs,
  `validation/measure_routing.py`); v217 forwarded the second only after the first ENDED. So
  at v277 a second image request during a cold start reaches the facade, and its admission
  decides it (one interactive request waits, the rest get a typed `busy`). Size client timeouts for loads + cap, twice over for a
  request that may queue behind a cold one.
- **Qwen needs host memory:** Qwen-Image's 15.4 GiB text encoder and 19.0 GiB FP8
  transformer cannot share the 32 GB card (34.7 GiB of weights), so they take turns on it
  and wait in host RAM: 35,543 MiB of weights plus the facade's `host_reserve_mib` (3,072).
  The 24 GB WSL VM this compose file runs in cannot hold that, so on this deployment a
  Qwen request answers `failed` (`host_memory_insufficient`) before it hashes or loads
  anything -- never an OOM kill -- and the facade prints a notice saying so at start.
  Z-Image-Turbo and FLUX.1-schnell are unaffected. Serving Qwen needs a host that gives
  the facade about 38 GiB (a larger VM, or another deployment); that is a deployment
  option outside Phase 10, which ships only this Docker arm.
- **Machine switch:** `QONTINUI_IMAGEGEN=0` in the environment `docker compose` runs with
  turns image generation off on this machine (the facade answers `disabled`); unset or `1`
  is on. The switch is never the authorization — the loopback bind is.
- **Status:** `GET http://127.0.0.1:8100/upstream/qontinui-imagegen/qontinui/status`.
  Besides the switch, admission and what is resident, it serves `recipes`:
  `{<recipe id>: <sha256 hex>}` for every recipe the facade loaded, including those reached
  only through a request's `recipe` field. Each value is the exact hash a generated image's
  `qontinui_provenance.recipe.hash` carries (`recipe_hash` in
  `docker/imagegen/qontinui_imagegen/manifest.py`), so a client can check it against the
  manifest it holds before generating.

## Services NOT Managed by llama-swap

These use non-OpenAI APIs and must run as separate containers:
- **OmniParser** (port 8080): `docker compose -f omniparser/docker-compose.yml up`
- **PRM** (port 8400): `cd ../../qontinui-prm && docker compose -f docker/docker-compose.yml up`

## VRAM Reality (read before enabling Aria-UI)

The 7B-class models — `qontinui-grounding-v1/v5`, `UI-TARS-{2B,7B,1.5-7B}`, and
`CUA_World_State_Model` — load comfortably and time-share fine on a 24–32GB GPU.

`Aria-UI/Aria-UI-base` is a **25B MoE**. Its 64 experts alone are 45.8 GB in
bf16 and bitsandbytes leaves them unquantized, so no 32 GB card holds the model
and it does not load on the canonical 32GB host. Healing enables it only when
the endpoint's `/v1/models` lists `Aria-UI/Aria-UI-base` (or when
`QONTINUI_ARIA_UI_ENABLED=true` forces it on), not on the default path;
healing's default grounding uses the 7B `qontinui-grounding-*` models instead.
Leave Aria-UI out of `config.yaml` (or expect a load failure) unless you are on a
GPU with materially more than 32GB.

## GPU Tier Guide

| GPU VRAM | Recommended Config |
|----------|-------------------|
| 8GB | `UI-TARS-2B` only |
| 12GB | one 7B model at a time (`grounding`, `UI-TARS-7B`, or `WSM`), time-shared |
| 16–24GB | any single 7B model with headroom; co-load two small ones via `groups` |
| 32GB | full 7B stack time-shared (grounding + UI-TARS + WSM + paddleocr), plus one GGUF LLM at a time (≤ 30B-class at 4–6-bit); **Aria-UI still does not fit** |
| >40GB | required to load `Aria-UI/Aria-UI-base` (25B MoE) |

**Driver floor.** The image is built on CUDA 13.0 (`nvidia/cuda:13.0.3-devel-ubuntu22.04`), so
the host needs a CUDA 13 capable NVIDIA driver: 580 or later on Linux, and a Windows driver whose
`nvidia-smi` reports CUDA 13.0 or later for Docker Desktop's WSL backend.

## Validating an image change (A/B on 127.0.0.1:8101)

Before a change to the image or `config.yaml` reaches a host that serves consumers, run the
old and the new image side by side and compare what each model entry answers. The live
instance (`127.0.0.1:8100`) is never touched by this procedure except through `smoke`, which
loads one probe per entry and then sends the instance-wide `GET /unload` (see the unload note below).

Tools: `validation/validate_entries.py` (`run`, `compare`, `smoke`), `validation/probes.json`
(the probe kinds and the entry-to-probe table), `validation/osv_check.py` (the vulnerability
gate for the same images). Standard library only, Python 3.10 or later.

1. **Pre-fetch any entry the shared cache does not hold.** Weights download into the shared
   volume `llama-swap_llama-swap-hf-cache`, so the side container runs with `HF_HUB_OFFLINE=1`
   and cannot fetch them itself. Record the printed snapshot path, which carries the commit.
2. **Check that port 8101 is free.** `docker ps --filter name=llama-swap-eval --format '{{.Status}}'`
   must not say `Up`, and `netstat -ano` must show no listener on `127.0.0.1:8101`. The
   `llama-swap-eval` container is not this procedure's to start, stop or remove.
3. **Run the OLD side**, today's image with today's config, on 8101:

   ```bash
   docker run -d --name llama-swap-side-old --gpus all -p 127.0.0.1:8101:8100 \
     -e HF_HOME=/root/.cache/huggingface -e CUDA_VISIBLE_DEVICES=0 -e HF_HUB_OFFLINE=1 \
     --mount type=volume,source=llama-swap_llama-swap-hf-cache,target=/root/.cache/huggingface \
     --mount type=bind,source=<models dir>,target=/models,readonly \
     --mount type=bind,source=<deploy config.yaml>,target=/etc/llama-swap/config.yaml,readonly \
     llama-swap-llama-swap:canonical
   python docker/llama-swap/validation/validate_entries.py run \
     --base-url http://127.0.0.1:8101 --live-url http://127.0.0.1:8100 --label old-canonical \
     --probes docker/llama-swap/validation/probes.json \
     --skip Aria-UI/Aria-UI-base,Aria-UI/Aria-UI-context-aware \
     --reload paddleocr,qontinui-grounding-v1,qontinui-grounding-v5,Zery/CUA_World_State_Model \
     --out <scratch>/ab-old.json
   docker rm -f llama-swap-side-old
   ```

   The run file records what it was run on: the probe definitions (`probes`) and an `images`
   map of `{name: sha256}` covering every file a case names (`image`, `pre`, `post`). The map is
   per file, not a digest of the screenshots directory, which holds unrelated files. Each image is
   read once, when the probes file is loaded, and the requests send those same bytes, so the map
   is the digest of what was sent even if a file changes during the run. A baseline is
   reusable only while both are unchanged: `compare` exits 5 when either run has no `images` map,
   or when an image name both runs recorded has a different sha256 on each side (the message names
   the files). There is no override flag for an image mismatch.

   `run` checks its selection against the ids the instance lists, before any probe is sent. An
   `--only` or `--reload` id the instance does not list exits 2, and so does an `--only` that
   leaves zero entries to probe (after `--skip`). A `--reload` id whose reload would be dropped
   also exits 2, before any request, with the id and the reason named: one that is also in
   `--skip`, one outside `--only`, and one with no probe in the probes file. `--skip` is different:
   a skipped id that the instance lists is recorded as SKIPPED, and an id it does not list is a
   named non-error (`skip_absent`).
4. **Run the NEW side** the same way, with the candidate image and config, and `--label new`.
5. **Compare**: `validate_entries.py compare <ab-old.json> <ab-new.json>` prints one verdict per
   entry. Add `--expect-dropped <ids>` for an entry the change is meant to remove,
   `--allow-new-fail <ids>` for a new entry allowed to fail, and `--adjudicated ID=REASON` to
   accept a DIFF, LATENCY or UNTESTED entry a person has judged. The reason is required: an
   `--adjudicated` with no `=REASON` exits 2. The procedure's `--skip` of the Aria ids leaves
   them SKIPPED on both sides, which is UNTESTED, so each skipped entry the instance lists needs
   its own adjudication (for example `--adjudicated 'Aria-UI/Aria-UI-base=does not fit a 32 GB
   GPU; skipped on both sides'`). `--allow-probe-mismatch` compares two runs made with different
   `probes.json` files; without it a mismatch exits 3.

Verdicts: `PASS`; `DIFF` (both answered, outside tolerance, needs adjudication); `FAIL` (OLD
answered and NEW did not, or broke the consumer's contract, or NEW's reload did not answer);
`DROPPED`; `NEW_PASS` / `NEW_FAIL` (only in NEW); `UNTESTED` (no probe, no baseline answer, or
skipped; never counted as a pass, and it blocks until adjudicated; a `describe_runner` caption
from OLD that lacks one of the probe's `expected` strings is UNTESTED, and the detail names them; a
grounding answer whose point cannot be read is UNTESTED as OLD and FAIL as NEW); `LATENCY` (a `--reload` entry that answered, over 300 s; where OLD
has a measurement, NEW must also be slower than it). An entry only NEW lists meets the same LATENCY
rule, so its answered reload over 300 s blocks too (a contract failure on such an entry stays
NEW_FAIL, and its detail still names the slow reload).

Each vision probe is judged as its consumer reads the reply, and the consumer's own tests run the
validator's reader over a shared corpus, so the two cannot drift apart unnoticed.
`ground_click_uitars` follows `UITARSProviderBase.parse_output`
(`src/qontinui/extraction/runtime/uitars/provider.py`, tested in
`tests/extraction/runtime/uitars/test_provider.py`). An `Action: click(x, y)` is in screenshot
pixels, which is UI-TARS-1.5-7B's form. A reply that is exactly `(x, y)` is a 0-1000 normalized
click, scaled by `image_size`, which is the UI-TARS-2B-SFT and 7B-SFT form. A prose answer that
happens to hold two numbers carries no coordinate, so as NEW it is FAIL. `ground_click_vga` follows
`VgaClient._parse_response` (`src/qontinui/vga/client.py`, which
`find/backends/grounding_vlm_backend.py` wraps; tested in
`tests/vga/test_validate_entries_mirror.py`). A `<point>` is read on 0-1000, except that a point
whose larger coordinate is at most 1.0 is read as a 0-1 fraction, as the consumer reads it. A
grounding case passes on its box when either side hits it, and a hit OLD that NEW misses is FAIL.
When neither side hits the box, the two points are compared with the parity tolerance (16, or 2%
of OLD's value): within it is PASS, otherwise DIFF. The detail then says `parity only: OLD misses
the box`, since the probe showed that NEW behaves like OLD, not that either one found the element.
`describe_runner` judges the caption the runner's `classify_vlm_reply` extracts, envelope or
prose (smoke's reading, below), against the probe's `expected` strings, case-insensitively, the
same way OCR is judged. Exit 0 when nothing blocks, 3 when something does, which
includes an unadjudicated UNTESTED or a `probes.json` mismatch. `compare` exits 5 when either run
lists no model, since there is nothing to judge against. `compare` also exits 5 when either run
file is unreadable, unparseable, or not a run document, or when a listed entry has no record (or a
record is not shaped as a run record: each entry record must carry `first_load_s`, `reload_s` and
`reload`, null included, and each result `http_status`, `answer`, `error` and `elapsed_s`, with
`answer` and `error` text or null; every recorded kind must carry `cases`, an OCR kind must carry
`expected` (a list of strings) and a grounding kind `coord_scale` (a positive number or null), its
`image_size` must be two numbers and is required whenever `coord_scale` is a number, and each `box`
four numbers; every result or reload must name a probe id, and a case of that probe, that run's own
`probes` define), when a run records no `images` map, or one that does not map each image name
to a sha256 string (the two have different messages), or when
judging meets any other malformed field (the run file is named, never a traceback; that last
catch-all cannot tell a malformed run from a validator bug, so its message names the exception and
says that if both run files look well-formed, it is a validator defect), and when OLD and NEW define one probe id differently: pass `--allow-probe-mismatch` to judge each side under its own definition. With that
flag a differing probe is never compared across the two definitions, so its entry is UNTESTED
(exit 3 unless adjudicated). `--adjudicated ID=REASON` trims the ID, so `paddleocr =reason` matches
`paddleocr`. `run` and `smoke` exit 2 when `probes.json` names a probe id it does not define, or a
probe kind with no `cases`. They also exit 2, before any request (`smoke` loads the probes file
before it contacts the instance), when the probes file cannot be read or parsed, has no
`images_dir`, has `kinds` or `entries` that is missing or not an object, has a kind or case
missing a field its request is built from, has a `template` or `user_template` with a
placeholder the request does not supply (each is filled once per case at load), or names an image
(`image`, `pre`, `post`) that is not a file in `images_dir`; a name that resolves outside
`images_dir` (`../x.png`, an absolute path) is refused, naming the case and field, and never read. They
also exit 2 at load for a probe kind `compare` could not judge, under the same rules `compare`
applies to a run's recorded kinds (an OCR kind with no `expected`, a grounding kind with no
`coord_scale` key, a `coord_scale` that is not positive, a numeric `coord_scale` with no
`image_size` or with a case lacking a four-number `box`), so a run is never spent on probes whose
results `compare` would refuse. An OCR case passes only when OLD found every expected string and NEW
still holds every one. When OLD found fewer, the case is UNTESTED and the detail names the strings
OLD did not find, so a partial baseline never passes on one string. A run file that repeats a
(probe, case) record within an entry is malformed and `compare` exits 5.

`run` exits 2 when `--base-url` or `--live-url` is not the literal `127.0.0.1`, or when the two
share a port, and it refuses before sending any request. It exits 4 when the live instance is
busy (it unloads the side instance and stops). Before each probed entry it also reads the side
instance's own `/running` (the loaded set; `/v1/models` lists configured models, not loaded ones):
a side instance that holds a model exits 4 with "side instance not idle", sending nothing and not
unloading, since that model is not the run's. It exits 5 when `/v1/models`, the live `/running`,
the side `/running` or a post-unload `/running` cannot be read or does not confirm idle, or when `/v1/models` lists no
model at all (nothing to judge), or when a probe gets no HTTP answer at all (the connection failed,
or the reply was truncated or malformed); no output is written in that case. An unread instance is
never treated as idle. Redirects are never
followed: a 3xx from the instance is recorded as that HTTP status and the probe does not answer,
so no request, and no image or prompt body, is sent to a Location the loopback peer names. Each `--reload` entry's reload answer is recorded in the output JSON
(`reload`), and an unanswered reload is a FAIL in compare.

`smoke` is the only mode for the live port. It refuses a non-loopback `--base-url` with exit 2
before any request. It requires `/running` empty before each entry, not only at the start, and
exits 4 without sending anything when the instance is busy. It exits 2 before any request when
`--entries` names no entry (an empty value or only commas). It sends one request per named entry,
the entry's first probe, first case (by design: smoke is a liveness check on a serving instance,
not a judgement), then unloads. It exits 3 when a probe got an HTTP answer that is not a contract-meeting reply (a 500, say) or an
entry has no probe, and 5 when `/running` cannot be read or a probe gets no HTTP answer at all.

For `describe_runner` alone, smoke's contract is the runner's, not `run`'s: a reply is answered
exactly when qontinui-runner's `classify_vlm_reply` (`src-tauri/src/mcp/ui_bridge/vision_ai.rs`)
would produce a non-empty caption. A complete envelope answers on its `description`; a reply that
is not JSON to serde (including an envelope `max_tokens` cut short, which is how both
`qontinui-grounding-v1` and `-v5` answered at 1024 tokens in the 2026-12-15 A/B, `ab-final-p9.json`:
both replies are cut inside `structured`, v5's in a repetition loop; the v1 reply is the test
fixture `describe_truncated_grounding_v1.txt`) answers on its raw text; a bare JSON string on its text; an object with a
string `description` on that string, else on the raw text; and JSON `null`, a boolean, a number or
an array, or anything empty after trimming, does not answer. Each line prints the arm that accepted
the reply, `answered=envelope` (an object offering a twin: a string `description` and a non-null
`structured`, which smoke does not re-check against the runner's strict schema) or `answered=prose` (`answered=contract` for every other kind, which
keeps `run`'s contract, and `answered=no` for a reply that did not answer), so a model that falls
from the envelope to prose stays visible. `run` and `compare` read the same caption, and also
require it to contain every one of the probe's `expected` strings. A run recorded before
`describe_runner` carried `expected` is still judged by the strict envelope.

`GET /unload` names no model, so it unloads EVERY model on the instance it is sent to, not only the
entry just probed. `run` sends it to the side instance. `smoke` sends it to the live one after each
entry (the procedure's mandated call), so smoke is safe only on an instance that is idle for the
whole run. Its idle check (`/running` empty before each entry) is a point-in-time check, not a lock:
a consumer that starts a load after the check is unloaded by the instance-wide unload that follows,
and an unload that cannot be confirmed is exit 5.

The four consumer-bearing entries (`paddleocr`, `qontinui-grounding-v1`,
`qontinui-grounding-v5`, `Zery/CUA_World_State_Model`) are always passed to `--reload`: a
steady-state cold load after every `ttl` unload is what a consumer sees.

Tests for the tools: `docker/imagegen/tests/test_llama_swap_tools.py`
(`poetry -C docker/imagegen run pytest tests/test_llama_swap_tools.py -q`).

## Rendering a host's deploy config

`render_deploy_config.py` renders a host's `config.yaml` from this directory's source config at
a named commit, dropping the entries that host does not serve:

```bash
python docker/llama-swap/render_deploy_config.py \
  --source <path to config.yaml> --source-ref <sha>:docker/llama-swap/config.yaml \
  --drop qontinui-imagegen \
  --drop-if-present Aria-UI/Aria-UI-base --drop-if-present Aria-UI/Aria-UI-context-aware \
  --out <rendered config.yaml>
```

`--drop` names an entry the source must hold (exit 3 otherwise). `--drop-if-present` drops an
entry the source may or may not hold; the Aria ids use it because the Aria plan may delete them
from the source. `--allow-capability <model id>` admits an entry that carries
`metadata.qontinui_capability` key, a null value included (exit 4 without it). Exit 5 means a remaining `cmd` does not bind
`--host 127.0.0.1` in every `--host` form it uses (`--host X` or `--host=X`; any other value, or
a second `--host`, is refused), names `0.0.0.0`, or holds a newline inside the command. Exit 5 also
covers any URL anywhere in an entry, at any depth (an `env` value or a list item included), and
`proxy` above all (the upstream llama-swap sends requests to): each string that holds `://` must be
`http://127.0.0.1:<port>` or `http://127.0.0.1:${PORT}`. Exit 5 covers a
mapping that repeats a key: PyYAML would keep the last value and drop the rest silently. Exit 2
means an argument (`--source-ref`, an id, or a capability id) holds a newline or carriage return,
which would otherwise reach the header. Exit 5 also covers a source the ref does not match: git
must name a blob at `--source-ref` (`<sha>:<path>`) and the file's bytes must hash to that blob,
otherwise the render is refused (git unavailable, or a modified copy). The header stamps git's
blob, never one computed from the file. Exit 5 also covers a source that holds a plain scalar which
YAML 1.1 and 1.2 read differently: `yes`, `no`, `on`, `off`, `y`, `n` in any case, a leading-zero
integer such as `0755`, an underscored number, or a sexagesimal number such as `1:20`. PyYAML reads
those as YAML 1.1 does, so re-emitting them would change their value; quote the scalar in the source.
Exit 5 also covers a plain scalar whose text is not what PyYAML writes back for its value: `1.10`
(re-emitted as `1.1`), `0x1F` (as `31`), `.5` (as `0.5`), or a timestamp in another spelling. Write
such a scalar in its canonical form or quote it. An empty plain value (`key:` with nothing after
it) is refused with exit 5, and the message says `empty plain value is refused: write it explicitly`:
write `null` or `~`, which render and keep the value null.
The listener flags `--bind`, `--listen`, `--addr` and `--host-ip` are checked like `--host`: a cmd
that gives any of them a value other than `127.0.0.1` is refused with exit 5, whatever its `--host`
says (a `0.0.0.0` value is refused by the literal check as well).

Bind-ish flags. Any flag whose name contains `host`, `bind`, `listen`, `addr`, `address`, `ip`,
`hostname` or `server` is bind-ish. A cmd that gives such a flag an address or hostname is refused
with exit 5, in either `--flag VALUE` or `--flag=VALUE` form. The address forms are a dotted IPv4
quad, anything with a colon (IPv6, or `host:port`), and a hostname with a letter in it
(`--hostname 192.168.8.192`, `--server-host 10.0.0.5`, `--server-host box.lan` are all refused). The
loopback values for these flags are `127.0.0.1` and `localhost`. A value that is not address-like,
such as a number or a path, is not refused, so `--seed 10` and `--pipeline-parallel-size 2` render.
Address flags are the stricter subset: a flag whose last `-`/`_`-separated segment equals one of
those words (`--ip`, `--grpc-host`, `--bind-addr`, `--listen-ip`), or is a listed unseparated
compound of them (`--hostaddr`, `--hostip`, `--bindaddr`, `--bindip`, `--listenaddr`, `--listenip`,
`--serveraddr`, `--serverip`, `--ipaddr` and the like), must have exactly `127.0.0.1` or
`localhost` as its value, so a bare number there is refused with exit 5 (`--ip 0`,
`--grpc-host 2130706433` and `--bind-addr 10.1` are inet_aton shorthand for addresses). A word
that merely ends in one of them is not an address flag, so `--skip 1`, `--clip-skip 2` and
`--observer 1` render, and `--server-port 8080` ends in `port`, so it renders too. `--host` keeps its
stricter rule: every `--host` value must be exactly `127.0.0.1`.

llama.cpp's `--rpc` takes scheme-less servers, `host:port[,host:port]` (llama.cpp
`common/arg.cpp`, whose `--rpc SERVERS` help reads "comma-separated list of RPC servers
(host:port)"), which the URL check cannot see, so each server of `--rpc X` or
`--rpc=X`, split on commas, must be `127.0.0.1:<port>` or `localhost:<port>` with the port in
1..65535, else exit 5 (`--rpc 192.168.1.5:50052`, `--rpc 127.0.0.1:50052,10.0.0.2:50052`,
`--rpc=box.lan:1`, `--rpc 127.0.0.1:99999`, `--rpc 127.0.0.1:0`); an empty element (a trailing
or doubled comma, or a valueless `--rpc`) is refused too and named `<empty>` in the message; no
scheme is required.

A cmd that carries a URL-valued argument, such as `--hf-repo https://...`, is
refused with exit 5 by design, not by accident: every URL in a cmd must be the loopback one, and this
renderer carries no exception for a model download. Exit 5 also covers a source that cannot be read,
is not UTF-8 or YAML, has no `models` mapping, or has an entry that is not a mapping. A malformed
input is refused, never rendered.
`--out` equal to `--source` is refused with exit 2, before anything is written. Needs PyYAML and git
on PATH.

The output's first two lines are the header: "do not edit; re-render instead", then the source
ref, the git blob id at that ref (verified against the file), the ids actually dropped, the
`--drop-if-present` ids the source did not hold, and the render time. A `cmd` value is written
exactly as the source holds it: no whitespace inside it is collapsed. The YAML is written with
`sort_keys=False` and an unbounded width, so folding never splits a `cmd`; a folded `cmd: >`
keeps one trailing newline, which is written double-quoted so the line stays whole.

## Checking pinned packages against OSV

`validation/osv_check.py` checks `name==version` pins (a `pip freeze` or a `uv export
--no-hashes` file) and `--commit SHA` values against OSV. Extras and an environment marker are
accepted. Any other requirement line (a range, a `name @ url` direct reference, `-e`, `-r`, a
wildcard) is printed as `UNSCANNED file:line` and the run exits 5: it is never read as clean.
pip's index options (`--index-url`, `--extra-index-url`, `-i`, `--trusted-host`, `--no-index`,
`--find-links`, `-f`), which `uv pip compile --emit-index-url` writes at the top of a lock, name no
requirement and are skipped, so a hash-locked `requirements-*.txt` can be checked as it is. Each
skip prints `NOTE: index option skipped (<file>:<line>): <option>`: OSV is asked about the PyPI
package, so a pin an extra index or a wheel directory supplies is checked as if it came from PyPI.
Zero scannable inputs also exits 5. `--accept ID=REASON` needs its reason (exit 2 without it); the
ID and the reason are both trimmed, so `GHSA-y =reviewed` matches the finding `GHSA-y`. An
`--accept` or `--ignore-file` entry matches a finding only through its direct ids: the finding's
own id and the aliases its own record lists. An id the alias walk reaches only through another alias
still counts toward the rating, but accepting or ignoring it does not clear the finding (for
`PYSEC-1 -> GHSA-a -> GHSA-b`, accepting `GHSA-a` clears it, accepting `GHSA-b` does not). An
`--ignore-file` line whose `exp:` date is not a real day (`2026-02-30`) is refused with exit 2
before any OSV request. A vuln id is percent-encoded as one URL path segment. The OSV
client follows no redirect and uses no proxy environment variable: a 3xx reply is OSV unreachable
(exit 5), and the redirect target is never requested.
A record's rating is the higher of `database_specific.severity` and the CVSS v3 base-score band of
each scoreable entry in its `severity` list, so a LOW label on a critical vector is CRITICAL (exit
3). The score uses the eight base metrics; a temporal or environmental metric after them (`/E:P`,
`/MAV:N`, ...) is ignored, not a reason to discard the vector.

An unscorable severity entry makes the record UNRATED. An entry is unscorable when it is not a CVSS
v3 entry (a CVSS v4 entry, say), or when its CVSS v3 vector cannot be scored (a malformed vector, a
stray trailing `/E`, a missing score). The label does not clear such a record: a LOW label beside a
CVSS v4 entry, or beside a malformed v3 vector, is UNRATED (exit 4). The one exception is a
CRITICAL or HIGH rating, from the label or from a scoreable v3 band, which still governs upward: a
HIGH label beside a v4 entry stays HIGH. A record with no rating at all is UNRATED too.

A finding takes the highest rating across its record and every GHSA and PYSEC alias record reachable
from it through aliases, followed breadth-first. An alias of an alias is fetched, so a sibling
reachable only through another alias is rated. The walk is bounded to 50 records: a chain that keeps
growing past that is UNKNOWN (exit 5), not a partial rating. Across the records of one finding,
UNRATED ranks above MODERATE and LOW, so an unscorable entry on an alias is not cleared by a lower
rating elsewhere in the group. Within a group of more than one record, a record with no rating at all
is UNRATED as well, so a MODERATE alias beside an alias nothing rates is UNRATED (exit 4), not
MODERATE. A lone record with no rating is UNRATED as before.

An alias OSV lists but does not serve (`GET /vulns/<id>` answers 404 for an id another record names)
is rated UNRATED and printed under its finding as `alias not served by OSV (rated UNRATED): <id>`.
OSV imports advisory databases on its own schedule, so a fresh GHSA can be named as an alias days
before its record exists (measured 2026-12-12: the four orjson 3.13.0 advisories); that is a gap in
the rating, not an outage. A 404 for the finding's own id, which the query itself listed, and a 404
on `/query` are still UNKNOWN (exit 5).

An OSV reply over 8 MiB is UNKNOWN (exit 5): the read stops one byte past the cap, and an oversized
reply is refused rather than parsed.

Exit codes: 0 clean, 2 refused argument, 3 CRITICAL or HIGH, 4 UNRATED, 5 UNKNOWN: OSV unreachable
or incomplete, a malformed OSV reply (a record without an id, an alias that is not a string, a
database block that is not an object, a reply over 8 MiB), a requirements or ignore file that
cannot be read as UTF-8 text, or unscanned input. When more than one of these applies, the exit is
the first that holds, in this order: 3, then 4, then 5 for an unscanned line, then 0. So a run with
an unrated finding and an unscanned line exits 4, and one with a blocking finding as well exits 3.
The UNKNOWN paths that stop before any finding is judged (unreadable input, OSV unreachable,
no scannable input) exit 5 at once.

A host's rendered config is not kept here. It lives in qontinui-stack at
`local/llama-swap/<host>/config.yaml`, and it changes by a PR there (D13), never by editing a
rendered file in place.
