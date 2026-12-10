# llama-swap Model Orchestration

Time-shares a single GPU across qontinui's vision / grounding / OCR models (and, since the llama.cpp stage, GGUF LLM candidates) using [llama-swap](https://github.com/mostlygeek/llama-swap). Only the active model occupies VRAM; idle models unload after their TTL.

## Models Served

Routed by the `model` field in the request body (see `config.yaml`):

| Model | Used by | Notes |
|-------|---------|-------|
| `qontinui-grounding-v1` / `-v5` | healing / grounding | LoRA-merged UI-TARS-1.5-7B, local `/models/*` checkpoints |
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

Edit `config.yaml` (hot-reloaded via volume mount, no rebuild needed).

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
llama-swap binary is pinned in the Dockerfile (`LLAMA_SWAP_VERSION=217`, checked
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
system Python 3.10 that the other backends use.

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
  answers 429, as plain text.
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
  estimated). At llama-swap v217 the first request after the facade is swapped in holds
  the process group's lock, so a second image request waits INSIDE llama-swap -- it gets a
  slow answer, not a typed `busy`. Size client timeouts for loads + cap, twice over for a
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
