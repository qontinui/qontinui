# llama-swap model orchestration proxy for qontinui.
#
# Time-shares a single GPU across the vision stack (AriaUI, UI-TARS, the
# grounding checkpoints, PaddleOCR, the World-State verifier) and GGUF LLMs
# served by llama.cpp's llama-server (Gemma 4 26B-A4B, Qwen3-Coder-30B-A3B,
# gpt-oss-20b). llama-swap manages backend processes (vLLM, Python serving
# scripts, llama-server) as children, starting/stopping them on demand based on
# the "model" field in API requests.
#
# Ports:
#   8100 - llama-swap proxy (OpenAI-compatible API)
#
# VRAM usage: peak = largest single model (AriaUI: its 64 experts alone are 45.8 GB in bf16 and bitsandbytes leaves them unquantized, so no 32 GB card holds it; or ~6GB UI-TARS 7B)
# vs. previous: ~31GB when all models loaded simultaneously.
#
# Note: AriaUI and vLLM require different transformers versions.
# AriaUI runs in its own venv, isolated (no system site-packages) on Stage 3's CPython and
# installed from the hash-locked aria-ui/requirements-aria.txt. It loads the weights into
# transformers' own Aria model and runs no Hub model code (aria-ui/serve.py).
# vLLM runs in /opt/venvs/vllm on Stage 3's CPython too, installed from the hash-locked
# llama-swap/requirements-vllm.txt.
#
# The image facade's interpreter: the CPython patch release Stage 3 installs and the runtime
# stage builds /opt/venvs/imagegen on. Global so the two stages cannot disagree.
ARG IMAGEGEN_PYTHON=3.12.16

# --- Stage 1: Download llama-swap binary ---
# PINNED to v277, the newest release at least 14 days old on 2026-12-13 (plan
# 2026-12-07-spaceship-llama-swap-serves-a-vllm-with-sixty-advisories, Phase 4). Measured that
# day on a scratch instance with validation/measure_routing.py against stub upstreams, beside
# a v217 run that passed and a --control unload run that failed: rule R-route (JSON
# /v1/images/generations and multipart /v1/images/edits route by `model`, files intact), rule
# R-swap (a swap waits for a 60 s held request and a 30 s SSE stream instead of killing them),
# the /v1/models meta.llamaswap metadata path, and the repository config.yaml's ids all hold.
# The tarball is checked against the release's own checksums file (llama-swap_277_checksums.txt,
# read 2026-12-13). Bump both together, and only after re-running that measurement: the image
# facade's admission relies on R-swap.
FROM ubuntu:22.04 AS llama-swap-download

ARG LLAMA_SWAP_VERSION=277
ARG LLAMA_SWAP_SHA256=4491652acd9d43c6858a3bdc41a6dfd45b991aef75f654f227da689ff1c08d40

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN set -e && \
    echo "Downloading llama-swap v${LLAMA_SWAP_VERSION}" && \
    curl -fsSL -o /tmp/llama-swap.tar.gz \
        "https://github.com/mostlygeek/llama-swap/releases/download/v${LLAMA_SWAP_VERSION}/llama-swap_${LLAMA_SWAP_VERSION}_linux_amd64.tar.gz" && \
    echo "${LLAMA_SWAP_SHA256}  /tmp/llama-swap.tar.gz" | sha256sum -c - && \
    mkdir -p /install/bin && \
    tar xzf /tmp/llama-swap.tar.gz -C /install/bin llama-swap && \
    chmod +x /install/bin/llama-swap && \
    echo "${LLAMA_SWAP_VERSION}" > /install/llama-swap-version

# --- Stage 2: Build llama.cpp's llama-server for the GGUF LLM entries ---
# Built from source on the SAME CUDA/Ubuntu base as the runtime stage below, so
# the binary's glibc/CUDA ABI matches it exactly (copying the prebuilt
# ghcr.io/ggml-org/llama.cpp:server-cuda binary would not guarantee that).
# Static ggml/llama libs (BUILD_SHARED_LIBS=OFF) -> one self-contained binary,
# dynamically linking only libcuda/libcudart/libcublas from the base image and
# the host driver. sm_120 = RTX 5090 (Blackwell); 89/86 keep Ada/Ampere cards
# working. Pinned to a release tag AND its commit so a rebuild is reproducible;
# bump both together (plan 2026-10-07-measure-which-ai-work-a-local-model-on-
# spaceships-5090-can-take-over, Phase 1), to the newest final release (vX.Y.Z; the
# bNNNNN builds are prereleases) published at least 14 days earlier, and check the
# commit with validation/osv_check.py --commit.
# CUDA 13.0: vLLM's torch 2.14.0 is a CUDA 13.0 build, and FlashInfer and Triton
# JIT-compile kernels through torch's cpp_extension, which refuses an nvcc of another
# CUDA major. Both CUDA stages keep ONE digest-pinned base (tested), so llama-server and
# the runtime share its glibc and CUDA ABI. Hosts need a CUDA 13 driver (580+ on Linux).
# Plan 2026-12-07-spaceship-llama-swap-serves-a-vllm-with-sixty-advisories, Phase 3.
FROM nvidia/cuda:13.0.3-devel-ubuntu22.04@sha256:3869b846a8cc495ce11c172d87cfc0da8874b910d14a9810bec6b6182e9ee9f8 AS llama-cpp-build

ARG LLAMA_CPP_TAG=v1.1.0
ARG LLAMA_CPP_COMMIT=171527522610996f5f0acf12334e185156ca8f44
ARG LLAMA_CPP_CUDA_ARCHS="86;89;120"
# Parallel compile jobs; empty means nproc. Lower it when nvcc or cc1plus is killed for memory.
ARG LLAMA_CPP_JOBS=

RUN apt-get update && apt-get install -y --no-install-recommends \
    git cmake build-essential ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch "${LLAMA_CPP_TAG}" https://github.com/ggml-org/llama.cpp /src/llama.cpp && \
    test "$(git -C /src/llama.cpp rev-parse HEAD)" = "${LLAMA_CPP_COMMIT}"

# The CUDA driver library is not present at build time; link against the stub
# the devel image ships (the real libcuda.so.1 comes from the host at runtime).
# GGML_RPC=OFF is CMake's default, stated so that ggml-rpc's advisories (CVE-2026-137567,
# an out-of-bounds write in copy_tensor) stay inapplicable by a tested property.
RUN ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 && \
    cmake -S /src/llama.cpp -B /src/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DGGML_RPC=OFF \
        -DCMAKE_CUDA_ARCHITECTURES="${LLAMA_CPP_CUDA_ARCHS}" \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs -L/usr/local/cuda/lib64/stubs" && \
    cmake --build /src/build --target llama-server -j"${LLAMA_CPP_JOBS:-$(nproc)}" && \
    install -D -m 0755 /src/build/bin/llama-server /install/bin/llama-server && \
    echo "${LLAMA_CPP_TAG} ${LLAMA_CPP_COMMIT}" > /install/llama-cpp-version

# --- Stage 3: The image facade's interpreter, a uv-managed CPython 3.12 ---
# It runs every backend venv: the facade, Aria-UI, vLLM and PaddleOCR
# (/opt/venvs/{imagegen,aria-ui,vllm,paddleocr}, in Stage 4). The base image's python3 (3.10)
# builds and runs none of them. For the facade:
# Pillow 13.0.0 and filelock 4.2.1 are the first releases that fix the advisories against the newest ones 3.10 can install
# (Pillow 12.3.0, filelock 4.1.0), and both require Python >=3.11; Pillow decodes
# caller-supplied images (plan 2026-11-05-dependency-advisory-followups-after-the-pillow-13-
# lift, Phase 5). uv is PINNED like llama-swap in Stage 1: the tarball is checked
# against the release's own uv-x86_64-unknown-linux-gnu.tar.gz.sha256 (read 2026-11-13), and
# uv checks the CPython archive it downloads against the sha256 it embeds for that build, so
# UV_VERSION and IMAGEGEN_PYTHON together pin the interpreter's bytes. Bump UV_VERSION,
# UV_SHA256 and IMAGEGEN_PYTHON together, keeping IMAGEGEN_PYTHON's minor version equal to
# docker/imagegen/manifest.yaml `target.python`: the runtime lock and the pinned wheels are
# built for it. Only /opt/python reaches the runtime stage; uv itself does not.
FROM ubuntu:22.04 AS imagegen-python

ARG UV_VERSION=0.13.7
ARG UV_SHA256=c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83
ARG IMAGEGEN_PYTHON

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN set -e && \
    echo "Downloading uv ${UV_VERSION}" && \
    curl -fsSL -o /tmp/uv.tar.gz \
        "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz" && \
    echo "${UV_SHA256}  /tmp/uv.tar.gz" | sha256sum -c - && \
    tar xzf /tmp/uv.tar.gz -C /tmp && \
    UV_NO_CACHE=1 /tmp/uv-x86_64-unknown-linux-gnu/uv python install \
        --install-dir /opt/python --no-bin "${IMAGEGEN_PYTHON}" && \
    "/opt/python/cpython-${IMAGEGEN_PYTHON}-linux-x86_64-gnu/bin/python3" --version && \
    rm -rf /tmp/uv.tar.gz /tmp/uv-x86_64-unknown-linux-gnu

# --- Stage 4: Runtime with CUDA + Python backends ---
# The same digest-pinned CUDA 13.0 base as Stage 2 (see there for why 13.0).
FROM nvidia/cuda:13.0.3-devel-ubuntu22.04@sha256:3869b846a8cc495ce11c172d87cfc0da8874b910d14a9810bec6b6182e9ee9f8

# System deps. No venv is built from the system python3, so it carries no pip, venv or headers.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 gcc g++ curl && \
    rm -rf /var/lib/apt/lists/*

# --- AriaUI virtualenv: hash-locked, isolated, on Stage 3's CPython ---
# Same shape as the image facade's venv below: no system site-packages, installed with
# --require-hashes from
# aria-ui/requirements-aria.txt, which Trivy and Dependabot read by name.
ARG IMAGEGEN_PYTHON
COPY --from=imagegen-python /opt/python /opt/python
COPY aria-ui/requirements-aria.txt /tmp/aria-requirements.txt
RUN "/opt/python/cpython-${IMAGEGEN_PYTHON}-linux-x86_64-gnu/bin/python3" -m venv /opt/venvs/aria-ui && \
    /opt/venvs/aria-ui/bin/pip install --no-cache-dir --require-hashes \
        -r /tmp/aria-requirements.txt && \
    rm /tmp/aria-requirements.txt

# --- Stable, expensive layers FIRST: pre-download model weights (~55GB) ---
# Layer-order discipline: these large RUN layers must precede the volatile
# build-context COPYs below. Otherwise editing any serve.py or config.yaml
# invalidates the downstream weight layers and re-pulls all ~55GB on rebuild.
# Each download sits right after the venv whose huggingface_hub runs it and before
# the next venv, so a relock of requirements-vllm.txt (the orjson waiver in
# .trivyignore expires 2027-01-15) re-pulls the 4 GB UI-TARS layer, not Aria's 50.6 GB.
# PREFETCH_WEIGHTS=0 skips both downloads: a deploy that mounts llama-swap-hf-cache over
# /root/.cache/huggingface (both composes do) only seeds an EMPTY volume from baked weights, so a
# host whose volume is already populated builds without them.
ARG PREFETCH_WEIGHTS=1
# Pre-download AriaUI model weights (50.6 GB on disk)
RUN if [ "${PREFETCH_WEIGHTS}" = "1" ]; then \
        /opt/venvs/aria-ui/bin/python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Aria-UI/Aria-UI-base', revision='3de27f50607b45cb7a2534bcd85adeba96df83a0')"; \
    fi

# --- vLLM virtualenv (plan 2026-12-07-spaceship-llama-swap-serves-a-vllm-with-sixty-advisories) ---
# The UI-TARS, grounding and World-State entries. On Stage 3's CPython 3.12, not the system
# python3: every vLLM release free of high and critical advisories needs Python >=3.11. Installed
# with --require-hashes from llama-swap/requirements-vllm.txt, which Trivy and the dependency graph
# read by name (a bare `pip install vllm==` RUN line is read by neither). No system site-packages.
COPY llama-swap/requirements-vllm.txt /tmp/vllm-requirements.txt
RUN "/opt/python/cpython-${IMAGEGEN_PYTHON}-linux-x86_64-gnu/bin/python3" -m venv /opt/venvs/vllm && \
    /opt/venvs/vllm/bin/pip install --no-cache-dir --require-hashes \
        -r /tmp/vllm-requirements.txt && \
    rm /tmp/vllm-requirements.txt

# Pre-download UI-TARS 2B weights (~4GB), with the vLLM venv's huggingface_hub: the system
# python3 has none.
RUN if [ "${PREFETCH_WEIGHTS}" = "1" ]; then \
        /opt/venvs/vllm/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('ByteDance-Seed/UI-TARS-2B-SFT')"; \
    fi

# Uncomment to pre-download additional models:
# RUN /opt/venvs/vllm/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('ByteDance-Seed/UI-TARS-7B-SFT')"
# RUN /opt/venvs/vllm/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('ByteDance-Seed/UI-TARS-1.5-7B')"

# --- PaddleOCR virtualenv: hash-locked, isolated, on Stage 3's CPython ---
# Phase 4 of the UI Bridge Vision Pipeline plan: runner's OcrClient routes
# `model: paddleocr` requests through llama-swap, and docker/paddleocr/serve.py
# satisfies the OpenAI chat-completions contract by wrapping PaddleOCR.
# Same shape as the Aria and vLLM venvs: no system site-packages, installed with
# --require-hashes from paddleocr/requirements-paddleocr.txt, which Trivy and the dependency
# graph read by name (plan 2026-12-07-spaceship-llama-swap-serves-a-vllm-with-sixty-advisories,
# Phase 5). On CPython 3.12 because Pillow 13, which fixes 12.3.0's advisories, needs >=3.11, and
# paddleocr 2.10.0 takes no PyMuPDF (2.7.0.3 capped it below any cp311+ wheel). CPU-only
# paddlepaddle; a GPU host swaps to `paddlepaddle-gpu` for its CUDA (paddleocr/README.md).
# The import check at the end of the RUN fails the build on an import-time break (numpy 2, OpenCV 5
# and Paddle 3 all moved a major) without downloading a model: only the PaddleOCR() constructor
# does that. It also logs which of the three cv2 distributions the lock installs won.
# PaddleOCR pulls full opencv-python, which dlopens libGL/libglib at import;
# the CUDA base image lacks them → `ImportError: libGL.so.1` at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*
COPY paddleocr/requirements-paddleocr.txt /tmp/paddleocr-requirements.txt
RUN "/opt/python/cpython-${IMAGEGEN_PYTHON}-linux-x86_64-gnu/bin/python3" -m venv /opt/venvs/paddleocr && \
    /opt/venvs/paddleocr/bin/pip install --no-cache-dir --require-hashes \
        -r /tmp/paddleocr-requirements.txt && \
    rm /tmp/paddleocr-requirements.txt && \
    /opt/venvs/paddleocr/bin/python -c "import cv2, numpy, paddle; from paddleocr import PaddleOCR; print('cv2', cv2.__version__, cv2.__file__, 'numpy', numpy.__version__, 'paddle', paddle.__version__)"

# PaddleOCR's default English models (~15 MB), baked so a container start needs no network.
# Without them PaddleOCR() fetches them from paddleocr.bj.bcebos.com on every recreate, and that
# CDN truncated 2 of 2 in-container fetches on 2026-12-13, leaving the entry answering HTTP 500.
# The URLs are paddleocr 2.10.0's MODEL_URLS for lang=en (PP-OCRv4: v3 det, v4 rec, mobile v2.0
# cls); each tar is checked against its sha256 and extracted to the directory PaddleOCR checks
# for inference.pdmodel and inference.pdiparams before it downloads. A paddleocr bump that
# changes those defaults makes PaddleOCR download again at start; update this list with it.
RUN set -e; \
    fetch() { \
        tarball="/tmp/$(basename "$2")"; \
        curl -fsSL --retry 10 --retry-all-errors --retry-delay 3 -C - -o "$tarball" \
            "https://paddleocr.bj.bcebos.com/$2"; \
        echo "$1  $tarball" | sha256sum -c -; \
        mkdir -p "$3"; \
        tar -xf "$tarball" -C "$3" --strip-components=1 --wildcards '*/inference.*'; \
        test -f "$3/inference.pdmodel"; \
        test -f "$3/inference.pdiparams"; \
        rm "$tarball"; \
    }; \
    fetch e740eb522521827cc83da3ba33e1c70ccfd9b3cf7d9a24a420ce4ca5ebb8794f \
        PP-OCRv3/english/en_PP-OCRv3_det_infer.tar /root/.paddleocr/whl/det/en/en_PP-OCRv3_det_infer; \
    fetch d5ae153a6fbdacd5776543d3194c4258154ed6f83467d55de1cc345f7dd20322 \
        PP-OCRv4/english/en_PP-OCRv4_rec_infer.tar /root/.paddleocr/whl/rec/en/en_PP-OCRv4_rec_infer; \
    fetch 507352585040d035da3b1e6374694ad679a850acb0a36a8d0d47984176357717 \
        dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar /root/.paddleocr/whl/cls/ch_ppocr_mobile_v2.0_cls_infer
# PaddleOCR resolves its model directory as $PADDLE_OCR_BASE_DIR, else ~/.paddleocr/. Pinning it
# keeps the baked models found if HOME is overridden. It does not cover a non-root USER: /root
# is mode 0700 here, so a non-root image must move this bake to a world-readable directory.
ENV PADDLE_OCR_BASE_DIR=/root/.paddleocr/

# llama-server's runtime libraries: libcudart/libcublas/libnccl (this base image),
# libcuda.so.1 (the host driver) and libgomp.so.1 — installed explicitly here rather
# than relied on via the PaddleOCR layer, so removing that layer cannot break
# llama-server. The binary itself is copied below, after every venv.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# --- Image facade virtualenv (plan 2026-10-13-image-generation-and-visual-judgment, Phase 10)
# FastAPI over diffusers, in its own venv (no system site-packages: nothing the system python3
# carries is what the licence manifest pins), on Stage 3's CPython 3.12 rather than
# the system python3 (docker/imagegen/manifest.yaml `target`). Installed from the hash-locked
# requirements-runtime.txt, whose library versions and wheel sha256s
# docker/imagegen/tests/test_facade_config.py checks against docker/imagegen/manifest.yaml.
# After the weight layers, so a facade lock change never re-pulls them. The interpreter COPY
# sits above them with the Aria and vLLM venvs, so an IMAGEGEN_PYTHON bump rebuilds them when
# PREFETCH_WEIGHTS=1.
# The image weights are NOT baked in (PD11): docker-compose.yml mounts them at
# /weights/imagegen.
COPY imagegen/requirements-runtime.txt /tmp/imagegen-requirements.txt
RUN "/opt/python/cpython-${IMAGEGEN_PYTHON}-linux-x86_64-gnu/bin/python3" -m venv /opt/venvs/imagegen && \
    /opt/venvs/imagegen/bin/pip install --no-cache-dir --require-hashes \
        -r /tmp/imagegen-requirements.txt && \
    rm /tmp/imagegen-requirements.txt

# The two binaries, after every venv and the weight layers, so bumping llama-swap or llama.cpp
# rebuilds no venv and re-pulls no weights. The GGUFs are bind-mounted under /models/gguf/.
COPY --from=llama-swap-download /install/bin/llama-swap /usr/local/bin/llama-swap
COPY --from=llama-swap-download /install/llama-swap-version /etc/llama-swap-version
COPY --from=llama-cpp-build /install/bin/llama-server /usr/local/bin/llama-server
COPY --from=llama-cpp-build /install/llama-cpp-version /etc/llama-cpp-version

# --- Volatile layers LAST: backend scripts + config change on every repo edit ---
# Build context is docker/ (parent dir), set in docker-compose.yml. Kept after
# the weight downloads so a code/config edit rebuilds only these cheap layers,
# never the 55GB of model weights above.
COPY aria-ui/serve.py aria-ui/aria_inputs.py aria-ui/aria_config.json /opt/backends/aria-ui/
COPY paddleocr/serve.py /opt/backends/paddleocr/serve.py
COPY llama-swap/config.yaml /etc/llama-swap/config.yaml
# The image facade: code, licence manifest, recipes, vendored model code and its config.
# It refuses to start when the manifest or a recipe is not admitted, or the vendored bytes
# drift from their pins (qontinui_imagegen.serve).
COPY imagegen/qontinui_imagegen /opt/imagegen/qontinui_imagegen
COPY imagegen/manifest.yaml imagegen/facade.yaml /opt/imagegen/
COPY imagegen/recipes /opt/imagegen/recipes
COPY imagegen/vendor /opt/imagegen/vendor

EXPOSE 8100

# llama-swap listens on 8100 and manages all backend processes
ENTRYPOINT ["llama-swap", \
    "--config", "/etc/llama-swap/config.yaml", \
    "--listen", "0.0.0.0:8100"]
