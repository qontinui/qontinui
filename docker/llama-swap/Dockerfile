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
# VRAM usage: peak = largest single model (~13GB AriaUI with NF4, or ~6GB UI-TARS 7B)
# vs. previous: ~31GB when all models loaded simultaneously.
#
# Note: AriaUI and vLLM require different transformers versions.
# AriaUI runs in its own venv, isolated (no system site-packages) on Stage 3's CPython and
# installed from the hash-locked aria-ui/requirements-aria.txt. transformers stays 4.45.0
# only because AriaUI's Hub model code imports LLAMA_ATTENTION_CLASSES, which transformers
# removed in 4.48.0. Plan phase 3 removes that need.
# vLLM uses the system Python with its own transformers version.
#
# The image facade's interpreter: the CPython patch release Stage 3 installs and the runtime
# stage builds /opt/venvs/imagegen on. Global so the two stages cannot disagree.
ARG IMAGEGEN_PYTHON=3.12.16

# --- Stage 1: Download llama-swap binary ---
# PINNED to v217, the version Phase 0 measured (plan 2026-10-13-image-generation-and-visual-
# judgment, rule R-route: /v1/images/generations and multipart /v1/images/edits route by
# `model`; rule R-swap: a swap waits for an in-flight request instead of killing it). The
# tarball is checked against the release's own checksums file (llama-swap_217_checksums.txt,
# read 2026-10-17). Bump both together, and only after re-measuring R-route and R-swap on a
# scratch instance: the image facade's admission relies on v217's swap semantics.
FROM ubuntu:22.04 AS llama-swap-download

ARG LLAMA_SWAP_VERSION=217
ARG LLAMA_SWAP_SHA256=273b14da7f37e0d97fc2a2ec2ebfa50d32455710f85024eb04af429a11fe0975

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
# spaceships-5090-can-take-over, Phase 1).
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04 AS llama-cpp-build

ARG LLAMA_CPP_TAG=b11149
ARG LLAMA_CPP_COMMIT=d2e54583c7452353eb35d40431281f6ee984332f
ARG LLAMA_CPP_CUDA_ARCHS="86;89;120"

RUN apt-get update && apt-get install -y --no-install-recommends \
    git cmake build-essential ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch "${LLAMA_CPP_TAG}" https://github.com/ggml-org/llama.cpp /src/llama.cpp && \
    test "$(git -C /src/llama.cpp rev-parse HEAD)" = "${LLAMA_CPP_COMMIT}"

# The CUDA driver library is not present at build time; link against the stub
# the devel image ships (the real libcuda.so.1 comes from the host at runtime).
RUN ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 && \
    cmake -S /src/llama.cpp -B /src/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${LLAMA_CPP_CUDA_ARCHS}" \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs -L/usr/local/cuda/lib64/stubs" && \
    cmake --build /src/build --target llama-server -j"$(nproc)" && \
    install -D -m 0755 /src/build/bin/llama-server /install/bin/llama-server && \
    echo "${LLAMA_CPP_TAG} ${LLAMA_CPP_COMMIT}" > /install/llama-cpp-version

# --- Stage 3: The image facade's interpreter, a uv-managed CPython 3.12 ---
# The facade venv (/opt/venvs/imagegen, in Stage 4) runs CPython 3.12, not the base image's
# python3 (3.10), which vLLM, AriaUI and PaddleOCR keep. Pillow 13.0.0 and filelock 4.2.1
# are the first releases that fix the advisories against the newest ones 3.10 can install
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
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

# Python + system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev python3-venv gcc g++ curl && \
    rm -rf /var/lib/apt/lists/*

# PyTorch from the STABLE cu128 index — 2.10.0 already supports sm_120 (RTX 5090
# Blackwell), which is what the deployed image runs. Stable wheels are pinned and
# never garbage-collected (unlike nightly dated builds, which expire and break
# from-scratch rebuilds). Exact-pin both so the build is reproducible.
RUN pip install --no-cache-dir \
    torch==2.10.0+cu128 \
    torchvision==0.25.0+cu128 \
    --index-url https://download.pytorch.org/whl/cu128

# vLLM for UI-TARS backend (system Python, uses its own transformers version).
# Install AFTER torch so vLLM picks up the pre-installed CUDA-enabled torch.
# Pinned to the proven version — unpinned would resolve a newer vLLM that may
# pull an incompatible torch and break the VLM stack on rebuild.
RUN pip install --no-cache-dir vllm==0.19.0

# --- AriaUI virtualenv: hash-locked, isolated, on Stage 3's CPython ---
# Same shape as the image facade's venv below: no system site-packages (so nothing inherits
# vLLM's unpinned Pillow and friends), installed with --require-hashes from
# aria-ui/requirements-aria.txt, which Trivy and Dependabot read by name. transformers is
# 4.45.0 only because the Hub model code imports LLAMA_ATTENTION_CLASSES, which transformers
# removed in 4.48.0.
ARG IMAGEGEN_PYTHON
COPY --from=imagegen-python /opt/python /opt/python
COPY aria-ui/requirements-aria.txt /tmp/aria-requirements.txt
RUN "/opt/python/cpython-${IMAGEGEN_PYTHON}-linux-x86_64-gnu/bin/python3" -m venv /opt/venvs/aria-ui && \
    /opt/venvs/aria-ui/bin/pip install --no-cache-dir --require-hashes \
        -r /tmp/aria-requirements.txt && \
    rm /tmp/aria-requirements.txt

# --- PaddleOCR virtualenv ---
# Phase 4 of the UI Bridge Vision Pipeline plan: runner's OcrClient routes
# `model: paddleocr` requests through llama-swap, and docker/paddleocr/serve.py
# satisfies the OpenAI chat-completions contract by wrapping PaddleOCR.
# Isolated venv because paddlepaddle pins incompatible numpy/protobuf versus
# vLLM. CPU-only paddlepaddle wheel — the container already has CUDA from
# the base image, so a GPU variant is a swap to the `paddlepaddle-gpu`
# 2.6.2.postNNN build for the host's CUDA (Paddle's own index, see
# paddleocr/README.md) when a host needs it.
# Pillow is capped by the interpreter, not by paddleocr (which asks only
# >=10): this venv runs on the image's system python3 (3.10), and the
# Pillow 13 advisory fixes need >=3.11. 12.3.0 is the newest Pillow 3.10
# can take. The venv cannot move to a newer interpreter either, because
# paddleocr 2.7.0.3 caps PyMuPDF <1.21, which ships no cp311+ wheels.
# PaddleOCR pulls full opencv-python, which dlopens libGL/libglib at import;
# the CUDA base image lacks them → `ImportError: libGL.so.1` at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venvs/paddleocr --system-site-packages && \
    /opt/venvs/paddleocr/bin/pip install --no-cache-dir \
    paddlepaddle==2.6.2 \
    paddleocr==2.7.0.3 \
    fastapi==0.115.5 \
    "uvicorn[standard]==0.32.1" \
    Pillow==12.3.0 \
    numpy==1.26.4

# Copy llama-swap binary
COPY --from=llama-swap-download /install/bin/llama-swap /usr/local/bin/llama-swap
COPY --from=llama-swap-download /install/llama-swap-version /etc/llama-swap-version

# --- Stable, expensive layers FIRST: pre-download model weights (~29GB) ---
# Layer-order discipline: these large RUN layers must precede the volatile
# build-context COPYs below. Otherwise editing any serve.py or config.yaml
# invalidates the downstream weight layers and re-pulls all ~29GB on rebuild.
# Pre-download AriaUI model weights (~25GB)
RUN /opt/venvs/aria-ui/bin/python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Aria-UI/Aria-UI-base', revision='3de27f50607b45cb7a2534bcd85adeba96df83a0')"

# Pre-download UI-TARS 2B weights (~4GB)
RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download('ByteDance-Seed/UI-TARS-2B-SFT')"

# Uncomment to pre-download additional models:
# RUN /opt/venvs/aria-ui/bin/python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Aria-UI/Aria-UI-context-aware')"
# RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download('ByteDance-Seed/UI-TARS-7B-SFT')"
# RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download('ByteDance-Seed/UI-TARS-1.5-7B')"

# llama-server (GGUF LLM backend) — placed AFTER the weight downloads so adding
# or bumping it never invalidates the ~29GB weight layers above. Its runtime
# libraries: libcudart/libcublas/libnccl (this base image), libcuda.so.1 (the
# host driver) and libgomp.so.1 — installed explicitly here rather than relied
# on via the PaddleOCR layer, so removing that layer cannot break llama-server.
# The GGUFs are bind-mounted under /models/gguf/.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=llama-cpp-build /install/bin/llama-server /usr/local/bin/llama-server
COPY --from=llama-cpp-build /install/llama-cpp-version /etc/llama-cpp-version

# --- Image facade virtualenv (plan 2026-10-13-image-generation-and-visual-judgment, Phase 10)
# FastAPI over diffusers, in its own venv (no system site-packages: the system torch 2.10 and
# vLLM above are not what the licence manifest pins), on Stage 3's CPython 3.12 rather than
# the system python3 (docker/imagegen/manifest.yaml `target`). Installed from the hash-locked
# requirements-runtime.txt, whose library versions and wheel sha256s
# docker/imagegen/tests/test_facade_config.py checks against docker/imagegen/manifest.yaml.
# After the weight layers, like llama-server, so a facade lock change never re-pulls them.
# The interpreter COPY sits above them with the Aria venv, so an IMAGEGEN_PYTHON bump rebuilds them.
# The image weights are NOT baked in (PD11): docker-compose.yml mounts them at
# /weights/imagegen.
COPY imagegen/requirements-runtime.txt /tmp/imagegen-requirements.txt
RUN "/opt/python/cpython-${IMAGEGEN_PYTHON}-linux-x86_64-gnu/bin/python3" -m venv /opt/venvs/imagegen && \
    /opt/venvs/imagegen/bin/pip install --no-cache-dir --require-hashes \
        -r /tmp/imagegen-requirements.txt && \
    rm /tmp/imagegen-requirements.txt

# --- Volatile layers LAST: backend scripts + config change on every repo edit ---
# Build context is docker/ (parent dir), set in docker-compose.yml. Kept after
# the weight downloads so a code/config edit rebuilds only these cheap layers,
# never the 29GB of model weights above.
COPY aria-ui/serve.py /opt/backends/aria-ui/serve.py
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
