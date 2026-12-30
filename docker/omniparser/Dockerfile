# torch 2.13.0 or later is needed for GHSA-rrmf-rvhw-rf47; no scanner reads this image.
FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime@sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5

WORKDIR /app

# System deps for OpenCV and EasyOCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies — pinned to recent majors with Blackwell (sm_120)
# kernel support via the base image's CUDA 13.2 runtime.
# --break-system-packages: base image is Python 3.12 with PEP 668
# externally-managed — safe to override inside a container.
RUN pip install --no-cache-dir --break-system-packages \
    "ultralytics>=8.3" \
    "easyocr>=1.7" \
    "transformers>=5.25,<6" \
    "accelerate>=1.1" \
    "fastapi>=0.115" \
    "uvicorn[standard]>=0.32" \
    "python-multipart>=0.0.9" \
    "pillow>=11"
# Every specifier is quoted: unquoted, the shell reads ``>=8.3`` as a
# redirection, so pip gets the bare name and no lower bound.
# Florence-2 comes from florence-community, in the format built into
# transformers. microsoft/Florence-2-base runs Python from its own repo,
# which fails to load on transformers 5.

# Pre-download model weights at build time.
# OmniParser V2 YOLO weights: ultralytics' YOLO() needs a local .pt path;
# HF repo IDs are not resolved, so fetch the icon_detect weights file
# explicitly via hf_hub_download.
RUN python -c "import os; from huggingface_hub import hf_hub_download; \
    p = hf_hub_download('microsoft/OmniParser-v2.0', 'icon_detect/model.pt'); \
    os.makedirs('/app/weights', exist_ok=True); \
    import shutil; shutil.copy(p, '/app/weights/icon_detect.pt'); \
    print('YOLO weights at /app/weights/icon_detect.pt')"

# Sanity-load to prime any ultralytics post-download state
RUN python -c "from ultralytics import YOLO; YOLO('/app/weights/icon_detect.pt')"

# Florence-2 captioning model (~500MB)
RUN python -c "from transformers import AutoProcessor, AutoModelForImageTextToText; \
    AutoProcessor.from_pretrained('florence-community/Florence-2-base'); \
    AutoModelForImageTextToText.from_pretrained('florence-community/Florence-2-base')"

# EasyOCR models (~100MB)
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)"

# The base ships setuptools 81; 84.1.0 fixes GHSA-h35f-9h28-mq5c and GHSA-xmj3-9gf7-h52w.
RUN pip install --no-cache-dir --break-system-packages "setuptools>=84.1.0"

COPY server.py .

# transformers can swap model layers for kernels it downloads from the Hugging Face Hub, most
# of them with no commit hash. Off here, as in the other model servers.
ENV USE_HUB_KERNELS=0

# Default the server to the pre-downloaded weights path. Overridable via
# the OMNIPARSER_YOLO_MODEL env var in docker-compose.
ENV OMNIPARSER_YOLO_MODEL=/app/weights/icon_detect.pt

EXPOSE 8080

# Health check every 30s
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"

ENTRYPOINT ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
