# PaddleOCR — llama-swap OpenAI-API shim

Wraps PaddleOCR with the `POST /v1/chat/completions` API that the
qontinui-runner's `OcrClient` (Phase 4 of the UI Bridge Vision
Pipeline) routes through. The runner's OCR_SYSTEM_PROMPT asks the
model to emit a JSON array of `{bbox, text, confidence}`; this shim's
`serve.py` runs PaddleOCR and returns exactly that shape as
`choices[0].message.content`.

## Usage

The shim is built into the `llama-swap` container at
`/opt/backends/paddleocr/serve.py` (see `../llama-swap/Dockerfile`)
and selected via the `paddleocr` model alias:

```bash
curl -s -X POST http://localhost:8100/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{
    "model": "paddleocr",
    "messages": [
      { "role": "user", "content": [
          { "type": "text", "text": "Extract all text from this image." },
          { "type": "image_url",
            "image_url": { "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAA…" } }
        ]
      }
    ]
  }' | jq -r '.choices[0].message.content' | jq .
```

→
```json
[
  { "bbox": { "x": 120, "y": 44, "w": 88, "h": 32 },
    "text": "Save", "confidence": 0.97 }
]
```

The runner's `OcrClient.extract()` does this call automatically when
the agent fires `POST /ui-bridge/vision/extract`.

## Configuration

Env vars, set on the llama-swap container or via the model's `cmd`:

| Var | Default | Purpose |
|---|---|---|
| `PADDLEOCR_LANG` | `en` | Language hint; comma-list for multi-lang (`en,ch`). |
| `PADDLEOCR_USE_GPU` | `0` | Set `1` to enable GPU inference (requires `paddlepaddle-gpu` wheel). |
| `PADDLEOCR_USE_ANGLE_CLS` | `1` | Enable text-angle classifier. Cheap, leave on. |

## Why an OpenAI-API shim, not a native PaddleOCR API?

The runner is intentionally backend-agnostic — it speaks one protocol
(OpenAI chat completions) to llama-swap and lets the proxy route to
whatever's behind the alias. That way a future swap (PaddleOCR →
Tesseract → a VLM-based OCR) is one alias edit, not a runner code
change. The shim is ~200 lines of FastAPI; the contract savings are
worth it.

## GPU variant

The paddleocr venv in `../llama-swap/Dockerfile` runs on the image's
uv-managed CPython 3.12 and installs, with `--require-hashes`, from
`requirements-paddleocr.txt`, compiled from `requirements-paddleocr.in`
(the compile command is in the `.in` file's header). It carries the CPU
`paddlepaddle` wheel. There is no separate PaddleOCR image. For a GPU
host, swap the `.in` line for the CUDA-specific GPU build, re-compile
the lock with that index added, and rebuild the llama-swap image:

```diff
-paddlepaddle==3.3.1
+--extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu130/
+paddlepaddle-gpu==3.3.1
```

`cu130` is the CUDA 13.0 index, the base image's CUDA. For another CUDA
release, use that release's index, and first check that it lists a
cp312 `linux_x86_64` wheel of the version: not every CUDA index carries
every version. PyPI carries only one generic `paddlepaddle-gpu` build. Paddle's GPU builds
also load cuDNN at runtime, and the llama-swap base image is not a
`-cudnn` tag, so add cuDNN before relying on the GPU path. PaddleOCR's
GPU wheel matrix is documented at
https://www.paddlepaddle.org.cn/install/quick.
