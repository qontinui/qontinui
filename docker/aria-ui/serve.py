"""OpenAI-compatible API server for Aria-UI.

Supports two quantization backends (controlled by ARIA_UI_BACKEND env var):
  - "bnb" (default): bitsandbytes NF4, ~13GB VRAM. Works with any GPU.
  - "exl3": ExLlamaV3 EXL3 quantization, ~8-9GB VRAM, 30-50% faster inference.
    Requires pre-quantized EXL3 weights (--model points to EXL3 directory).

Exposes a POST /v1/chat/completions endpoint that accepts image_url
messages (base64 or URL) and returns grounding coordinates.
"""

import argparse
import base64
import io
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logger = logging.getLogger("aria-ui")
logging.basicConfig(level=logging.INFO)

# Global model/processor refs set during lifespan
model = None
processor = None
model_name = None
model_revision = None
backend = None


# ---------------------------------------------------------------------------
# Backend: bitsandbytes NF4 (default)
# ---------------------------------------------------------------------------


def load_model_bnb(name: str, revision: str | None = None):
    """Load Aria-UI with bitsandbytes 4-bit NF4 quantization."""
    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

    logger.info("Loading processor from %s", name)
    proc = AutoProcessor.from_pretrained(name, trust_remote_code=True, revision=revision)

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    logger.info("Loading model from %s with bnb 4-bit quantization", name)
    mdl = AutoModelForCausalLM.from_pretrained(
        name,
        revision=revision,
        quantization_config=quant_config,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    mdl.eval()

    # Patch projector's MultiheadAttention to work with quantized weights.
    # F.multi_head_attention_forward calls F.linear directly on out_proj_weight
    # which fails with quantized Byte weights. Replace MHA modules with a
    # wrapper that routes through the bnb Linear4bit forward instead.
    _patch_mha_for_bnb(mdl)

    logger.info("Model loaded successfully (backend=bnb)")
    return mdl, proc


def _patch_mha_for_bnb(mdl):
    """Replace nn.MultiheadAttention in the projector with a bnb-compatible version."""
    import torch.nn as nn

    for name, parent in mdl.named_modules():
        for attr_name, child in list(parent.named_children()):
            if not isinstance(child, nn.MultiheadAttention):
                continue
            if "projector" not in name and "projector" not in attr_name:
                continue

            wrapper = _BnbMultiheadAttention(child)
            setattr(parent, attr_name, wrapper)
            logger.info("Patched MHA %s.%s for bnb compatibility", name, attr_name)


class _BnbMultiheadAttention(torch.nn.Module):
    """Drop-in replacement for nn.MultiheadAttention that works with bnb Linear4bit.

    In AriaUI's projector, the MHA (embed_dim=1152, num_heads=16, batch_first=False)
    has a regular (non-quantized) in_proj_weight [3456, 1152] and a quantized
    out_proj (Linear4bit). The standard F.multi_head_attention_forward fails because
    it calls F.linear on out_proj.weight directly, which doesn't work with 4-bit params.

    Solution: use F.multi_head_attention_forward for Q/K/V projection + attention,
    but intercept the output projection to route through the bnb Linear4bit forward.
    """

    def __init__(self, orig_mha):
        super().__init__()
        self.embed_dim = orig_mha.embed_dim
        self.num_heads = orig_mha.num_heads
        self.head_dim = orig_mha.head_dim
        self.dropout_p = orig_mha.dropout if hasattr(orig_mha, "dropout") else 0.0
        # in_proj_weight/bias are regular (non-quantized) Parameters
        self.in_proj_weight = orig_mha.in_proj_weight
        self.in_proj_bias = orig_mha.in_proj_bias
        # out_proj is bnb Linear4bit — keep as submodule for bnb forward
        self.out_proj = orig_mha.out_proj

    def forward(self, query, key, value, attn_mask=None, **kwargs):
        import torch.nn.functional as F

        # Use PyTorch's built-in MHA forward for Q/K/V projection + attention.
        # Pass identity matrix for out_proj since we'll apply bnb Linear4bit after.
        identity_w = torch.eye(self.embed_dim, device=query.device, dtype=query.dtype)
        identity_b = torch.zeros(self.embed_dim, device=query.device, dtype=query.dtype)

        attn_output, attn_weights = F.multi_head_attention_forward(
            query,
            key,
            value,
            self.embed_dim,
            self.num_heads,
            self.in_proj_weight,
            self.in_proj_bias,
            None,  # bias_k
            None,  # bias_v
            False,  # add_zero_attn
            self.dropout_p,
            identity_w,
            identity_b,
            training=self.training,
            key_padding_mask=None,
            need_weights=False,
            attn_mask=attn_mask,
        )

        # Apply the quantized out_proj via bnb forward pass
        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights


# ---------------------------------------------------------------------------
# Backend: ExLlamaV3 EXL3 (Phase 2 — requires pre-quantized weights)
# ---------------------------------------------------------------------------


def load_model_exl3(name: str, revision: str | None = None):
    """Load Aria-UI with ExLlamaV3 EXL3 quantization.

    Requires:
      - exllamav3 pip package installed
      - --model pointing to a directory with EXL3-quantized weights
    """
    try:
        from exllamav3 import ExLlamaV3Cache, ExLlamaV3Config, ExLlamaV3Model, ExLlamaV3Tokenizer
    except ImportError as exc:
        raise RuntimeError(
            "ExLlamaV3 not installed. Install with: pip install exllamav3\n"
            "Or use ARIA_UI_BACKEND=bnb for bitsandbytes backend."
        ) from exc

    from transformers import AutoProcessor

    logger.info("Loading processor from %s", name)
    proc = AutoProcessor.from_pretrained(name, trust_remote_code=True, revision=revision)

    logger.info("Loading model from %s with EXL3 quantization", name)
    config = ExLlamaV3Config()
    config.model_dir = name
    config.prepare()

    mdl = ExLlamaV3Model(config)
    cache = ExLlamaV3Cache(mdl)
    mdl.load()

    tokenizer = ExLlamaV3Tokenizer(config)

    logger.info("Model loaded successfully (backend=exl3)")
    # Store cache and tokenizer on the model for access during inference
    mdl._exl3_cache = cache
    mdl._exl3_tokenizer = tokenizer
    return mdl, proc


def generate_exl3(mdl, inputs, max_new_tokens, temperature):
    """Generate text using ExLlamaV3 generator."""
    from exllamav3 import ExLlamaV3Sampler
    from exllamav3.generator import ExLlamaV3DynamicGenerator

    generator = ExLlamaV3DynamicGenerator(
        model=mdl,
        cache=mdl._exl3_cache,
        tokenizer=mdl._exl3_tokenizer,
    )

    settings = ExLlamaV3Sampler.Settings()
    settings.temperature = temperature if temperature > 0 else 0.01
    settings.top_k = 1 if temperature == 0 else 50

    input_ids = inputs["input_ids"]
    output = generator.generate(
        prompt=input_ids,
        max_new_tokens=max_new_tokens,
        gen_settings=settings,
    )
    return output


# ---------------------------------------------------------------------------
# Shared API layer
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, processor, model_name, model_revision, backend
    backend = os.environ.get("ARIA_UI_BACKEND", "bnb").lower()
    if backend == "exl3":
        model, processor = load_model_exl3(model_name, model_revision)
    else:
        model, processor = load_model_bnb(model_name, model_revision)
    yield


app = FastAPI(lifespan=lifespan)


class ImageUrl(BaseModel):
    url: str


class ContentPart(BaseModel):
    type: str
    text: str | None = None
    image_url: ImageUrl | None = None


class Message(BaseModel):
    role: str
    content: str | list[ContentPart]


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[Message]
    max_tokens: int = 512
    temperature: float = 0.0
    stream: bool = False


def _validate_image_url(url: str) -> None:
    """Validate an image URL to prevent SSRF attacks.

    Only allows http:// and https:// URLs with non-empty hostnames.
    Rejects private/internal addresses is best done at the network level
    (e.g., Docker network policies), but scheme and host validation catches
    the most common SSRF vectors (file://, ftp://, gopher://, bare paths, etc.).

    Raises:
        ValueError: If the URL is not a safe http/https URL.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported image URL scheme '{parsed.scheme}': only http/https allowed"
        )
    if not parsed.netloc:
        raise ValueError("Image URL must include a hostname")


def _extract_images_and_text(messages: list[Message]):
    """Parse OpenAI-format messages into text + PIL images."""
    import requests
    from PIL import Image

    images = []
    text_parts = []

    for msg in messages:
        if isinstance(msg.content, str):
            text_parts.append(msg.content)
            continue
        for part in msg.content:
            if part.type == "text" and part.text:
                text_parts.append(part.text)
            elif part.type == "image_url" and part.image_url:
                url = part.image_url.url
                if url.startswith("data:"):
                    header, data = url.split(",", 1)
                    img_bytes = base64.b64decode(data)
                    images.append(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
                else:
                    _validate_image_url(url)
                    resp = requests.get(url, timeout=30)
                    images.append(Image.open(io.BytesIO(resp.content)).convert("RGB"))

    MAX_DIM = 1024
    resized = []
    for img in images:
        w, h = img.size
        if max(w, h) > MAX_DIM:
            scale = MAX_DIM / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        resized.append(img)

    return "\n".join(text_parts), resized


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    try:
        text, images = _extract_images_and_text(req.messages)

        chat_messages = [{"role": "user", "content": []}]
        for _img in images:
            chat_messages[0]["content"].append({"type": "image"})
        chat_messages[0]["content"].append({"type": "text", "text": text})

        if hasattr(processor, "apply_chat_template"):
            prompt = processor.apply_chat_template(
                chat_messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        else:
            image_tokens = "<|img|>" * len(images) if images else ""
            prompt = f"{image_tokens}\n{text}" if image_tokens else text

        inputs = processor(
            text=prompt,
            images=images if images else None,
            return_tensors="pt",
        )

        if backend == "exl3":
            # ExLlamaV3 path
            response_text = generate_exl3(
                model, inputs, req.max_tokens, req.temperature
            )
            input_len = inputs["input_ids"].shape[1]
            gen_len = len(processor.encode(response_text)) if response_text else 0
        else:
            # bitsandbytes path
            def _prepare(k, v):
                if not hasattr(v, "to"):
                    return v
                v = v.to(model.device)
                if v.is_floating_point():
                    v = v.to(torch.bfloat16)
                return v

            inputs = {k: _prepare(k, v) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=req.max_tokens,
                    do_sample=req.temperature > 0,
                    temperature=req.temperature if req.temperature > 0 else None,
                )

            input_len = inputs["input_ids"].shape[1]
            generated = outputs[0][input_len:]
            gen_len = len(generated)
            response_text = processor.decode(generated, skip_special_tokens=True)

        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": response_text,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": input_len,
                    "completion_tokens": gen_len,
                    "total_tokens": input_len + gen_len,
                },
            }
        )

    except Exception:
        logger.exception("Error processing chat completion")
        return JSONResponse(
            status_code=500,
            content={
                "error": {"message": "Internal server error", "type": "server_error"}
            },
        )


@app.get("/health")
async def health():
    return {"status": "ok", "backend": backend}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": model_name,
                "object": "model",
                "owned_by": "aria-ui",
            }
        ],
    }


_SHA_RE = re.compile(r"[0-9a-f]{40}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line. A Hub model id must come with a 40-hex commit revision.

    trust_remote_code runs the repo's Python while the model is built, so an unpinned branch
    would run whatever upstream last pushed. A local path needs no revision.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Aria-UI/Aria-UI-base")
    parser.add_argument(
        "--revision",
        default=None,
        help="40-hex commit sha of the Hub repo (weights and remote code); required for a Hub id",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args(argv)
    is_local = os.path.exists(args.model)
    if not is_local and not (args.revision and _SHA_RE.fullmatch(args.revision)):
        parser.error(
            "--revision must be a 40-hex commit sha when --model is a Hub id "
            f"(got {args.revision!r} for {args.model!r})"
        )
    return args


if __name__ == "__main__":
    args = parse_args()

    model_name = args.model
    model_revision = args.revision
    uvicorn.run(app, host=args.host, port=args.port)
