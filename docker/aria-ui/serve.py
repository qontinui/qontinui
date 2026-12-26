"""OpenAI-compatible API server for Aria-UI, on transformers' native Aria model.

Aria-UI/Aria-UI-base is an Aria fine-tune. Its weights load into transformers' own
``AriaForConditionalGeneration`` through four checkpoint renames (``KEY_MAPPING``) and the native
config kept beside this file (``aria_config.json``, built from the repo's own config.json values),
so no code from the model repository is ever run: there is no ``trust_remote_code``. The weights
are still pinned to one commit (``--revision``). ``aria_inputs`` keeps the image split the model
was served with.

Quantization: bitsandbytes NF4. The 64 experts (45.8 GB in bf16) are 3-D parameters that
bitsandbytes leaves unquantized, so no 32 GB card holds the model.

Exposes a POST /v1/chat/completions endpoint that accepts image_url
messages (data: URLs only) and returns grounding coordinates.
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

import aria_inputs
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logger = logging.getLogger("aria-ui")
logging.basicConfig(level=logging.INFO)

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aria_config.json")

# Aria-UI-base's checkpoint names -> transformers' native Aria names. transformers' own Aria
# conversion (the llava prefixes, and the experts' fc1/fc2 -> gate_up_proj/down_proj) runs after
# these. All 792 checkpoint tensors then match a native parameter of the same shape; the native
# vision post_layernorm has no checkpoint tensor and is unused (the projector reads the last
# encoder hidden state, taken before it).
KEY_MAPPING = {
    r"^vision_tower\.vision_model\.": "vision_tower.",
    r"\.cross_attn\.ln_kv\.": ".cross_attn.layer_norm_kv.",
    r"^multi_modal_projector\.ffn\.": "multi_modal_projector.feed_forward.",
    r"^multi_modal_projector\.ln_ffn\.": "multi_modal_projector.layer_norm.",
}

# Global model/tokenizer refs set during lifespan
model = None
tokenizer = None
model_name = None
model_revision = None
model_config_path = DEFAULT_CONFIG


def load_model_bnb(name: str, revision: str | None = None, config_path: str = DEFAULT_CONFIG):
    """Load Aria-UI into transformers' native Aria with bitsandbytes 4-bit NF4 quantization."""
    # transformers >= 5.25 replaces model layers with code from kernels-community repositories
    # by default, by version number and with no hash; only pinned code runs here.
    os.environ["USE_HUB_KERNELS"] = "0"
    from transformers import (
        AriaConfig,
        AriaForConditionalGeneration,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    logger.info("Loading tokenizer from %s@%s", name, revision)
    tok = AutoTokenizer.from_pretrained(
        name, revision=revision, extra_special_tokens={"image_token": aria_inputs.IMAGE_TOKEN}
    )

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    logger.info("Loading model from %s@%s with bnb 4-bit quantization", name, revision)
    mdl = AriaForConditionalGeneration.from_pretrained(
        name,
        revision=revision,
        config=AriaConfig.from_json_file(config_path),
        key_mapping=KEY_MAPPING,
        quantization_config=quant_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    mdl.eval()
    logger.info("Model loaded successfully (backend=bnb)")
    return mdl, tok


# ---------------------------------------------------------------------------
# API layer
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    model, tokenizer = load_model_bnb(model_name, model_revision, model_config_path)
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


class ImageUrlError(ValueError):
    """The request carried an image URL that is not a base64 data: image URL."""


def _extract_images_and_text(messages: list[Message]):
    """Parse OpenAI-format messages into text + PIL images."""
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
                header, sep, data = url.partition(",")
                if not (sep and header.startswith("data:image/") and header.endswith(";base64")):
                    raise ImageUrlError("only data: image URLs are accepted")
                img_bytes = base64.b64decode(data)
                images.append(Image.open(io.BytesIO(img_bytes)).convert("RGB"))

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

        prompt = tokenizer.apply_chat_template(
            chat_messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = aria_inputs.encode(tokenizer, prompt, images)

        def _prepare(v):
            v = v.to(model.device)
            if v.is_floating_point():
                v = v.to(torch.bfloat16)
            return v

        inputs = {k: _prepare(v) for k, v in inputs.items()}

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
        response_text = tokenizer.decode(generated, skip_special_tokens=True)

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

    except ImageUrlError as exc:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": str(exc), "type": "invalid_request_error"}},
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
    return {"status": "ok", "backend": "bnb"}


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

    The weights are pinned to one commit so a moved upstream branch can never change what is
    served. A local path needs no revision.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Aria-UI/Aria-UI-base")
    parser.add_argument(
        "--revision",
        default=None,
        help="40-hex commit sha of the Hub repo; required for a Hub id",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="native AriaConfig JSON for the weights (default: the bundled aria_config.json)",
    )
    parser.add_argument("--host", default="127.0.0.1")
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
    model_config_path = args.config
    uvicorn.run(app, host=args.host, port=args.port)
