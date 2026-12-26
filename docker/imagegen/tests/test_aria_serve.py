"""The Aria backend (docker/aria-ui/serve.py) accepts only base64 data: image URLs, runs no
code from the model repository, and refuses Hub weights that are not pinned to a commit.

serve.py loads the weights into transformers' native Aria model (plan 2026-12-07-the-llama-
swap-images-aria-venv-pins-a-transformers-with-six-high-advisories-that-no-scanner-sees,
Phase 3), and aria_inputs.py keeps the image split the Hub processor served with.

serve.py imports torch at module level and the test project installs none, so a stub
``torch`` goes into ``sys.modules`` before the import.
"""

import ast
import asyncio
import base64
import importlib.util
import io
import os
import socket
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ARIA_UI = Path(__file__).resolve().parents[2] / "aria-ui"
SERVE = ARIA_UI / "serve.py"
SHA = "3de27f50607b45cb7a2534bcd85adeba96df83a0"


@pytest.fixture(scope="module")
def serve(aria_inputs):
    saved = sys.modules.get("torch")
    sys.modules["torch"] = types.SimpleNamespace(bfloat16="bfloat16")  # type: ignore[assignment]
    try:
        spec = importlib.util.spec_from_file_location("aria_serve_under_test", SERVE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        if saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved


@pytest.fixture(scope="module")
def aria_inputs():
    """aria_inputs.py, importable as ``aria_inputs`` (serve.py imports it by that name)."""
    spec = importlib.util.spec_from_file_location("aria_inputs", ARIA_UI / "aria_inputs.py")
    module = importlib.util.module_from_spec(spec)
    saved = sys.modules.get("aria_inputs")
    sys.modules["aria_inputs"] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        if saved is None:
            sys.modules.pop("aria_inputs", None)
        else:
            sys.modules["aria_inputs"] = saved


def _png_data_url() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _request(url: str) -> dict:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "find it"},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }
        ]
    }


def test_http_image_url_is_refused_without_a_socket(serve, monkeypatch):
    # No outbound connection can start: name resolution and connect both raise. (The
    # test client's own event loop only needs socketpair, which this leaves alone.)
    def no_network(*_a, **_k):
        raise AssertionError("serve.py opened a connection")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    client = TestClient(serve.app)  # no `with`: the model-loading lifespan never runs

    for url in ("http://example.com/a.png", "https://example.com/a.png", "file:///etc/passwd"):
        response = client.post("/v1/chat/completions", json=_request(url))
        assert response.status_code == 400, url
        assert "only data: image URLs are accepted" in response.text


def test_data_url_decodes(serve):
    messages = [serve.Message(**_request(_png_data_url())["messages"][0])]
    text, images = serve._extract_images_and_text(messages)
    assert text == "find it"
    assert len(images) == 1 and images[0].size == (4, 4)


def test_non_image_data_url_is_refused(serve):
    messages = [serve.Message(**_request("data:text/plain;base64,aGk=")["messages"][0])]
    with pytest.raises(serve.ImageUrlError):
        serve._extract_images_and_text(messages)


def test_host_defaults_to_loopback():
    assert 'default="127.0.0.1"' in SERVE.read_text(encoding="utf-8")


def test_hub_model_needs_a_commit_sha(serve):
    for bad in ([], ["--revision", "main"], ["--revision", SHA[:39]], ["--revision", SHA.upper()]):
        with pytest.raises(SystemExit) as exc:
            serve.parse_args(["--model", "Aria-UI/Aria-UI-base", *bad])
        assert exc.value.code == 2
    args = serve.parse_args(["--model", "Aria-UI/Aria-UI-base", "--revision", SHA])
    assert args.revision == SHA


def test_local_model_path_needs_no_revision(serve, tmp_path):
    args = serve.parse_args(["--model", str(tmp_path)])
    assert args.revision is None


def _record_transformers(monkeypatch) -> dict:
    """Swap ``transformers`` for a fake whose loaders record their arguments."""
    calls: dict = {}

    def recorder(name):
        def from_pretrained(*args, **kwargs):
            calls[name] = (args, kwargs)
            calls[f"{name}_hub_kernels"] = os.environ["USE_HUB_KERNELS"]
            return types.SimpleNamespace(eval=lambda: None)

        return types.SimpleNamespace(from_pretrained=from_pretrained)

    fake = types.SimpleNamespace(
        AutoTokenizer=recorder("tokenizer"),
        AutoProcessor=recorder("processor"),
        AutoModelForCausalLM=recorder("hub_model"),
        AriaForConditionalGeneration=recorder("model"),
        AriaConfig=types.SimpleNamespace(from_json_file=lambda path: ("config", path)),
        BitsAndBytesConfig=lambda **kw: ("bnb", kw),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setenv("USE_HUB_KERNELS", "inherited")  # serve.py overwrites it; undone after
    return calls


def test_the_model_loads_with_hub_kernels_off(serve, monkeypatch):
    """transformers >= 5.25 swaps in unpinned Hub kernels unless USE_HUB_KERNELS is false."""
    calls = _record_transformers(monkeypatch)
    serve.load_model_bnb("Aria-UI/Aria-UI-base", SHA)
    assert calls["model_hub_kernels"] == "0"


def test_startup_loads_native_aria_with_no_hub_code(serve, monkeypatch):
    """The server's startup (lifespan, which llama-swap's cmd reaches through uvicorn) loads the
    pinned weights into the native Aria model and never runs code from the model repository."""
    calls = _record_transformers(monkeypatch)
    monkeypatch.setattr(serve, "model_name", "Aria-UI/Aria-UI-base")
    monkeypatch.setattr(serve, "model_revision", SHA)
    monkeypatch.setattr(serve, "model_config_path", "sentinel.json")
    # lifespan assigns these globals itself; registering them here makes monkeypatch undo that.
    monkeypatch.setattr(serve, "model", None)
    monkeypatch.setattr(serve, "tokenizer", None)

    async def start():
        async with serve.lifespan(serve.app):
            pass

    asyncio.run(start())
    assert "hub_model" not in calls and "processor" not in calls, calls
    for name in ("tokenizer", "model"):
        args, kwargs = calls[name]
        assert args == ("Aria-UI/Aria-UI-base",), name
        assert kwargs["revision"] == SHA, name
        assert not kwargs.get("trust_remote_code"), name
    assert calls["model"][1]["key_mapping"] is serve.KEY_MAPPING
    assert calls["model"][1]["config"] == ("config", "sentinel.json")


def test_loader_passes_the_pinned_revision_and_no_hub_code(serve, monkeypatch):
    """load_model_bnb hands the pinned revision to both loads, loads the native model through
    KEY_MAPPING and the native config, and never asks for trust_remote_code."""
    calls = _record_transformers(monkeypatch)
    serve.load_model_bnb("Aria-UI/Aria-UI-base", SHA, "cfg.json")

    for name in ("tokenizer", "model"):
        args, kwargs = calls[name]
        assert args == ("Aria-UI/Aria-UI-base",), name
        assert kwargs["revision"] == SHA, name
        assert not kwargs.get("trust_remote_code"), name
    model_kwargs = calls["model"][1]
    assert model_kwargs["key_mapping"] is serve.KEY_MAPPING
    assert model_kwargs["config"] == ("config", "cfg.json")
    assert model_kwargs["quantization_config"][1]["bnb_4bit_quant_type"] == "nf4"


def test_no_hub_code_execution():
    """No call in docker/aria-ui/ passes trust_remote_code=True, so no Python from the model
    repository runs when the backend loads."""
    found = []
    for path in sorted(ARIA_UI.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if isinstance(node, ast.keyword) and node.arg == "trust_remote_code":
                if not (isinstance(node.value, ast.Constant) and node.value.value is False):
                    found.append(f"{path.name}:{node.value.lineno}")
    assert not found, found
    assert (ARIA_UI / "aria_inputs.py").exists() and (ARIA_UI / "aria_config.json").exists()


@pytest.mark.parametrize(
    ("size", "grid"),
    [
        # Grids the Hub processor (split_image=True) chose for these screenshots: a 4:3 image
        # takes the 4x3 grid plus the whole image, a 16:9 one 2x1 plus the whole image.
        ((640, 480), (4, 3)),
        ((1024, 768), (4, 3)),
        ((1280, 720), (2, 1)),
        ((1920, 1080), (2, 1)),
        ((2560, 1440), (2, 1)),
        ((1000, 1000), (2, 2)),
        ((500, 3000), (1, 6)),
    ],
)
def test_split_matches_the_served_processor(aria_inputs, size, grid):
    image = Image.new("RGB", size, "white")
    crops = aria_inputs.split_image(image)
    assert crops[0] is image
    assert len(crops) == 1 + grid[0] * grid[1]
    assert all(c.size == (980, 980) for c in crops[1:])


def test_one_by_one_grid_is_the_whole_image_alone(aria_inputs, monkeypatch):
    monkeypatch.setattr(aria_inputs, "SPLIT_RATIOS", [[1, 1]])
    image = Image.new("RGB", (640, 480))
    crops = aria_inputs.split_image(image)
    assert len(crops) == 1 and crops[0].size == (980, 980)


def test_each_crop_expands_to_its_queries(aria_inputs):
    tok = aria_inputs.IMAGE_TOKEN
    prompt = f"<|im_start|>user <fim_prefix>{tok}<fim_suffix>a{tok}b"
    text = aria_inputs.expand_image_tokens(prompt, [13, 3])
    assert text.count(tok) == (13 + 3) * 256
    assert text.endswith(tok * (3 * 256) + "b")
    with pytest.raises(ValueError):
        aria_inputs.expand_image_tokens(prompt, [13])
