"""The Aria backend (docker/aria-ui/serve.py) accepts only base64 data: image URLs.

serve.py imports torch at module level and the test project installs none, so a stub
``torch`` goes into ``sys.modules`` before the import.
"""

import base64
import importlib.util
import io
import socket
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

SERVE = Path(__file__).resolve().parents[2] / "aria-ui" / "serve.py"


@pytest.fixture(scope="module")
def serve():
    saved = sys.modules.get("torch")
    sys.modules["torch"] = types.SimpleNamespace(nn=types.SimpleNamespace(Module=object))  # type: ignore[assignment]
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
    urls = ("http://example.com/a.png", "https://example.com/a.png", "file:///etc/passwd")

    # Over HTTP: 400 with the documented message. (The test client's event loop needs
    # real sockets, so the patch below comes after it.)
    client = TestClient(serve.app)  # no `with`: the model-loading lifespan never runs
    for url in urls:
        response = client.post("/v1/chat/completions", json=_request(url))
        assert response.status_code == 400, url
        assert "only data: image URLs are accepted" in response.text

    # The extractor itself never opens a connection: any attempt raises.
    def no_network(*_a, **_k):
        raise AssertionError("serve.py opened a socket")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    for url in urls:
        messages = [serve.Message(**_request(url)["messages"][0])]
        with pytest.raises(serve.ImageUrlError):
            serve._extract_images_and_text(messages)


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
