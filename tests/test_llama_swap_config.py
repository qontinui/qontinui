"""llama-swap's model servers never run Python that ships with a model."""

from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "docker" / "llama-swap" / "config.yaml"


def test_no_vllm_entry_trusts_remote_code():
    text = CONFIG.read_text(encoding="utf-8")
    assert text.count("vllm serve") >= 6
    assert "trust-remote-code" not in text.replace("_", "-")  # vLLM takes either spelling
