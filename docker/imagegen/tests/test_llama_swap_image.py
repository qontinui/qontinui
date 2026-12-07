"""Static facts about the llama-swap image's Aria backend."""

from pathlib import Path

DOCKER = Path(__file__).resolve().parents[2]


def test_no_unlicensed_aria_entry():
    for name in ("llama-swap/config.yaml", "llama-swap/Dockerfile"):
        assert "Aria-UI-context-aware" not in (DOCKER / name).read_text(encoding="utf-8"), name


def test_no_standalone_aria_image():
    assert not (DOCKER / "aria-ui" / "Dockerfile").exists()
    assert not (DOCKER / "aria-ui" / "docker-compose.yml").exists()
