"""docker/aria-ui/serve.py refuses to load Hub model code that is not pinned to a commit.

The model loads with trust_remote_code=True, which runs the repo's Python while the model is
built. A branch name would run whatever upstream last pushed. The test project installs no
torch, so a stub `torch` module stands in before serve.py is imported.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

SERVE = Path(__file__).resolve().parents[2] / "aria-ui" / "serve.py"
SHA = "3de27f50607b45cb7a2534bcd85adeba96df83a0"


@pytest.fixture(scope="module")
def serve():
    saved = sys.modules.get("torch")
    stub = types.ModuleType("torch")
    stub.nn = types.SimpleNamespace(Module=object)  # serve.py subclasses torch.nn.Module
    sys.modules["torch"] = stub
    try:
        spec = importlib.util.spec_from_file_location("aria_serve_under_test", SERVE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        if saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved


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


def test_both_loaders_take_the_pinned_revision(serve):
    import inspect

    for loader in (serve.load_model_bnb, serve.load_model_exl3):
        assert "revision" in inspect.signature(loader).parameters, loader.__name__
