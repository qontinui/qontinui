# Qontinui

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A Python library for model-based GUI automation with intelligent state management and visual recognition.

## Research Foundation

Based on [**Model-based GUI Automation**](https://link.springer.com/article/10.1007/s10270-025-01319-9) published in Springer's Software and Systems Modeling journal (October 2025).

The research provides:
- Mathematical proof of complexity reduction (exponential → polynomial)
- First testable approach to GUI automation (unit tests, integration tests)
- Formal framework for robust visual APIs for RL agents
- Enables reliable dataset generation for AI training

## Overview

Qontinui enables building robust GUI automation through:
- **Model-based state management** using [MultiState](https://github.com/qontinui/multistate) | [Docs](https://qontinui.github.io/multistate/)
- **Visual recognition** with OpenCV template matching
- **JSON configuration** for defining automation workflows
- **Cross-platform support** (Windows, macOS, Linux)

Qontinui is a Python port of [Brobot](https://github.com/jspinak/brobot), a Java library for GUI automation (2018-2024).

## Installation

This repository has no release on PyPI yet. The `qontinui` distribution on
PyPI (0.1.1, uploaded 2025-11-09) is an older MIT-licensed build: it requires
torch and torchvision unconditionally and has none of the `ml`, `omniparser`
or `uitars` extras described below. Install from source until a release from
this repository is published.

### From source

qontinui path-depends on two sibling repositories (see `pyproject.toml`), so
clone all three side by side:

```bash
git clone https://github.com/qontinui/qontinui.git
git clone https://github.com/qontinui/multistate.git
git clone https://github.com/qontinui/qontinui-schemas.git

cd qontinui
poetry install
poetry run python scripts/enforce_package_owners.py

# Or with pip (the two sibling checkouts must be present)
pip install -e .
```

The default install is **torch-free**. The heavy ML stack (torch, torchvision,
transformers, ultralytics, easyocr, sentence-transformers, …) powering CLIP/RAG
embeddings, OmniParser detection, and OCR naming is an opt-in extra:

```bash
poetry install --extras ml          # full ML stack (multi-GB, pulls CUDA torch)
poetry install --extras omniparser  # OmniParser detection (torch, transformers, ultralytics, easyocr + PaddleOCR)
poetry install --extras uitars      # UI-TARS local inference (torch + transformers + bitsandbytes)
```

Pick one, or combine them in one command (`poetry install --extras "ml uitars"`):
each `poetry install` removes the extras it does not name. Rerun
`scripts/enforce_package_owners.py` afterwards. With pip, use
`pip install -e ".[ml]"`; pip ignores Poetry's CUDA torch source and installs
the PyPI torch wheel.

Without `ml`, everything imports fine; ML-backed classes raise an
`ImportError` naming the extra when instantiated.

Run `scripts/enforce_package_owners.py` after every `poetry install`. Several
dependencies install the same `cv2/` package, and Poetry's parallel install can
leave those files mixed between them or torn. The script detects that and
reinstalls the declared owner (`opencv-python-headless`) from `poetry.lock`; its
docstring explains why. Without it, `import cv2` can crash. pip installs
one package at a time, so it cannot tear these files. It also resolves versions
without `poetry.lock`, so after a pip install run only
`python scripts/enforce_package_owners.py --check`, which reports which package
won.

### Dependencies

Qontinui requires:
- **[MultiState](https://github.com/qontinui/multistate)** - Multi-state state management
- **OpenCV** - Image template matching
- **pynput** - Input control

## Quick Start

### JSON Configuration

Create an automation configuration in JSON:

```json
{
  "version": "2.0.0",
  "metadata": {"name": "Login"},
  "states": [
    {
      "id": "login-screen",
      "name": "Login Screen",
      "isInitial": true,
      "locations": [{"id": "user-field", "name": "User name field", "x": 640, "y": 360}]
    }
  ],
  "workflows": [
    {
      "id": "login",
      "name": "Login",
      "version": "1.0.0",
      "actions": [
        {
          "id": "enter-user",
          "type": "TYPE",
          "config": {
            "clickTarget": {"type": "stateLocation", "locationId": "user-field"},
            "text": "username@example.com",
            "pressEnter": true
          }
        },
        {"id": "wait", "type": "WAIT", "config": {"duration": 1000}}
      ],
      "connections": {}
    }
  ]
}
```

Actions that `connections` does not order run in the order of the list. See
[examples/simple_automation.json](examples/simple_automation.json) for states linked by
a transition, and [ci-templates/examples](ci-templates/examples) for states that are
recognised by images.

### Command Line

```bash
qontinui validate automation_config.json           # refuses what run would refuse, for every workflow
qontinui run automation_config.json -w login       # one workflow; the first without -w
qontinui test automation_config.json               # every workflow, with a report
qontinui integration-test automation_config.json   # without touching the screen
```

### Python API

```python
from qontinui.json_executor import JSONRunner

# Initialize runner
runner = JSONRunner()

# Load configuration
runner.load_configuration("automation_config.json")

# Execute automation
success = runner.run("login", monitor_index=0)
```

### Desktop Application

Use [Qontinui Runner](https://github.com/qontinui/qontinui-runner) for a GUI interface to create and run automations.

## Architecture

```
qontinui/
├── src/qontinui/
│   ├── json_executor/       # JSON configuration execution
│   ├── model/               # State, Transition, Image models
│   ├── hal/                 # Hardware Abstraction Layer
│   └── multistate_adapter/  # MultiState integration
```

## Features

### Current
- ✅ JSON-based automation configuration
- ✅ Template-based image matching
- ✅ Multi-state state management
- ✅ Process and state machine execution modes
- ✅ Cross-platform input control (pynput, via the HAL)
- ✅ Hardware abstraction layer for multiple backends
- ✅ **Self-healing system** with action caching, visual validation, and optional LLM assistance
- ✅ **AWAS integration** for structured web automation via AI action manifests

### Planned
- 🔄 AI-enhanced visual recognition (SAM, CLIP)
- 🔄 Domain-specific language (DSL)
- 🔄 Advanced Brobot migration tools
- 🔄 Cloud execution via qontinui-web

## Self-Healing

Qontinui includes an intelligent self-healing system that automatically recovers from element lookup failures:

- **Action Caching** - Remembers successful element locations for instant replay
- **Visual Search** - Finds elements at lower thresholds and multiple scales when exact matching fails
- **LLM Assistance** - Optionally uses vision models (local Ollama or cloud APIs) to locate elements by description

```python
from qontinui.actions.find import FindAction, FindOptions
from qontinui.healing import HealingConfig, configure_healing

# Enable local LLM healing (optional)
configure_healing(HealingConfig.with_ollama())

# Find with self-healing enabled
options = FindOptions(
    similarity=0.85,
    enable_healing=True,
    healing_context_description="Submit button",
    use_cache=True,
    store_in_cache=True,
)

result = await FindAction().find(pattern, options)
```

See [Self-Healing Documentation](docs/self-healing.md) for complete configuration options and API reference.

## AWAS (AI Web Action Standard)

Qontinui includes AWAS support for structured web automation. AWAS enables websites to expose machine-readable action manifests that AI agents can discover and execute.

### Key Components

```
qontinui/src/qontinui/awas/
├── types.py       # Pydantic models for manifests and actions
├── discovery.py   # Manifest discovery with caching
├── executor.py    # HTTP action execution
└── extractor.py   # Web extraction strategy
```

### Usage

```python
from qontinui.awas.discovery import AwasDiscoveryService
from qontinui.awas.executor import AwasExecutor

# Discover AWAS manifest
discovery = AwasDiscoveryService()
manifest = await discovery.discover("https://example.com")

# List available actions
for action in manifest.actions:
    print(f"{action.method} {action.endpoint}: {action.intent}")

# Execute an action
executor = AwasExecutor()
result = await executor.execute(
    manifest=manifest,
    action_id="list_items",
    params={"limit": 10}
)
```

### Benefits

- **10-100x faster** than vision-based automation
- **No visual templates** to maintain
- **Typed parameters** with validation
- **Structured responses** for reliable parsing

See [AWAS Integration Guide](docs/awas-integration.md) for complete API reference.

## Testing

Run the test suite:

```bash
# Run all tests
poetry run pytest

# Run with coverage
poetry run pytest --cov=src/qontinui

# Run specific test file
poetry run pytest tests/json_executor/test_json_runner.py
```

## Contributing

Outside pull requests are not accepted at present. Bug reports are welcome as [GitHub issues](https://github.com/qontinui/qontinui/issues); see [CONTRIBUTING.md](CONTRIBUTING.md) for how to report one and for the terms that would apply if outside contributions open.

Please note that this project is released with a [Code of Conduct](CODE_OF_CONDUCT.md). By participating in this project you agree to abide by its terms.

Qontinui is a faithful port of Brobot. When contributing, please preserve Brobot's architecture and behavior.

## Documentation

- **GitHub**: [github.com/qontinui/qontinui](https://github.com/qontinui/qontinui)
- **Issues**: [GitHub Issues](https://github.com/qontinui/qontinui/issues)
- **Self-Healing Guide**: [docs/self-healing.md](docs/self-healing.md)
- **MultiState Docs**: [qontinui.github.io/multistate](https://qontinui.github.io/multistate/)
- **Research Paper**: [Springer SoSyM](https://link.springer.com/article/10.1007/s10270-025-01319-9)

## License

Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later). See [LICENSE](LICENSE) for full terms.

## Acknowledgments

- [Brobot](https://github.com/jspinak/brobot) - The original Java library
- [MultiState](https://github.com/qontinui/multistate) - Multi-state state management
- [pynput](https://github.com/moses-palmer/pynput) - Mouse and keyboard input
- [OpenCV](https://opencv.org/) - Computer vision

## Related Projects

- **[qontinui-runner](https://github.com/qontinui/qontinui-runner)** - Desktop application (Rust/TypeScript)
- **[qontinui-web](https://qontinui.com)** - Web-based visual builder (launching Feb 2026)
- **[multistate](https://github.com/qontinui/multistate)** - State management library | [Docs](https://qontinui.github.io/multistate/)
- **[Brobot](https://github.com/jspinak/brobot)** - Original Java implementation (2018-2024)

