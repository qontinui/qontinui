# Runtime Extraction

Runtime extraction for live applications across different runtime environments.

## Overview

The runtime extraction module provides extractors that connect to live applications and extract their GUI state through browser automation, DOM inspection, and interaction simulation. This complements static analysis by discovering the actual runtime behavior of applications.

## Architecture

```
runtime/
├── base.py                 # RuntimeExtractor abstract base class
├── types.py               # Core types and data structures
├── playwright/            # Playwright-based web extractor
│   ├── extractor.py      # PlaywrightExtractor implementation
│   └── __init__.py
├── tauri/                 # Tauri application extractor
│   ├── extractor.py      # TauriExtractor implementation
│   ├── mock.py           # Tauri API mocks (Python)
│   └── __init__.py
├── awas/                  # Extractor for sites with an AWAS manifest
├── uitars/                # UI-TARS explorer for desktop applications
└── injection/             # JavaScript injection scripts
    ├── tauri_mock.js     # Full Tauri API mock script
    └── __init__.py
```

## Extractors

### PlaywrightExtractor

Extracts UI state from web applications using Playwright.

**Features:**
- Reuses existing `ElementClassifier` and `RegionDetector` from web extraction
- Extracts interactive elements (buttons, inputs, links, etc.)
- Detects UI regions (navigation, modals, sidebars, etc.)
- Captures screenshots
- Simulates user interactions

**Usage:**

`extract()` runs a whole extraction: it connects, crawls the same-origin pages and
disconnects.

```python
from qontinui.extraction.runtime import (
    ExtractionTarget,
    PlaywrightExtractor,
    RuntimeType,
)

target = ExtractionTarget(runtime_type=RuntimeType.WEB, url="https://example.com")
result = await PlaywrightExtractor().extract(target)
print(f"{len(result.states)} states, {len(result.elements)} elements")
```

To drive the application step by step, connect and disconnect yourself:

```python
from qontinui.extraction.runtime.base import InteractionAction

extractor = PlaywrightExtractor()
try:
    await extractor.connect(target)
    capture = await extractor.extract_current_state()
    await extractor.simulate_interaction(
        InteractionAction(action_type="click", target_selector="button.submit")
    )
    await extractor.navigate_to_route("https://example.com/about")
    about = await extractor.extract_current_state()
finally:
    await extractor.disconnect()
```

### TauriExtractor

Extracts UI state from Tauri applications by connecting to their dev server and injecting Tauri API mocks.

**How it works:**
1. Starts the Tauri dev server (if `app_dev_command` provided)
2. Connects to it via Playwright
3. Injects Tauri API mocks so the app runs in browser
4. Uses Playwright's DOM extraction capabilities

**Features:**
- Automatic Tauri API mocking
- Custom mock responses
- Dev server management
- Event simulation

**Usage:**

```python
from qontinui.extraction.runtime import (
    ExtractionTarget,
    RuntimeType,
    TauriExtractor,
)

target = ExtractionTarget(
    runtime_type=RuntimeType.TAURI,
    url="http://localhost:1420",  # Tauri dev server
    app_dev_command="npm run tauri dev",  # Optional: auto-start
    tauri_config_path="./src-tauri/tauri.conf.json",
    tauri_mocks={"get_user": {"name": "Test User", "id": 123}},
    viewport=(1280, 720),
)

extractor = TauriExtractor()
try:
    await extractor.connect(target)
    await extractor.inject_custom_mock("get_settings", {"theme": "dark"})
    await extractor.simulate_tauri_event("notification", {"title": "Test"})
    capture = await extractor.extract_current_state()
finally:
    await extractor.disconnect()
```

### AwasRuntimeExtractor

Reads the actions that a website declares in its AWAS manifest. `extract()` returns
one state for the site, with one element for each action. The orchestrator selects
`PlaywrightExtractor` first for web targets, so use this one directly.

### UITARSExplorer

Explores a desktop application with UI-TARS. **`extract()` moves the mouse and types
on the keyboard of the machine it runs on**, for as many steps and as long as the
UI-TARS settings allow. It is registered only if the UI-TARS dependencies are
installed.

### Standalone Mock Script

The full Tauri mock is available as a standalone JavaScript file:

```python
from qontinui.extraction.runtime.injection import (
    TAURI_MOCK_JS_PATH,
    get_tauri_mock_script
)

# Get path to JavaScript file
print(TAURI_MOCK_JS_PATH)

# Get script contents
script = get_tauri_mock_script()
```

Or use directly with Playwright:

```python
await page.add_init_script(path=str(TAURI_MOCK_JS_PATH))
```

## Integration with Existing Code

### Reusing Web Extraction Components

The `PlaywrightExtractor` reuses the existing web extraction components:

- `ElementClassifier` from `qontinui.extraction.web.element_classifier`
- `RegionDetector` from `qontinui.extraction.web.region_detector`
- Models from `qontinui.extraction.web.models`

This ensures consistency between static web extraction and runtime extraction.

### Data Compatibility

All extractors produce the same data structures:

- `ExtractedElement` - GUI elements
- `ExtractedState` - UI states/regions
- `ExtractedTransition` - State transitions
- `BoundingBox` - Element positions

These can be directly used with the rest of the Qontinui pipeline.

## Future Extractors

### ElectronExtractor (Planned)

Similar to TauriExtractor, will mock Electron APIs:
- IPC communication
- Native modules
- File system access
- Window management

### NativeExtractor (Planned)

For native desktop applications, through accessibility APIs:
- Windows: UI Automation API
- macOS: Accessibility API
- Linux: AT-SPI

## Testing

```bash
pytest tests/test_runtime_extractor_extract.py tests/test_runtime_extractor_cancel.py
```

## Contributing

When adding new extractors:

1. Inherit from `RuntimeExtractor`
2. Implement all abstract methods
3. Add to `runtime/__init__.py`
4. Add tests under `tests/`
5. Update this README

## License

Part of the Qontinui project. See main LICENSE file.
