"""The orchestrator calls extract() on whichever runtime extractor it selects."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from qontinui.awas.types import AwasAction, AwasManifest
from qontinui.extraction.models.base import ExtractionTarget as OrchestratorTarget
from qontinui.extraction.runtime.awas.extractor import AwasRuntimeExtractor
from qontinui.extraction.runtime.tauri.extractor import TauriExtractor
from qontinui.extraction.runtime.types import ExtractionTarget, RuntimeType
from qontinui.extraction.runtime.uitars.explorer import UITARSExplorer
from qontinui.extraction.runtime.uitars.models import (
    ExplorationTrajectory,
    UITARSAction,
    UITARSActionType,
    UITARSStep,
    UITARSThought,
)


@pytest.mark.asyncio
async def test_awas_extract_returns_the_manifest_actions():
    manifest = AwasManifest.model_validate(
        {
            "specVersion": "1.0",
            "appName": "Shop",
            "baseUrl": "https://shop.test",
            "actions": [
                AwasAction.model_validate(
                    {
                        "id": "list_items",
                        "name": "List items",
                        "method": "GET",
                        "endpoint": "/items",
                        "intent": "List the items",
                        "sideEffect": "read_only",
                    }
                )
            ],
        }
    )
    extractor = AwasRuntimeExtractor()

    async def discover(url):
        return manifest

    extractor.discovery = SimpleNamespace(discover=discover)

    result = await extractor.extract(
        ExtractionTarget(runtime_type=RuntimeType.WEB, url="https://shop.test")
    )

    assert [state.name for state in result.states] == ["Shop (AWAS)"]
    assert len(result.elements) == 1
    assert result.states[0].element_ids == [result.elements[0].id]
    assert not result.errors
    assert not extractor.is_connected


def _step(index, path: Path | None, success=True, error=None):
    return UITARSStep(
        step_index=index,
        thought=UITARSThought(reasoning=f"open screen {index}"),
        action=UITARSAction(action_type=UITARSActionType.CLICK, x=3, y=4),
        screenshot_before_path=path,
        success=success,
        error=error,
    )


def _explorer(steps, monkeypatch):
    explorer = UITARSExplorer.__new__(UITARSExplorer)
    disconnected = []

    async def connect(target):
        pass

    async def disconnect():
        disconnected.append(True)

    async def explore(goal=None, config=None, progress_callback=None):
        assert config.output_dir.name == "screenshots"
        trajectory = ExplorationTrajectory(trajectory_id="t", goal=config.goal)
        for step in steps:
            trajectory.add_step(step)
        trajectory.complete("completed")
        return trajectory

    monkeypatch.setattr(explorer, "connect", connect)
    monkeypatch.setattr(explorer, "disconnect", disconnect)
    monkeypatch.setattr(explorer, "explore", explore)
    return explorer, disconnected


NATIVE = ExtractionTarget(runtime_type=RuntimeType.NATIVE)


@pytest.mark.asyncio
async def test_uitars_extract_returns_states_and_transitions(tmp_path, monkeypatch):
    paths = []
    for index, shade in enumerate((0, 255)):
        path = tmp_path / f"{index}.png"
        Image.fromarray(np.full((20, 40, 3), shade, dtype=np.uint8)).save(path)
        paths.append(path)
    explorer, disconnected = _explorer(
        [
            _step(0, paths[0]),
            _step(1, None, success=False, error="no screen"),
            _step(2, paths[1]),
        ],
        monkeypatch,
    )

    result = await explorer.extract(NATIVE)

    assert len(result.states) == 2
    assert (result.states[0].bbox.width, result.states[0].bbox.height) == (40, 20)
    # The step between the two screens failed unseen: which action led from
    # one to the other is not known
    assert not result.transitions
    assert [state.screenshot_id for state in result.states] == ["0", "1"]
    assert result.errors == ["Step 1: no screen"]
    assert result.screenshots == [str(path) for path in paths]
    assert disconnected


@pytest.mark.asyncio
async def test_uitars_extract_that_saw_nothing_has_errors_and_no_state(monkeypatch):
    explorer, disconnected = _explorer(
        [_step(0, None, success=False, error="no screen")], monkeypatch
    )

    result = await explorer.extract(NATIVE)

    assert not result.states
    assert result.errors[0] == "Step 0: no screen"
    assert "saw no state" in result.errors[1]
    assert disconnected


@pytest.mark.asyncio
async def test_uitars_extract_links_screens_of_consecutive_steps(tmp_path, monkeypatch):
    paths = []
    for index, shade in enumerate((0, 255)):
        path = tmp_path / f"{index}.png"
        Image.fromarray(np.full((20, 40, 3), shade, dtype=np.uint8)).save(path)
        paths.append(path)
    explorer, _ = _explorer([_step(0, paths[0]), _step(1, paths[1])], monkeypatch)

    result = await explorer.extract(NATIVE)

    (transition,) = result.transitions
    assert transition.from_state_id == result.states[0].id
    assert transition.to_state_id == result.states[1].id
    assert transition.trigger_type == "click"
    assert not result.errors


@pytest.mark.parametrize("extractor", [TauriExtractor, UITARSExplorer])
def test_extractors_decline_a_target_of_the_orchestrator_without_raising(extractor):
    assert not extractor.supports_target(OrchestratorTarget(app_id="an.app"))
