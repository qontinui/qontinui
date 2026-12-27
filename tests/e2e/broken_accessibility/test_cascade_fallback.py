"""Live E2E test: the InteractabilityFilter on a real mspaint capture.

A synthetic backend returns a mix of canvas-interior and real-toolbar bboxes
on an mspaint screenshot; the InteractabilityFilter drops the canvas-interior
ones and keeps the toolbar ones.

Run with::

    pytest qontinui/tests/e2e/broken_accessibility -v --run-live-e2e

Requires Docker + docker-compose (for the OmniParser service), Windows
(for mspaint), and a real display.
"""

from __future__ import annotations

from typing import Any

import pytest

from qontinui.find.backends.base import DetectionBackend, DetectionResult
from qontinui.find.backends.interactability_filter import InteractabilityFilter

pytestmark = pytest.mark.live_e2e


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class SyntheticCandidateBackend(DetectionBackend):
    """Returns a predetermined list of candidates regardless of input.

    Used in test 3 to feed the InteractabilityFilter a mix of real and
    fake candidates and verify it drops the non-interactive ones.
    """

    def __init__(
        self, candidates: list[DetectionResult], cost_ms: float = 2000.0
    ) -> None:
        self._candidates = candidates
        self._cost = cost_ms

    def find(
        self, needle: Any, haystack: Any, config: dict[str, Any]
    ) -> list[DetectionResult]:
        # Return copies so filter mutations don't leak across calls.
        import dataclasses

        return [
            dataclasses.replace(c, metadata=dict(c.metadata)) for c in self._candidates
        ]

    def supports(self, needle_type: str) -> bool:
        return True

    def estimated_cost_ms(self) -> float:
        return self._cost

    @property
    def name(self) -> str:
        return "synthetic_candidates"


# ---------------------------------------------------------------------------
# Interactability filter on real mspaint capture
# ---------------------------------------------------------------------------


def test_interactability_filter_drops_canvas_interior(
    omniparser_service: str,
    live_app: Any,
    screen_capture: Any,
) -> None:
    """Filter rejects non-interactive bboxes, keeps real interactive ones.

    Self-calibrating: queries OmniParser YOLO directly to discover where the
    real interactive regions are on this specific mspaint capture (no
    hardcoded layout assumptions), then builds:

      - 3 ``real_*`` candidates cloned from actual YOLO-detected regions
        (known-interactive ground truth)
      - 3 ``fake_*`` candidates placed deep inside the canvas area at
        coordinates chosen to be outside every YOLO region

    The filter should drop all 3 fake_* and keep all 3 real_*.
    """
    from qontinui.discovery.element_detection.omniparser_detector import OmniParserDetector
    from qontinui.find.backends.omniparser_config import OmniParserSettings

    live_app("mspaint.exe", window_title="Paint")
    import time

    time.sleep(1.5)
    haystack = screen_capture()
    img_h, img_w = haystack.shape[:2]

    # Self-calibration step 1: ask YOLO directly for the ground-truth
    # interactive regions in this capture.
    try:
        detector = OmniParserDetector(settings=OmniParserSettings(enabled=True))
        interactive = detector.get_interactive_regions(haystack)
    except Exception as e:
        pytest.skip(f"Local OmniParserDetector unavailable for filter test: {e}")

    if len(interactive) < 3:
        pytest.skip(
            f"YOLO found {len(interactive)} interactive regions on mspaint — "
            f"need at least 3 to construct the ground-truth positives"
        )

    # Pick 3 ground-truth positives: clone real YOLO regions. These MUST
    # survive the filter (IoU=1.0 against themselves).
    real_candidates = [
        DetectionResult(
            x=ix,
            y=iy,
            width=iw,
            height=ih,
            confidence=0.95,
            backend_name="synthetic_candidates",
            label=f"real_{i}",
        )
        for i, (ix, iy, iw, ih, _) in enumerate(interactive[:3])
    ]

    # Self-calibration step 2: find 3 canvas-interior points that don't
    # overlap any YOLO region. Scan from bottom-right (definitely canvas)
    # backwards, checking each 20x20 candidate against the interactive set.
    def _inside_any_interactive(px: int, py: int, pw: int, ph: int) -> bool:
        for ix, iy, iw, ih, _ in interactive:
            if not (px + pw <= ix or px >= ix + iw or py + ph <= iy or py >= iy + ih):
                return True
        return False

    fake_candidates: list[DetectionResult] = []
    for i, (fx_frac, fy_frac) in enumerate([(0.6, 0.6), (0.5, 0.7), (0.7, 0.5)]):
        fx, fy = int(img_w * fx_frac), int(img_h * fy_frac)
        if _inside_any_interactive(fx, fy, 20, 20):
            continue
        fake_candidates.append(
            DetectionResult(
                x=fx,
                y=fy,
                width=20,
                height=20,
                confidence=0.95,
                backend_name="synthetic_candidates",
                label=f"fake_{i}",
            )
        )

    if len(fake_candidates) < 3:
        pytest.skip(
            f"Could not find 3 canvas-interior points not overlapping any "
            f"YOLO region (found {len(fake_candidates)}) — mspaint layout "
            f"unusually dense, rerun or resize"
        )

    backend = SyntheticCandidateBackend(real_candidates + fake_candidates)
    filtered_backend = InteractabilityFilter(backend, iou_threshold=0.1)
    filtered = filtered_backend.find(
        needle=None,
        haystack=haystack,
        config={"needle_type": "description", "min_confidence": 0.0},
    )
    kept_labels = {r.label for r in filtered}

    expected_real = {c.label for c in real_candidates}
    expected_fake = {c.label for c in fake_candidates}

    # All 3 real_* (cloned from YOLO ground truth) must survive
    missing_real = expected_real - kept_labels
    assert not missing_real, (
        f"InteractabilityFilter dropped real YOLO-ground-truth candidates: "
        f"missing={missing_real}, kept={kept_labels}"
    )

    # No fake_* (canvas-interior, outside every YOLO region) may survive
    surviving_fake = expected_fake & kept_labels
    assert not surviving_fake, (
        f"InteractabilityFilter kept canvas-interior non-interactive "
        f"candidates: surviving={surviving_fake}, kept={kept_labels}"
    )
