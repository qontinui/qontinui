"""A search that could not be made is not a search that found nothing."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from qontinui.actions.find.find_options import FindOptions
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.discovery.element_detection.omniparser_detector import OmniParserDetector
from qontinui.exceptions import VisualSearchError
from qontinui.find.backends.accessibility_backend import AccessibilityBackend
from qontinui.find.backends.base import DetectionBackend, DetectionResult
from qontinui.find.backends.batch_template_match_backend import (
    BatchTemplateMatchBackend,
)
from qontinui.find.backends.cascade import CascadeDetector, MatchSettings
from qontinui.find.backends.edge_template_backend import EdgeTemplateMatchBackend
from qontinui.find.backends.feature_match_backend import FeatureMatchBackend
from qontinui.find.backends.grounding_vlm_backend import GroundingVLMBackend
from qontinui.find.backends.invariant_match_backend import InvariantMatchBackend
from qontinui.find.backends.ocr_backend import OCRBackend
from qontinui.find.backends.omniparser_backend import OmniParserBackend
from qontinui.find.backends.omniparser_config import OmniParserSettings
from qontinui.find.backends.omniparser_service_backend import OmniParserServiceBackend
from qontinui.find.backends.qatm_backend import QATMBackend
from qontinui.find.backends.scale_adaptive_backend import ENV_FLAG, ScaleAdaptiveBackend
from qontinui.find.backends.semantic_accessibility_backend import (
    SemanticAccessibilityBackend,
)
from qontinui.find.backends.template_match_backend import TemplateMatchBackend
from qontinui.find.backends.vision_llm_backend import VisionLLMBackend
from qontinui.healing.llm_client import DisabledVisionClient
from qontinui.model.element import Pattern

SCREEN = np.random.default_rng(1).integers(0, 255, (60, 80, 3), dtype=np.uint8)
BROKEN = RuntimeError("the model is broken")
HIT = DetectionResult(1, 2, 3, 4, confidence=0.9, backend_name="hit")


def pattern() -> Pattern:
    return Pattern(
        id="button",
        name="button",
        pixel_data=SCREEN[10:30, 10:40].copy(),
        mask=np.ones((20, 30), dtype=np.uint8),
    )


class Backend(DetectionBackend):
    """Gives the results, or raises the error it was made with."""

    def __init__(
        self,
        name: str,
        outcome: list[DetectionResult] | Exception,
        cost: float = 1,
        *,
        kinds: tuple[str, ...] = ("template", "label"),
        available: bool = True,
    ) -> None:
        self._name = name
        self._outcome = outcome
        self._cost = cost
        self._kinds = kinds
        self._available = available

    def find(self, needle: Any, haystack: Any, config: Any) -> list[DetectionResult]:
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome

    def supports(self, needle_type: str) -> bool:
        return needle_type in self._kinds

    def estimated_cost_ms(self) -> float:
        return self._cost

    def is_available(self) -> bool:
        return self._available

    @property
    def name(self) -> str:
        return self._name


def search(*backends: Backend, **config: Any) -> list[DetectionResult]:
    return CascadeDetector(list(backends)).find("Save", SCREEN, config)


def test_a_cascade_in_which_every_backend_fails_raises():
    with pytest.raises(VisualSearchError) as error:
        search(
            Backend("first", RuntimeError("out of memory")),
            Backend("second", OSError("no route to host"), 2),
        )
    assert "first: RuntimeError: out of memory" in str(error.value)
    assert "second: OSError: no route to host" in str(error.value)
    assert isinstance(error.value.__cause__, OSError)


@pytest.mark.parametrize(
    "backends",
    [
        [Backend("works", [])],
        [Backend("broken", BROKEN), Backend("works", [], 2)],
        [Backend("works", []), Backend("broken", BROKEN, 2)],
    ],
)
def test_a_completed_search_without_a_match_is_empty(backends: list[Backend]):
    assert search(*backends) == []


def test_a_match_counts_whatever_failed_before():
    [found] = search(Backend("broken", BROKEN), Backend("hit", [HIT], 2))
    assert (found.x, found.y) == (1, 2)


@pytest.mark.parametrize(
    "backends",
    [
        [],
        [Backend("off", [], available=False)],
        [Backend("other", [], kinds=("role",))],
    ],
    ids=["none", "unavailable", "other kind"],
)
def test_a_cascade_without_a_backend_for_the_needle_raises(backends: list[Backend]):
    with pytest.raises(VisualSearchError, match="no backend .* 'template'"):
        search(*backends)


def test_a_cascade_out_of_time_raises():
    with pytest.raises(VisualSearchError, match="time budget of 0ms was used up"):
        search(Backend("works", []), max_time_ms=0)


def with_fallback(tree: Any, fallback: Backend, *others: Backend) -> CascadeDetector:
    return CascadeDetector([Backend("accessibility", tree), fallback, *others])


@pytest.mark.parametrize("tree", [[], BROKEN], ids=["empty", "broken"])
def test_an_empty_accessibility_tree_does_not_hide_a_failed_fallback(tree: Any):
    cascade = with_fallback(tree, Backend("omniparser", OSError("no weights"), 9))
    with pytest.raises(VisualSearchError, match="omniparser: OSError: no weights"):
        cascade.find("Save", SCREEN, {"needle_type": "label"})


@pytest.mark.parametrize("tree", [[], BROKEN], ids=["empty", "broken"])
def test_a_fallback_that_completed_answers(tree: Any):
    cascade = with_fallback(tree, Backend("omniparser", [], 9))
    assert cascade.find("Save", SCREEN, {"needle_type": "label"}) == []


@pytest.mark.parametrize(
    "fallback",
    [
        Backend("omniparser", [], 9, available=False),
        Backend("omniparser", [], 9, kinds=("template",)),
    ],
    ids=["unavailable", "other kind"],
)
def test_a_fallback_that_cannot_run_does_not_end_the_search(fallback: Backend):
    cascade = with_fallback([], fallback, Backend("vision_llm", [HIT], 10))
    [found] = cascade.find("Save", SCREEN, {"needle_type": "label"})
    assert found.x == HIT.x


def test_a_broken_tree_goes_to_a_fallback_that_is_no_other_backend():
    cascade = CascadeDetector(
        [Backend("accessibility", BROKEN), Backend("template", [], 2)]
    )
    cascade.register_terminal_fallback(Backend("other", [HIT]))
    [found] = cascade.find("Save", SCREEN, {"needle_type": "label"})
    assert found.x == HIT.x


@pytest.mark.parametrize("last", [[], [HIT]], ids=["nothing", "hit"])
def test_a_preferred_fallback_that_failed_is_not_forgotten(last: list[DetectionResult]):
    cascade = with_fallback(
        [], Backend("omniparser", OSError("no weights"), 9), Backend("ocr", last, 5)
    )
    settings = MatchSettings(preferred_backend="omniparser")
    config = {"needle_type": "label", "match_settings": settings}
    if last:
        assert len(cascade.find("Save", SCREEN, config)) == 1
    else:
        with pytest.raises(VisualSearchError, match="no weights"):
            cascade.find("Save", SCREEN, config)


def test_a_cascade_that_may_try_nothing_says_so():
    with pytest.raises(VisualSearchError, match="max_backends is 0"):
        search(Backend("works", []), max_backends=0)


# The backends


class Capture:
    """A connected accessibility tree that cannot be read."""

    def is_connected(self) -> bool:
        return True

    async def find_nodes(self, _selector: Any) -> Any:
        raise BROKEN

    async def capture_tree(self) -> Any:
        raise BROKEN


def broken(**methods: Any) -> MagicMock:
    mock = MagicMock(**methods)
    for name in ("find", "find_matches", "find_features", "find_all_patterns", "find_text"):
        getattr(mock, name).side_effect = BROKEN
    for name in ("find_element", "ground", "post"):
        getattr(mock, name).side_effect = BROKEN
    return mock


def with_part(backend: Any, part: str, value: Any) -> Any:
    setattr(backend, part, lambda: value)
    return backend


def scale_adaptive() -> Any:
    backend = with_part(ScaleAdaptiveBackend(), "_get_extractor", MagicMock())
    backend._run_matching = MagicMock(side_effect=BROKEN)
    return backend


def grounding_vlm() -> Any:
    backend = GroundingVLMBackend()
    backend._client = broken()
    return backend


BACKENDS = {
    "accessibility": (lambda: AccessibilityBackend(Capture()), "Save"),
    "batch_template": (
        lambda: with_part(BatchTemplateMatchBackend(), "_get_matcher", broken()),
        pattern(),
    ),
    "edge": (EdgeTemplateMatchBackend, pattern()),
    "feature": (FeatureMatchBackend, pattern()),
    "invariant": (InvariantMatchBackend, pattern()),
    "ocr": (lambda: OCRBackend(broken()), "Save"),
    "grounding_vlm": (grounding_vlm, "Save"),
    "omniparser_service": (
        lambda: with_part(OmniParserServiceBackend(), "_ensure_client", broken()),
        "Save",
    ),
    "qatm": (lambda: with_part(QATMBackend(), "_get_matcher", broken()), pattern()),
    "scale_adaptive": (scale_adaptive, pattern()),
    "semantic_accessibility": (lambda: SemanticAccessibilityBackend(Capture()), "Save"),
    "template": (
        lambda: with_part(TemplateMatchBackend(), "_get_matcher", broken()),
        pattern(),
    ),
    "vision_llm": (lambda: VisionLLMBackend(broken()), "Save"),
}


@pytest.mark.parametrize("make, needle", BACKENDS.values(), ids=BACKENDS.keys())
def test_a_backend_lets_its_error_out(
    monkeypatch: pytest.MonkeyPatch, make: Any, needle: Any
):
    monkeypatch.setenv(ENV_FLAG, "1")
    if make in (EdgeTemplateMatchBackend, FeatureMatchBackend, InvariantMatchBackend):
        # They search with OpenCV itself
        monkeypatch.setattr("cv2.cvtColor", MagicMock(side_effect=BROKEN))
    with pytest.raises(RuntimeError, match="the model is broken"):
        make().find(needle, SCREEN, {})


NO_IMAGE = pytest.mark.parametrize(
    "make",
    [
        EdgeTemplateMatchBackend,
        FeatureMatchBackend,
        InvariantMatchBackend,
        lambda: with_part(OmniParserBackend(), "_ensure_detector", MagicMock()),
        OmniParserServiceBackend,
        QATMBackend,
        ScaleAdaptiveBackend,
        lambda: VisionLLMBackend(MagicMock()),
    ],
)


def test_an_unreadable_screen_is_not_an_absent_text():
    with pytest.raises(TypeError, match="NoneType"):
        OCRBackend(MagicMock()).find("Save", None, {})


@NO_IMAGE
def test_a_haystack_that_is_no_image_raises(monkeypatch: pytest.MonkeyPatch, make: Any):
    monkeypatch.setenv(ENV_FLAG, "1")
    with pytest.raises(TypeError, match="NoneType"):
        make().find(pattern(), None, {})


def semantic(
    monkeypatch: pytest.MonkeyPatch, matches: list[Any], reply: Any = BROKEN
) -> list[Any]:
    """Search a tree without elements by a fuzzy search, then ask the LLM."""
    from qontinui.hal.implementations.accessibility import uia_semantic

    monkeypatch.setattr(uia_semantic, "fuzzy_match_nodes", lambda *_a, **_k: matches)
    monkeypatch.setattr(uia_semantic, "_flatten_nodes", lambda *_a, **_k: [])
    monkeypatch.setattr(uia_semantic, "format_nodes_for_llm", lambda _s: "0: Save")
    capture = SimpleNamespace(
        capture_tree=AsyncMock(return_value=SimpleNamespace(title="App", root=None))
    )
    llm = SimpleNamespace(complete=AsyncMock(side_effect=[reply]))
    backend = SemanticAccessibilityBackend(
        capture, llm_client=llm, cache_enabled=False, llm_threshold=0.95
    )
    return backend.find("Save", None, {"min_confidence": 0.5})


def test_a_failed_llm_raises_if_nothing_else_answered(monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(RuntimeError, match="the model is broken"):
        semantic(monkeypatch, [])


@pytest.mark.parametrize(
    "reply, message",
    [("I am overloaded", "gave no index"), ("INDEX: 7\nCONFIDENCE: 0.9", "7 of 0")],
)
def test_an_unusable_reply_does_not_say_absent(
    monkeypatch: pytest.MonkeyPatch, reply: str, message: str
):
    with pytest.raises(ValueError, match=message):
        semantic(monkeypatch, [], reply)


def test_an_llm_can_say_absent(monkeypatch: pytest.MonkeyPatch):
    assert semantic(monkeypatch, [], "INDEX: none\nCONFIDENCE: 0.9") == []


def test_an_error_body_of_the_omniparser_service_raises():
    client = MagicMock()
    client.post.return_value.json.return_value = {"error": "model not loaded"}
    backend = with_part(OmniParserServiceBackend(), "_ensure_client", client)
    with pytest.raises(ValueError, match="model not loaded"):
        backend.find("Save", SCREEN, {"needle_type": "text"})


def test_a_disabled_vision_client_is_not_asked():
    with pytest.raises(VisualSearchError, match="no backend was available"):
        search(VisionLLMBackend(DisabledVisionClient()))


def omniparser(
    monkeypatch: pytest.MonkeyPatch,
    *texts: Any,
    caption: Any = BROKEN,
    confidence: float = 0.95,
) -> OmniParserBackend:
    """A backend that sees one element per text, 20 pixels apart."""
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    detector = OmniParserDetector(settings=OmniParserSettings(enabled=True))
    detector._ensure_loaded = lambda: None
    detector._run_yolo = lambda *_a: [
        (20 * i, 0, 20 * i + 16, 16, confidence, 0) for i in range(len(texts))
    ]
    detector._ocr_engine = MagicMock()
    detector._ocr_engine.extract_text.side_effect = [
        text if text is BROKEN else " ".join(text) for text in texts
    ]
    detector._caption_model = MagicMock()
    detector._caption_processor = MagicMock()
    detector._caption_processor.batch_decode.side_effect = [[caption]] * 9
    if caption is BROKEN:
        detector._caption_processor.side_effect = BROKEN
    return with_part(OmniParserBackend(), "_ensure_detector", detector)


TEXT = {"needle_type": "text"}
ICONS = np.zeros((40, 60, 3), np.uint8)
ICONS[4:12, 24:32] = 255


def test_a_label_that_was_read_is_found_although_another_failed(
    monkeypatch: pytest.MonkeyPatch,
):
    for texts in (["Save"], []), (["Save"], BROKEN):
        [found] = omniparser(monkeypatch, *texts).find("Save", ICONS, TEXT)
        assert (found.x, found.label) == (0, "Save")


@pytest.mark.parametrize(
    "texts, caption",
    [((["Open"], BROKEN), "a button"), ((["Open"], []), BROKEN), ((BROKEN,), BROKEN)],
    ids=["ocr", "caption", "both"],
)
def test_a_label_that_could_not_be_read_may_be_the_one(
    monkeypatch: pytest.MonkeyPatch, texts: Any, caption: Any
):
    backend = omniparser(monkeypatch, *texts, caption=caption)
    with pytest.raises(RuntimeError, match="1 of . elements .* the model is broken"):
        backend.find("Save", ICONS, TEXT)


def test_labels_that_were_read_can_say_absent(monkeypatch: pytest.MonkeyPatch):
    backend = omniparser(monkeypatch, ["Open"], [], caption="a gear")
    assert backend.find("Save", ICONS, TEXT) == []


def test_an_element_that_could_not_count_need_not_be_read(
    monkeypatch: pytest.MonkeyPatch,
):
    backend = omniparser(monkeypatch, BROKEN, confidence=0.4)
    assert backend.find("Save", ICONS, TEXT) == []


def test_a_caption_that_failed_does_not_stop_the_next(monkeypatch: pytest.MonkeyPatch):
    backend = omniparser(monkeypatch, [], [], caption="gear")
    decode = backend._ensure_detector()._caption_processor.batch_decode
    decode.side_effect = [BROKEN, ["gear"]]
    [found] = backend.find("gear", ICONS, TEXT)
    assert found.x == 20


def test_an_image_search_needs_no_label(monkeypatch: pytest.MonkeyPatch):
    backend = omniparser(monkeypatch, BROKEN, BROKEN)
    best = backend.find(ICONS[:16, 20:36], ICONS, {"needle_type": "template"})[0]
    assert (best.x, best.confidence) == (20, pytest.approx(0.95))


def test_the_omniparser_service_reports_a_label_it_could_not_read():
    client = MagicMock()
    box = {"x": 1, "y": 1, "width": 9, "height": 9, "confidence": 0.9}
    client.post.return_value.json.return_value = {
        "elements": [{**box, "label": "Open"}, {**box, "label_error": "OCR is broken"}]
    }
    backend = with_part(OmniParserServiceBackend(), "_ensure_client", client)
    assert backend.find("Open", SCREEN, TEXT)
    with pytest.raises(RuntimeError, match="1 of 2 .* OCR is broken"):
        backend.find("Save", SCREEN, TEXT)


def test_a_failed_llm_leaves_the_fuzzy_match(monkeypatch: pytest.MonkeyPatch):
    node = SimpleNamespace(
        name="Save", role="button", ref="r", automation_id=None, bounds=(1, 2, 3, 4)
    )
    match = SimpleNamespace(
        node=node, score=0.7, match_type="fuzzy", matched_term="save"
    )
    [found] = semantic(monkeypatch, [match])
    assert (found.x, found.confidence) == (1, 0.7)


# A caller whose own search did complete


def test_a_failed_cascade_after_a_template_search_is_logged(
    caplog: pytest.LogCaptureFixture,
):
    finder = RealFindImplementation.__new__(RealFindImplementation)
    finder._cascade_detector = CascadeDetector([Backend("broken", BROKEN)])
    with caplog.at_level(logging.WARNING):
        assert finder._try_cascade_fallback(pattern(), SCREEN, FindOptions()) == []
    assert "broken: RuntimeError: the model is broken" in caplog.text
