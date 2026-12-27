"""SAM3 is called the way its package works, and says so when it cannot run."""

import logging
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from qontinui import _sam3
from qontinui.extraction.vision.models import SAM3Config
from qontinui.extraction.vision.sam3 import SAM3Segmenter
from qontinui.extraction.vision.sam3 import sam3_segmenter as segmenter_module
from qontinui.rag import segment_vectorizer
from qontinui.rag.segment_vectorizer import SegmentVectorizer
from qontinui.semantic.processors import sam3_processor as processor_module
from qontinui.semantic.processors.base import ProcessorConfig
from qontinui.semantic.processors.sam3_processor import SAM3Processor
from tests.sam3_stand_in import Sam3, rectangle

SCREEN = np.zeros((40, 60, 3), dtype=np.uint8)
BUTTON = rectangle(5, 6, 40, 20)
ICON = rectangle(50, 30, 8, 9)


def install(monkeypatch, package):
    for name, module in package.modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return package


@pytest.fixture
def sam3(monkeypatch):
    """The package, with a button and an icon on the screen."""
    package = install(monkeypatch, Sam3())
    package.by_text = [
        # The box is an estimate of its own, here larger than the mask
        (BUTTON > 0, (2.2, 3.1, 48.7, 29.9), 0.9),
        (ICON > 0, (50.0, 30.0, 58.0, 39.0), 0.6),
    ]

    def at_point(x, y):
        # As the model does: three masks, and not the best one first
        for logits in (BUTTON, ICON):
            if logits[int(y), int(x)] > 0:
                return [(rectangle(0, 0, 60, 40), 0.3), (logits, 0.8), (logits, 0.1)]
        return [(np.full((40, 60), -5.0), 0.2)]

    package.at_point = at_point
    for module in (processor_module, segment_vectorizer, segmenter_module):
        monkeypatch.setattr(module, "find_checkpoint", lambda: "found.pt")
    return package


@pytest.fixture
def absent(monkeypatch, sam3):
    monkeypatch.setitem(sys.modules, "sam3", None)
    monkeypatch.setitem(sys.modules, "sam3.model", None)
    monkeypatch.setitem(sys.modules, "sam3.model.sam3_image_processor", None)


def processor(**config):
    made = SAM3Processor("weights.pt")
    made.configure(ProcessorConfig(enable_ocr=False, **config))
    return made


def boxes(scene):
    found = [obj.location.to_bounding_box() for obj in scene.objects]
    return [(box.x, box.y, box.width, box.height) for box in found]


class TestProcessor:
    def test_without_the_package_it_raises(self, absent):
        with pytest.raises(ImportError, match="--no-deps git.*facebookresearch/sam3.git@"):
            SAM3Processor()

    def test_without_torch_it_names_the_extra(self, monkeypatch, sam3):
        monkeypatch.setitem(sys.modules, "torch", None)
        with pytest.raises(ImportError, match="--extras ml"):
            SAM3Processor()

    def test_without_a_gpu_it_raises(self, monkeypatch):
        install(monkeypatch, Sam3(cuda=False))
        with pytest.raises(RuntimeError, match="CUDA"):
            SAM3Processor()

    def test_the_checkpoint_reaches_the_model(self, sam3):
        SAM3Processor("weights.pt")
        SAM3Processor()
        assert sam3.built == ["weights.pt", "found.pt"]

    def test_it_finds_what_the_text_describes(self, sam3):
        described = []
        made = processor(min_confidence=0.5)
        made.set_description_generator(Describer(described))

        scene = made.process(SCREEN, "a control")

        assert sam3.prompts == ["a control"]
        assert boxes(scene) == [(5, 6, 40, 20), (50, 30, 8, 9)]
        # What is read and described is what the object reports
        assert described == [(5, 6, 40, 20), (50, 30, 8, 9)]
        assert [obj.confidence for obj in scene.objects] == pytest.approx([0.9, 0.6])

    @pytest.mark.parametrize(("minimum", "count"), [(0.7, 1), (0.1, 3)])
    def test_the_minimum_confidence_is_the_callers(self, sam3, minimum, count):
        # The package itself leaves out what scores below 0.5
        sam3.by_text.append((ICON > 0, (50, 30, 58, 39), 0.2))
        scene = processor(min_confidence=minimum).process(SCREEN, "a control")
        assert len(scene.objects) == count

    def test_a_text_that_finds_nothing(self, sam3):
        sam3.by_text = [(np.zeros((40, 60), dtype=bool), (1, 1, 2, 2), 0.9)]
        assert processor().process(SCREEN, "a control").objects == []
        sam3.by_text = []
        assert processor().process(SCREEN, "a control").objects == []

    def test_without_a_text_it_finds_every_segment_once(self, sam3):
        described = []
        made = processor(min_confidence=0.5)
        made.set_description_generator(Describer(described))

        scene = made.process(SCREEN)

        assert boxes(scene) == [(5, 6, 40, 20), (50, 30, 8, 9)]
        assert described == [(5, 6, 40, 20), (50, 30, 8, 9)]
        first = scene.objects[0]
        assert first.confidence == pytest.approx(0.8)
        assert first.attributes["area"] == 800
        assert first.attributes["stability_score"] == 1.0

    def test_a_weak_first_hit_does_not_hide_the_segment(self, sam3):
        sam3.at_point = lambda _x, _y: [(BUTTON, 0.4 if len(sam3.points) == 1 else 0.95)]
        [found] = processor(min_confidence=0.5).process(SCREEN).objects
        assert found.confidence == pytest.approx(0.95)

    @pytest.mark.parametrize("maximum", [1, 2])
    def test_a_full_scene_asks_for_no_more_points(self, sam3, maximum):
        every_point_another = {}

        def at_point(x, y):
            rank = every_point_another.setdefault((x, y), len(every_point_another))
            return [(rectangle(rank * 10, 0, 8, 8), 0.9)]

        sam3.at_point = at_point
        scene = processor(max_objects=maximum).process(SCREEN)
        assert len(scene.objects) == len(sam3.points) == maximum

    @pytest.mark.parametrize("value", [0.0, 0.7])
    def test_an_image_of_one_value(self, sam3, value):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            processor().process(np.full((40, 60, 3), value))
        [image] = sam3.images
        assert not image.any()

    def test_an_image_of_fractions_is_scaled(self, sam3):
        pixels = np.zeros((40, 60, 3))
        pixels[6:26, 5:45] = 0.5
        assert processor().process(pixels).objects
        assert set(sam3.images[0].flat) == {0, 255}

    def test_the_points_cover_a_small_image(self, sam3):
        asked = set()
        sam3.at_point = lambda x, y: asked.add((x, y)) or [
            (np.full((20, 20), -5.0), 0.2)
        ]
        processor().process(np.zeros((20, 20, 3), dtype=np.uint8))
        assert asked == {(x, y) for x in range(20) for y in range(20)}

    def test_a_failure_of_the_model_is_not_an_empty_scene(self, sam3):
        sam3.at_point = out_of_memory
        with pytest.raises(RuntimeError, match="out of memory"):
            processor().process(SCREEN)


class Describer:
    def __init__(self, seen):
        self.seen = seen

    def generate(self, _image, mask=None, bbox=None):
        self.seen.append(bbox)
        return "a control"


def out_of_memory(_x, _y):
    raise RuntimeError("out of memory")


class TestSegmenter:
    @pytest.fixture
    def segmenter(self, monkeypatch, sam3):
        monkeypatch.setattr(segmenter_module, "sam3_installed", lambda: True)
        monkeypatch.setattr(segmenter_module, "find_checkpoint", lambda: "sam3.pt")
        made = SAM3Segmenter(
            SAM3Config(
                min_mask_region_area=10,
                points_per_side=4,
                pred_iou_thresh=0.7,
                stability_score_thresh=0.4,
            )
        )
        assert made.is_available
        return made

    def test_it_loads_the_weights_it_found(self, segmenter, sam3):
        assert sam3.built == ["sam3.pt"]

    def test_it_finds_every_segment_once(self, segmenter, sam3):
        wavering = BUTTON.copy()
        wavering[6:16, 5:45] = 0.5
        sam3.at_point = lambda _x, _y: [(wavering, 0.8)]

        [found], overlay = segmenter.segment(SCREEN, "screen")

        box = found.bbox
        assert (box.x, box.y, box.width, box.height) == (5, 6, 40, 20)
        assert found.mask_area == 800
        assert found.predicted_iou == pytest.approx(0.8)
        # Half of the mask is gone at the stricter threshold
        assert found.stability_score == pytest.approx(0.5)
        assert overlay[10, 10].any() and not overlay[35, 2].any()

    @pytest.mark.parametrize(
        ("inside", "score"), [(10.0, 0.6), (0.5, 0.8)], ids=["score", "stability"]
    )
    def test_a_weak_mask_is_left_out_but_not_remembered(
        self, segmenter, sam3, inside, score
    ):
        weak = rectangle(5, 6, 40, 20, inside=inside)
        sam3.at_point = lambda _x, _y: [(weak, score)]
        assert segmenter.segment(SCREEN, "screen")[0] == []

        sam3.points.clear()
        sam3.at_point = lambda _x, _y: [
            (weak, score) if len(sam3.points) == 1 else (BUTTON, 0.8)
        ]
        [found], _overlay = segmenter.segment(SCREEN, "screen")
        assert found.predicted_iou == pytest.approx(0.8)
        assert found.stability_score == 1.0

    def test_a_failure_is_not_an_empty_result(self, segmenter, sam3):
        sam3.at_point = out_of_memory
        with pytest.raises(RuntimeError, match="out of memory"):
            segmenter.segment(SCREEN, "screen")

    @pytest.mark.parametrize(
        ("installed", "checkpoint", "reason"),
        [
            (False, "sam3.pt", "SAM3 is not installed"),
            (True, None, "No sam3.pt from facebook/sam3 found"),
            (True, "sam3.pt", "SAM3 did not load"),
        ],
    )
    def test_it_says_why_it_uses_the_original_sam(
        self, monkeypatch, absent, caplog, installed, checkpoint, reason
    ):
        monkeypatch.setattr(segmenter_module, "sam3_installed", lambda: installed)
        monkeypatch.setattr(segmenter_module, "find_checkpoint", lambda: checkpoint)
        tried = []
        monkeypatch.setattr(
            SAM3Segmenter,
            "_try_load_sam_original",
            lambda _self: tried.append(1) or False,
        )
        with caplog.at_level(logging.WARNING):
            assert not SAM3Segmenter().is_available
        assert tried and reason in caplog.text


class TestVectorizer:
    @pytest.fixture
    def warnings(self, monkeypatch):
        given = []
        monkeypatch.setattr(
            segment_vectorizer.logger,
            "warning",
            lambda event, **about: given.append((event, about)),
        )
        return given

    def test_it_warns_once_that_it_uses_contours(self, absent, warnings):
        vectorizer = SegmentVectorizer()
        assert vectorizer.sam3_processor is None
        assert vectorizer.sam3_processor is None
        [(event, about)] = warnings
        assert event == "sam3_not_loaded_using_contours"
        assert "sam3 package" in about["error"]

    def test_it_does_not_download_the_weights(self, monkeypatch, sam3, warnings):
        monkeypatch.setattr(segment_vectorizer, "find_checkpoint", lambda: None)
        assert SegmentVectorizer().sam3_processor is None
        assert sam3.built == []
        assert "No sam3.pt from facebook/sam3" in warnings[0][1]["error"]

    def test_it_says_what_the_segments_come_from(self, monkeypatch, sam3):
        monkeypatch.setattr(segment_vectorizer, "HAS_SAM3", True)
        assert SegmentVectorizer().uses_sam3
        assert sam3.built == ["found.pt"]
        # The packages can be there and SAM3 not run
        sam3.modules["torch"].cuda.is_available = lambda: False
        assert not SegmentVectorizer().uses_sam3

    def test_a_named_checkpoint_asks_for_sam3(self, absent):
        with pytest.raises(ImportError, match="sam3 package"):
            _ = SegmentVectorizer(sam3_checkpoint="weights.pt").sam3_processor


class TestInstalled:
    @pytest.fixture
    def packages(self, monkeypatch, tmp_path):
        for name in ("sam3", "torch"):
            monkeypatch.delitem(sys.modules, name, raising=False)
            (tmp_path / name).mkdir()
            (tmp_path / name / "__init__.py").write_text("raise RuntimeError\n")
        monkeypatch.setattr(sys, "path", [str(tmp_path)])
        return tmp_path

    def test_it_looks_without_importing(self, packages):
        assert _sam3.sam3_installed()

    def test_a_folder_with_the_name_is_not_the_package(self, packages):
        (packages / "sam3" / "__init__.py").unlink()
        assert not _sam3.sam3_installed()


def test_the_checkpoint_in_the_cache_is_found(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert _sam3.find_checkpoint() is None

    weights = tmp_path / ".cache" / "sam3" / "sam3.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()
    assert _sam3.find_checkpoint() == str(weights)


@pytest.mark.parametrize(
    ("cached", "found"),
    [
        ("/cache/snapshots/1/sam3.pt", "/cache/snapshots/1/sam3.pt"),
        (None, None),
        # What the library answers when it knows that the file does not exist
        (object(), None),
    ],
)
def test_the_checkpoint_that_hugging_face_downloaded_is_found(
    monkeypatch, tmp_path, cached, found
):
    def try_to_load_from_cache(repo_id, filename, cache_dir=None, revision=None):
        assert (repo_id, filename) == ("facebook/sam3", "sam3.pt")
        return cached

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    library = SimpleNamespace(try_to_load_from_cache=try_to_load_from_cache)
    monkeypatch.setitem(sys.modules, "huggingface_hub", library)
    assert _sam3.find_checkpoint() == found
