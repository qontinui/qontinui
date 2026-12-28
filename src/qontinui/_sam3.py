"""SAM3 behind one small interface: the only place that calls the ``sam3`` package.

The package needs a CUDA GPU, torch and Linux: it imports ``triton``, which torch
brings on Linux only. So it is imported when a model is loaded, never when this module
is. The API used here is that of the commit in INSTALL_PACKAGE. PyPI has a ``sam3``
that names the same homepage; whether its API is the same has not been checked.
"""

import importlib.util
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from ._ml_deps import require_torch

REPOSITORY = "facebook/sam3"
CHECKPOINT = "sam3.pt"

INSTALL_PACKAGE = (
    "pip install --no-deps git+https://github.com/facebookresearch/sam3.git"
    "@8a0d491a3db545df8ef4a72893a01dbb5de8a33d"
)
"""Without its requirements: the package asks for numpy<2, and qontinui needs numpy 2."""

INSTALL_REQUIREMENTS = (
    'pip install "timm>=1.0.17" tqdm ftfy==6.1.1 regex "iopath>=0.1.10" '
    'typing_extensions huggingface_hub einops pycocotools psutil "setuptools<82"'
)
"""Its other requirements, and what it imports without asking for it, but ``triton``."""

Box = tuple[int, int, int, int]
"""x, y, width, height in pixels."""


@dataclass(frozen=True)
class Sam3Segment:
    """One segment of an image."""

    mask: np.ndarray[Any, Any]
    """Boolean mask as large as the image."""

    box: Box

    score: float
    """The model's own estimate, 0 to 1: of the match with a text, or of the mask."""


@dataclass(frozen=True)
class Sam3PointSegment(Sam3Segment):
    """The segment at a point."""

    stability: float
    """Overlap of the masks at a stricter and a looser threshold, as SAM defines it."""


def sam3_installed() -> bool:
    """Whether the packages are there. The model may still fail to load."""
    try:
        specs = [importlib.util.find_spec(name) for name in ("sam3", "torch")]
    except ImportError:
        return False
    # A folder that merely has the name, such as a clone of the repository, has no origin
    return all(spec is not None and spec.origin for spec in specs)


def find_checkpoint() -> str | None:
    """The model weights on this computer, or None. Downloads nothing."""
    for path in (f"checkpoints/{CHECKPOINT}", f"~/.cache/sam3/{CHECKPOINT}"):
        path = os.path.normpath(os.path.expanduser(path))
        if os.path.exists(path):
            return path
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    cached = try_to_load_from_cache(REPOSITORY, CHECKPOINT)
    return cached if isinstance(cached, str) else None


def mask_box(mask: np.ndarray[Any, Any]) -> Box | None:
    """The smallest box around the set pixels, or None for an empty mask."""
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return None
    x, y = int(columns[0]), int(rows[0])
    return x, y, int(columns[-1]) - x + 1, int(rows[-1]) - y + 1


def grid_points(width: int, height: int, per_side: int) -> Iterator[tuple[int, int]]:
    """The middles of per_side x per_side equal cells, column by column."""
    for i in range(per_side):
        for j in range(per_side):
            yield (
                int((i + 0.5) * width / per_side),
                int((j + 0.5) * height / per_side),
            )


class Sam3Model:
    """A loaded SAM3 image model. Set an image, then segment by text or by point."""

    def __init__(self, checkpoint_path: str | None = None) -> None:
        """Load the model.

        Args:
            checkpoint_path: The weights. Without them the package downloads them from
                the Hugging Face repository facebook/sam3, which needs an approved login.

        Raises:
            ImportError: If torch or the sam3 package cannot be imported
            RuntimeError: If there is no CUDA GPU
        """
        self._torch: Any = require_torch("SAM3")
        try:
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
        except ImportError as e:
            raise ImportError(
                f"SAM3 requires the sam3 package, which could not be imported ({e}). "
                f"It runs on Linux only. Install it with: {INSTALL_PACKAGE} and then: {INSTALL_REQUIREMENTS} "
                "(this keeps numpy 2, with which the package has not been tried)"
            ) from e
        # The package puts tensors on the GPU while it builds, whatever the device is
        if not self._torch.cuda.is_available():
            raise RuntimeError("SAM3 requires a CUDA GPU, and torch finds none")

        # Points need the interactive part of the model; text works with it as well
        self._model = build_sam3_image_model(
            checkpoint_path=checkpoint_path,
            device="cuda",
            enable_inst_interactivity=True,
        )
        self._processor = Sam3Processor(self._model, device="cuda")
        self._state: dict[str, Any] | None = None

    def set_image(self, image: Image.Image) -> None:
        """Choose the image that the next calls segment."""
        with self._inference():
            # As PIL: of an array the package takes the last two axes for the size
            self._state = self._processor.set_image(image.convert("RGB"))

    def segment_text(self, prompt: str, min_score: float) -> list[Sam3Segment]:
        """Everything in the image that the text describes, scored above min_score."""
        state = self._image_state()
        with self._inference():
            self._processor.set_confidence_threshold(min_score)
            found = self._processor.set_text_prompt(prompt=prompt, state=state)
        # masks is N x 1 x height x width. The boxes the model gives as well are its own
        # estimate and can differ from the mask, which is what the segment is.
        segments = []
        for (mask,), score in zip(
            found["masks"].detach().cpu().numpy(), _floats(found["scores"]), strict=True
        ):
            box = mask_box(mask)
            if box is not None:
                segments.append(Sam3Segment(mask, box, float(score)))
        return segments

    def segment_point(self, x: int, y: int) -> Sam3PointSegment | None:
        """The best segment at a pixel, or None if the model marks nothing there."""
        state = self._image_state()
        with self._inference():
            # One point can mean a part or the whole, so ask for several masks
            logits, scores, _ = self._model.predict_inst(
                state,
                point_coords=np.array([[x, y]]),
                point_labels=np.array([1]),
                multimask_output=True,
                return_logits=True,
            )
        best = int(np.argmax(scores))
        mask = logits[best] > 0
        box = mask_box(mask)
        if box is None:
            return None
        stability = (logits[best] > 1).sum() / (logits[best] > -1).sum()
        return Sam3PointSegment(mask, box, float(scores[best]), float(stability))

    def _image_state(self) -> dict[str, Any]:
        if self._state is None:
            raise RuntimeError("Set an image before segmenting")
        return self._state

    @contextmanager
    def _inference(self) -> Iterator[None]:
        """The modes the model runs in: parts of it always compute in bfloat16."""
        with (
            self._torch.inference_mode(),
            self._torch.autocast("cuda", dtype=self._torch.bfloat16),
        ):
            yield


def _floats(tensor: Any) -> np.ndarray[Any, Any]:
    """numpy has no bfloat16, which the model may answer in."""
    values: np.ndarray[Any, Any] = tensor.detach().float().cpu().numpy()
    return values
