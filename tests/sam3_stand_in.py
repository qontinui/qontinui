"""Stand-ins for torch and the ``sam3`` package, neither of which the tests install.

Names, signatures, defaults, shapes and types are those of
https://github.com/facebookresearch/sam3 at commit
8a0d491a3db545df8ef4a72893a01dbb5de8a33d.
"""

from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import numpy as np
from PIL import Image


class Tensor:
    """A tensor on the GPU, which only becomes an array when it is moved off it."""

    def __init__(self, values, bfloat16=False, on_gpu=True):
        self._values = np.asarray(values)
        self._bfloat16 = bfloat16
        self._on_gpu = on_gpu

    def detach(self):
        return self

    def float(self):
        return Tensor(self._values.astype(np.float32), False, self._on_gpu)

    def cpu(self):
        return Tensor(self._values, self._bfloat16, on_gpu=False)

    def numpy(self):
        if self._on_gpu:
            raise TypeError("can't convert cuda:0 device type tensor to numpy")
        if self._bfloat16:
            raise TypeError("Got unsupported ScalarType BFloat16")
        return self._values


class Sam3:
    """The packages, and what the model finds.

    ``by_text`` has (mask, corners, score) for each thing a text finds.
    ``at_point`` takes x and y and gives (logits, score) for each mask at a point.
    """

    def __init__(self, cuda=True):
        self.by_text = []
        self.at_point = lambda _x, _y: []
        self.built = []
        self.prompts = []
        self.points = []
        self.images = []
        self.modules = self._modules(cuda)

    def _modules(self, cuda):
        torch = ModuleType("torch")
        torch.cuda = SimpleNamespace(is_available=lambda: cuda)
        torch.bfloat16 = "bfloat16"
        torch.inference_mode = nullcontext
        torch.autocast = lambda device_type, dtype=None: nullcontext()
        builder = ModuleType("sam3.model_builder")
        builder.build_sam3_image_model = self._build
        processor = ModuleType("sam3.model.sam3_image_processor")
        processor.Sam3Processor = self._processor_class()
        return {
            "torch": torch,
            "sam3": ModuleType("sam3"),
            "sam3.model": ModuleType("sam3.model"),
            "sam3.model.sam3_image_processor": processor,
            "sam3.model_builder": builder,
        }

    def _build(
        self,
        bpe_path=None,
        device="cuda",
        eval_mode=True,
        checkpoint_path=None,
        load_from_HF=True,  # noqa: N803
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
    ):
        assert bpe_path is None, "the first argument is the vocabulary"
        self.built.append(checkpoint_path)
        return SimpleNamespace(
            predict_inst=self._predict_inst, interactive=enable_inst_interactivity
        )

    def _predict_inst(self, inference_state, **kwargs):
        # Only a model built for it has the features that points need
        assert "sam2_backbone_out" in inference_state["backbone_out"]
        return self._predict(**kwargs)

    def _predict(
        self,
        point_coords=None,
        point_labels=None,
        box=None,
        mask_input=None,
        multimask_output=True,
        return_logits=False,
        normalize_coords=True,
    ):
        assert point_coords.shape == (1, 2) and point_labels.tolist() == [1]
        self.points.append(tuple(point_coords[0].tolist()))
        found = self.at_point(*point_coords[0].tolist())
        logits = np.array([logits for logits, _ in found], dtype=np.float32)
        scores = np.array([score for _, score in found], dtype=np.float32)
        masks = logits if return_logits else (logits > 0).astype(np.float32)
        return masks, scores, np.zeros((len(found), 288, 288), dtype=np.float32)

    def _processor_class(self):
        package = self

        class Sam3Processor:
            def __init__(
                self, model, resolution=1008, device="cuda", confidence_threshold=0.5
            ):
                self.model = model
                self.confidence_threshold = confidence_threshold

            def set_image(self, image, state=None):
                assert isinstance(image, Image.Image), "arrays are read as C x H x W"
                package.images.append(np.asarray(image))
                state = {} if state is None else state
                state["original_width"], state["original_height"] = image.size
                state["backbone_out"] = (
                    {"sam2_backbone_out": {}} if self.model.interactive else {}
                )
                return state

            def set_confidence_threshold(self, threshold, state=None):
                self.confidence_threshold = threshold
                return state

            def set_text_prompt(self, prompt, state):
                package.prompts.append(prompt)
                size = state["original_height"], state["original_width"]
                found = [
                    one for one in package.by_text if one[2] > self.confidence_threshold
                ]
                masks = np.array([mask for mask, _, _ in found], dtype=bool)
                boxes = np.array([corners for _, corners, _ in found], dtype=float)
                state["masks"] = Tensor(masks.reshape(len(found), 1, *size))
                state["boxes"] = Tensor(boxes.reshape(len(found), 4), bfloat16=True)
                state["scores"] = Tensor([one[2] for one in found], bfloat16=True)
                return state

        return Sam3Processor


def rectangle(x, y, width, height, inside=10.0, size=(40, 60)):
    """Logits of a mask that is one rectangle."""
    logits = np.full(size, -10.0, dtype=np.float32)
    logits[y : y + height, x : x + width] = inside
    return logits
