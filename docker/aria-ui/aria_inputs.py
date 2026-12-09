# Image preprocessing for the Aria-UI backend, ported from Aria-UI/Aria-UI-base's own
# vision_processor.py and processing_aria.py at revision 3de27f50607b45cb7a2534bcd85adeba96df83a0.
#
# Copyright 2024 Rhymes AI. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing permissions and limitations under the
# License.
"""Build the model inputs the deployed Aria-UI backend has always fed its model.

transformers' native AriaImageProcessor splits a large image differently from the Hub processor
(an aspect-keeping resize with centred padding, and no whole-image crop), so it does not reproduce
the inputs Aria-UI-base was served with. This module keeps the Hub processor's split, as the
deployed ``processor(text=..., images=...)`` call ran it (``split_image=True``, 980 px crops, a
336 px floor), and runs no Hub code: it is plain PIL and torchvision (imported where used, so
the split rule needs PIL alone).

The native model expands every image token itself, so ``encode`` writes one ``<|img|>`` per query
(256 per 980 px crop) where the Hub processor wrote one per crop and let its model expand it.
"""

from __future__ import annotations

import re

from PIL import Image, ImageOps

MAX_IMAGE_SIZE = 980
MIN_IMAGE_SIZE = 336
IMAGE_MEAN = (0.5, 0.5, 0.5)
IMAGE_STD = (0.5, 0.5, 0.5)
IMAGE_TOKEN = "<|img|>"
# Queries per 980 px crop: the projector maps 4900 patches to 256 queries (config.json
# projector_patch_to_query_dict).
TOKENS_PER_CROP = 256

SPLIT_RATIOS = [
    [1, 2], [1, 3], [1, 4], [1, 5], [1, 6], [1, 7], [1, 8],
    [2, 4], [2, 3], [2, 2], [2, 1], [3, 1], [3, 2], [4, 1], [4, 2],
    [5, 1], [6, 1], [7, 1], [8, 1], [3, 3], [3, 4], [4, 3],
]  # fmt: skip

def _select_best_ratio(width: int, height: int, patch_size: int) -> tuple[int, int]:
    """The grid (columns, rows) whose aspect ratio is nearest the image's; ties go to the later
    ratio when the image is large enough to fill half of it."""
    aspect = width / height
    best_diff = float("inf")
    best = (1, 1)
    area = width * height
    for rw, rh in SPLIT_RATIOS:
        diff = abs(aspect - rw / rh)
        if diff < best_diff:
            best_diff = diff
            best = (rw, rh)
        elif diff == best_diff and area > 0.5 * patch_size * patch_size * rw * rh:
            best = (rw, rh)
    return best


def split_image(image: Image.Image, patch_size: int = MAX_IMAGE_SIZE) -> list[Image.Image]:
    """The whole image first, then each cell of the image stretched onto the chosen grid. A 1x1
    grid gives the whole image alone."""
    cols, rows = _select_best_ratio(image.width, image.height, patch_size)
    resized = image.resize((patch_size * cols, patch_size * rows))
    crops = [
        resized.crop(
            (
                (i % cols) * patch_size,
                (i // cols) * patch_size,
                (i % cols + 1) * patch_size,
                (i // cols + 1) * patch_size,
            )
        )
        for i in range(cols * rows)
    ]
    return crops if len(crops) == 1 else [image, *crops]


def _resize_and_pad(img: Image.Image):
    """Fit the longer side to 980 px (the shorter one no smaller than 336), pad right and bottom
    with black, and mark the real pixels (a bool tensor [980, 980])."""
    import torch

    img = img.convert("RGB")
    scale = MAX_IMAGE_SIZE / max(img.size)
    w, h = img.size
    if w >= h:
        new_size = (MAX_IMAGE_SIZE, max(int(h * scale), MIN_IMAGE_SIZE))
    else:
        new_size = (max(int(w * scale), MIN_IMAGE_SIZE), MAX_IMAGE_SIZE)
    resized = img.resize(new_size, resample=Image.Resampling.BICUBIC)
    padded = ImageOps.expand(
        resized, (0, 0, MAX_IMAGE_SIZE - new_size[0], MAX_IMAGE_SIZE - new_size[1]), fill=0
    )
    mask = torch.zeros(MAX_IMAGE_SIZE, MAX_IMAGE_SIZE, dtype=torch.bool)
    mask[: new_size[1], : new_size[0]] = True
    return padded, mask


def preprocess_images(images: list[Image.Image]) -> dict:
    """pixel_values [crops, 3, 980, 980], pixel_mask [crops, 980, 980] and crops per image."""
    import torch
    from torchvision import transforms

    to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGE_MEAN, IMAGE_STD)])
    pixel_values, pixel_masks, num_crops = [], [], []
    for image in images:
        crops = split_image(image)
        num_crops.append(len(crops))
        for crop in crops:
            padded, mask = _resize_and_pad(crop)
            pixel_values.append(to_tensor(padded))
            pixel_masks.append(mask)
    return {
        "pixel_values": torch.stack(pixel_values),
        "pixel_mask": torch.stack(pixel_masks),
        "num_crops": num_crops,
    }


def expand_image_tokens(prompt: str, num_crops: list[int]) -> str:
    """Replace the i-th ``<|img|>`` with one per query of the i-th image's crops."""
    if prompt.count(IMAGE_TOKEN) != len(num_crops):
        raise ValueError(f"{prompt.count(IMAGE_TOKEN)} image tokens for {len(num_crops)} images")
    counts = iter(num_crops)
    return re.sub(re.escape(IMAGE_TOKEN), lambda _: IMAGE_TOKEN * (next(counts) * TOKENS_PER_CROP), prompt)


def encode(tokenizer, prompt: str, images: list[Image.Image] | None) -> dict:
    """Tokenize ``prompt`` (one ``<|img|>`` per image, as the chat template writes it) with each
    image's crops expanded to their query tokens, and attach the image tensors."""
    if not images:
        return dict(tokenizer(prompt, return_tensors="pt"))
    vision = preprocess_images(images)
    text = expand_image_tokens(prompt, vision.pop("num_crops"))
    return {**tokenizer(text, return_tensors="pt"), **vision}
