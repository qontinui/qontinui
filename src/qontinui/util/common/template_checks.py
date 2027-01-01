"""Checks for template matching inputs that yield matches which are not there.

Shared by the code paths that look for a caller's image on the screen.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


def is_unscorable(template: np.ndarray, method: int = cv2.TM_CCOEFF_NORMED) -> bool:
    """Whether the method scores this unmasked template 1.0 wherever it looks.

    The TM_CCOEFF methods subtract each channel's mean. A template that holds one
    value per channel is all zeros after that, and OpenCV then reports a perfect
    normalized score at every position, whatever the screen shows.
    """
    if method not in (cv2.TM_CCOEFF, cv2.TM_CCOEFF_NORMED):
        return False
    pixels = template.reshape(-1, template.shape[2] if template.ndim == 3 else 1)
    return bool(np.all(pixels.min(axis=0) == pixels.max(axis=0)))


def flat_similarity(
    region: np.ndarray, template: np.ndarray, tolerance: int = 10
) -> float:
    """How alike two images are when either is a single colour.

    Correlation cannot score such a pair. The answer does not depend on which
    of the two is passed first.

    The share of pixels with the same colour, or 0.0 when more than one in a
    hundred differ: a mostly empty element with a label is not a blank one.
    Images of different sizes score 0.0.
    """
    if region.shape != template.shape:
        return 0.0
    close = cv2.absdiff(region, template) <= tolerance
    if close.ndim == 3:
        close = np.all(close, axis=-1)
    share = float(close.mean())
    return share if share >= 0.99 else 0.0


def unmatchable_reason(
    search_img: np.ndarray,
    template: np.ndarray,
    method: int = cv2.TM_CCOEFF_NORMED,
) -> str | None:
    """Why this unmasked template cannot be looked for, or None if it can.

    A template larger than the search area is refused because OpenCV swaps the
    two when it is larger in both directions, and reports the screen as found
    inside the template.
    """
    if (
        template.shape[0] > search_img.shape[0]
        or template.shape[1] > search_img.shape[1]
    ):
        return "it is larger than the search area"
    if is_unscorable(template, method):
        return "it is a single colour"
    return None


def active_mask(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray | None:
    """The mask of an image as 0 to 255, or None if it hides nothing.

    Args:
        image: The image, whose alpha channel counts if the mask hides nothing
        mask: Mask of the image, as 0.0 to 1.0 or as integers
    """
    # A mask of all ones can make the normalized methods return NaN
    if mask is not None and not (np.all(mask == 1.0) or np.all(mask == 255)):
        if mask.dtype in (np.float32, np.float64):
            return (mask * 255).astype(np.uint8)
        return mask.astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 4 and not np.all(image[:, :, 3] == 255):
        return image[:, :, 3].copy()
    return None


def mask_of_file(path: str | Path, image: np.ndarray) -> np.ndarray | None:
    """The transparency of an image file as 0 to 255, or None if it hides nothing.

    cv2.imread leaves it out. Like that function, this turns a photo upright.

    Args:
        path: The file
        image: What cv2.imread returned for it. It does not turn every format, and a mask
            of another shape is not used.
    """
    try:
        with Image.open(path) as file:
            if not file.has_transparency_data:
                return None
            mask = active_mask(np.asarray(ImageOps.exif_transpose(file).convert("RGBA")))
    except UnidentifiedImageError:  # a format that only OpenCV reads
        return None
    return mask if mask is not None and mask.shape == image.shape[:2] else None
