"""Match image operations.

Provides image manipulation and extraction utilities for Match objects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .match import Match


class MatchImageOps:
    """Provides image operations for Match objects."""

    @staticmethod
    def get_mat(match: Match) -> np.ndarray[Any, Any] | None:
        """Get the image as BGR NumPy array.

        Args:
            match: Match object

        Returns:
            BGR array or None
        """
        return match.image.get_mat_bgr() if match.image else None

    @staticmethod
    def set_image_from_scene(match: Match) -> None:
        """Set the image to the part of the scene that the match covers.

        Without an image of the scene, or if the match is not on it, the image
        stays as it is.

        Args:
            match: Match object to update
        """
        from ...find.search_frame import crop_to_region
        from ..element.image import Image

        scene, region = match.metadata.scene, match.get_region()
        if scene is None or not scene.has_pattern() or region is None:
            return

        crop = crop_to_region(scene.pattern.pixel_data, region)
        if crop is not None:
            match.image = Image.from_numpy(crop[0], name=match.name or None)
