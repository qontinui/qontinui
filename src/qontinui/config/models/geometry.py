"""Places on the screen that an action names itself."""

from typing import Annotated

from pydantic import AfterValidator
from qontinui_schemas.config.models.geometry import (
    Coordinates,
    CoordinateSystem,
    Region,
)


def _refuse_other_systems[Place: Coordinates | Region](place: Place) -> Place:
    """Such places are used as screen coordinates, whatever system they name."""
    if place.effective_system != CoordinateSystem.SCREEN or (
        place.monitor_index is not None
    ):
        raise ValueError(
            "only screen coordinates are supported here, not the system "
            f"'{place.effective_system.value}' or a monitorIndex"
        )
    return place


ScreenCoordinates = Annotated[Coordinates, AfterValidator(_refuse_other_systems)]
ScreenRegion = Annotated[Region, AfterValidator(_refuse_other_systems)]
