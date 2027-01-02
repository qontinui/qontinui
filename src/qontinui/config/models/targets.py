"""
Target configuration models for action targeting.

This module provides discriminated union models for different types of
targets that actions can operate on (images, regions, text, coordinates, etc.).
"""

from collections.abc import Iterator
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, BeforeValidator, Field, model_validator
from pydantic.alias_generators import to_camel
from qontinui_schemas.config.models.search import SearchOptions, TextSearchOptions
from qontinui_schemas.config.models.targets import (
    AccessibilityTarget as SchemaAccessibilityTarget,
)

from .geometry import ScreenCoordinates, ScreenRegion


class ImageTarget(BaseModel):
    """Image target configuration supporting multiple images with search strategies.

    Breaking change: Changed from single image_id to multiple image_ids.
    Use image_ids with a single-element list for single image targeting.
    """

    type: Literal["image"] = "image"
    image_ids: list[str] = Field(alias="imageIds", min_length=1)
    search_options: SearchOptions | None = Field(None, alias="searchOptions")

    model_config = {"populate_by_name": True}


class RegionTarget(BaseModel):
    """Region target configuration."""

    type: Literal["region"] = "region"
    region: ScreenRegion


class TextTarget(BaseModel):
    """Text target configuration."""

    type: Literal["text"] = "text"
    text: str
    search_options: SearchOptions | None = Field(None, alias="searchOptions")
    text_options: TextSearchOptions | None = Field(None, alias="textOptions")

    model_config = {"populate_by_name": True}


class CoordinatesTarget(BaseModel):
    """Coordinates target configuration."""

    type: Literal["coordinates"] = "coordinates"
    coordinates: ScreenCoordinates


class StateStringTarget(BaseModel):
    """State string target configuration."""

    type: Literal["stateString"] = "stateString"
    state_id: str = Field(alias="stateId")
    string_ids: list[str] = Field(alias="stringIds")
    use_all: bool | None = Field(None, alias="useAll")
    search_options: SearchOptions | None = Field(None, alias="searchOptions")

    model_config = {"populate_by_name": True}


class CurrentPositionTarget(BaseModel):
    """Current position target - clicks at current mouse position (pure action)."""

    type: Literal["currentPosition"] = "currentPosition"


class LastFindResultTarget(BaseModel):
    """Last find result target - uses location from most recent FIND action.

    This target type allows actions to reference the result of a previous FIND
    action without knowing the exact coordinates at configuration time.
    """

    type: Literal["lastFindResult"] = "lastFindResult"


class ResultIndexTarget(BaseModel):
    """Target specific match from last action result by index.

    This target type enables actions to reference a specific match from the
    ActionResult of a previous FIND action. The index determines which match
    to use from the matches list.

    Attributes:
        type: Literal type discriminator for this target type.
        index: Zero-based index into the matches list (0 = best/first match,
               1 = second best, etc.). Defaults to 0 if not specified.

    Example:
        To click on the second best match from a FIND action:
        {
            "type": "resultIndex",
            "index": 1
        }
    """

    type: Literal["resultIndex"] = "resultIndex"
    index: int = Field(default=0, alias="index")

    model_config = {"populate_by_name": True}


class AllResultsTarget(BaseModel):
    """Target all matches from last action result.

    This target type enables actions to operate on all matches from the
    ActionResult of a previous FIND action, in the order that they have there. CLICK
    clicks each match, and HIGHLIGHT draws a box around each. The other mouse actions
    use only the first match.

    Attributes:
        type: Literal type discriminator for this target type.

    Example:
        To click every match from a FIND action:
        {
            "type": "allResults"
        }
    """

    type: Literal["allResults"] = "allResults"


class ResultByImageTarget(BaseModel):
    """Target match from specific image ID in multi-image FIND result.

    This target type enables actions to reference the match that came from
    a specific image in a multi-image FIND action. When using the EACH search
    strategy with multiple images, each match is tagged with its source image.
    This target type allows selecting the match from a particular image.

    Attributes:
        type: Literal type discriminator for this target type.
        image_id: The image ID whose match should be targeted. This should
                  correspond to one of the image_ids used in the ImageTarget
                  of the previous FIND action.

    Example:
        To click on the match from the "corn" image in a multi-image FIND:
        {
            "type": "resultByImage",
            "imageId": "stateimage-corn"
        }

    Note:
        Requires that the previous FIND action used the EACH search strategy
        and that matches were tagged with source image IDs. If no match exists
        for the specified image_id, the action will fail.
    """

    type: Literal["resultByImage"] = "resultByImage"
    image_id: str = Field(alias="imageId")

    model_config = {"populate_by_name": True}


class StateRegionTarget(BaseModel):
    """Target a StateRegion by ID.

    This target type references a StateRegion defined on a state, preserving
    the monitor association. When executed, the action will use the region's
    configured monitors instead of a global default.

    Attributes:
        type: Literal type discriminator for this target type.
        region_id: The ID of the StateRegion to target.

    Example:
        {
            "type": "stateRegion",
            "regionId": "region-123"
        }
    """

    type: Literal["stateRegion"] = "stateRegion"
    region_id: str = Field(alias="regionId")

    model_config = {"populate_by_name": True}


class StateLocationTarget(BaseModel):
    """Target a StateLocation by ID.

    This target type references a StateLocation defined on a state, preserving
    the monitor association. When executed, the action will use the location's
    configured monitors instead of a global default.

    Attributes:
        type: Literal type discriminator for this target type.
        location_id: The ID of the StateLocation to target.

    Example:
        {
            "type": "stateLocation",
            "locationId": "location-456"
        }
    """

    type: Literal["stateLocation"] = "stateLocation"
    location_id: str = Field(alias="locationId")

    model_config = {"populate_by_name": True}


class StateImageTarget(BaseModel):
    """Target a StateImage by ID or by state reference.

    This target type references a StateImage for FIND operations, allowing
    navigation systems to verify state by finding images associated with
    the target state. The StateImage's configured monitors are used.

    Attributes:
        type: Literal type discriminator for this target type.
        state_id: The ID of the state containing the StateImages.
        image_ids: List of StateImage IDs to search for.
        state_name: Optional human-readable state name (for debugging).
        image_names: Optional list of human-readable image names.
        search_options: How to search, before what the StateImages are configured with.

    Example:
        {
            "type": "stateImage",
            "stateId": "state-123",
            "imageIds": ["stateimage-456"]
        }
    """

    type: Literal["stateImage"] = "stateImage"
    state_id: str = Field(default="", alias="stateId")
    image_ids: list[str] = Field(default_factory=list, alias="imageIds")
    state_name: str | None = Field(None, alias="stateName")
    image_names: list[str] | None = Field(None, alias="imageNames")
    search_options: SearchOptions | None = Field(None, alias="searchOptions")

    model_config = {"populate_by_name": True}

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_format(cls, data: Any) -> Any:
        """Normalize legacy StateImage target format to new format.

        Legacy format used:
        - type: "StateImage" (uppercase S)
        - imageId (singular, string)

        New format uses:
        - type: "stateImage" (lowercase s)
        - stateId (state reference)
        - imageIds (plural, list)
        """
        if isinstance(data, dict):
            data = data.copy()

            # Normalize type casing: "StateImage" -> "stateImage"
            if data.get("type") == "StateImage":
                data["type"] = "stateImage"

            # Convert singular imageId to plural imageIds list
            if "imageId" in data and "imageIds" not in data:
                image_id = data.pop("imageId")
                data["imageIds"] = [image_id]

            # If stateId is missing, use empty string (will be filled from context)
            if "stateId" not in data:
                data["stateId"] = ""

        return data


class AccessibilityTarget(SchemaAccessibilityTarget):
    """Target the elements an accessibility tree lists under a ref, role or name.

    Naming ``cdpHost``, ``cdpPort`` or ``cdpPageUrl`` looks in that browser; otherwise
    the HAL configuration decides which accessibility backend is read. ``cdpPageUrl`` is
    needed when several tabs are open. A target with a ``ref`` or with ``captureFirst``
    off must name the same browser and tab as the one whose tree it looks in.

    Attributes:
        search_options: How long to wait for the element, by timeout and
            polling, how many matches to keep, by maxMatches, and how many to
            click, by maxMatchesToActOn. The other options have no effect.
    """

    search_options: SearchOptions | None = Field(None, alias="searchOptions")

    model_config = {
        "populate_by_name": True,
        # The tab's address can hold a sign-in code
        "hide_input_in_errors": True,
        # The accessibility session tells actions apart by their target objects, so an
        # action does not share one that its caller uses again. This makes an instance of
        # a subclass a plain AccessibilityTarget
        "revalidate_instances": "always",
    }

    def __repr_args__(self) -> Iterator[tuple[str | None, Any]]:
        """Leave what can be a secret in the tab's address out of the logs."""
        from ...hal.implementations.accessibility.cdp_pages import shown, shows_no_secret

        for name, value in super().__repr_args__():
            if name == "cdp_page_url" and value is not None:
                value = shown(value) if shows_no_secret(value) else "…"
            yield name, value

    @model_validator(mode="after")
    def _require_selector(self) -> "AccessibilityTarget":
        roles = self.role if isinstance(self.role, list) else [self.role]
        if "" in (
            self.ref,
            self.name,
            self.name_contains,
            self.cdp_page_url,
            *roles,
        ):
            raise ValueError(
                "An accessibility target's ref, role, name, nameContains and "
                "cdpPageUrl must not be empty; leave out the ones that are not used"
            )
        selected = self.ref or self.role or self.name or self.name_contains
        if not selected and self.is_interactive is None:
            raise ValueError(
                "An accessibility target needs a ref, role, name, nameContains "
                "or isInteractive"
            )
        return self


_AnyTarget = (
    ImageTarget
    | RegionTarget
    | TextTarget
    | CoordinatesTarget
    | StateStringTarget
    | StateRegionTarget
    | StateLocationTarget
    | StateImageTarget
    | CurrentPositionTarget
    | LastFindResultTarget
    | ResultIndexTarget
    | AllResultsTarget
    | ResultByImageTarget
    | AccessibilityTarget
)

_BY_TYPE: dict[str, type[BaseModel]] = {
    model.model_fields["type"].default: model for model in get_args(_AnyTarget)
}
# What StateImageTarget also reads
_BY_TYPE["StateImage"] = StateImageTarget

_BY_KEYS: list[tuple[set[str], type[BaseModel]]] = [
    ({"region"}, RegionTarget),
    ({"coordinates"}, CoordinatesTarget),
    ({"stateId", "stringIds"}, StateStringTarget),
    ({"imageIds"}, StateImageTarget),
    ({"imageId"}, StateImageTarget),
    ({"text"}, TextTarget),
    ({"regionId"}, StateRegionTarget),
    ({"locationId"}, StateLocationTarget),
    ({"ref"}, AccessibilityTarget),
    ({"role"}, AccessibilityTarget),
    ({"name"}, AccessibilityTarget),
    ({"nameContains"}, AccessibilityTarget),
    ({"isInteractive"}, AccessibilityTarget),
    ({"stringIds"}, StateStringTarget),
    ({"stateId"}, StateImageTarget),
    ({"stateName"}, StateImageTarget),
    ({"imageNames"}, StateImageTarget),
    ({"index"}, ResultIndexTarget),
]
"""The model of a target without a type: that of the first row whose keys it has all."""


def read_target(target: Any) -> Any:
    """The target that a configuration describes, read with the one model that fits it.

    A union would try the other models when that one refuses the target, and some of them
    need no fields at all.

    Args:
        target: A dictionary. A target that has been read, and None, are returned as
            they are

    Raises:
        ValueError: If it is no dictionary, or if the type is unknown or there is none
            and no model has these keys
        ValidationError: If the model refuses the target
    """
    if target is None or isinstance(target, BaseModel):
        return target
    if not isinstance(target, dict):
        model = None
        problem = f"a target is an object with a type, not a {type(target).__name__}"
    elif "type" in target:
        given = target["type"]
        model = _BY_TYPE.get(given) if isinstance(given, str) else None
        problem = f"{given!r} is no type of a target"
    else:
        keys = {to_camel(str(key)) for key, value in target.items() if value is not None}
        model = next((model for needed, model in _BY_KEYS if needed <= keys), None)
        problem = "a target without a type has none of the keys that tell its type"
    if model is None:
        types = ", ".join(name for name in _BY_TYPE if name != "StateImage")
        raise ValueError(f"{problem}; the types are {types}")
    return model.model_validate(target)


TargetConfig = Annotated[_AnyTarget, BeforeValidator(read_target)]
"""Any target of an action."""
