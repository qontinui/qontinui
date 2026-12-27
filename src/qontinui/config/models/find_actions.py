"""
Find and detection action configuration models.

This module provides configuration models for actions that locate elements
on screen, including finding, waiting, and checking existence/disappearance.
"""

from typing import Any, Literal, Self

from pydantic import BaseModel, Field, ValidationError, model_validator

from .search import SearchOptions
from .targets import TargetConfig


def _completed(options: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """Add what the options do not say, also within groups such as "pattern"."""
    completed = defaults | options
    for name, group in options.items():
        if isinstance(group, dict) and name in defaults:
            completed[name] = _completed(group, defaults[name])
    return completed


class FindActionConfig(BaseModel):
    """FIND action configuration."""

    target: TargetConfig
    search_options: SearchOptions | None = Field(None, alias="searchOptions")
    """For a target that has options, what it does not say itself."""

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def _complete_target(self) -> Self:
        if self.search_options and "search_options" in type(self.target).model_fields:
            options = self.search_options.model_dump(exclude_none=True)
            if own := getattr(self.target, "search_options", None):
                options = _completed(own.model_dump(exclude_none=True), options)
            try:
                completed = SearchOptions.model_validate(options)
            except ValidationError as e:
                # Both are valid, but not together
                reasons = "; ".join(str(problem["msg"]) for problem in e.errors())
                raise ValueError(f"searchOptions beside the target: {reasons}") from e
            self.target = self.target.model_copy(
                update={"search_options": completed}
            )
        return self


class FindStateImageActionConfig(BaseModel):
    """FIND_STATE_IMAGE action configuration.

    Breaking change: Changed from single image_id to multiple image_ids.
    Use image_ids with a single-element list for single image targeting.
    """

    state_id: str = Field(alias="stateId")
    image_ids: list[str] = Field(alias="imageIds", min_length=1)
    search_options: SearchOptions | None = Field(None, alias="searchOptions")

    model_config = {"populate_by_name": True}


class FindStateActionConfig(BaseModel):
    """FIND_STATE action configuration.

    Checks which states are currently active on screen by searching for
    images associated with each state. Performs a single FIND ALL operation
    on all images from selected states, then maps found images back to
    their owning states.

    Returns a list of state IDs that have at least one visible image.
    This is useful for detecting current application state before navigation.
    """

    state_ids: list[str] = Field(alias="stateIds", min_length=1)
    """List of state IDs to check for visibility"""

    search_options: SearchOptions | None = Field(None, alias="searchOptions")
    """Optional search options for image matching"""

    output_variable: str | None = Field(None, alias="outputVariable")
    """Variable name to store the array of active state IDs"""

    model_config = {"populate_by_name": True}


class VanishActionConfig(BaseModel):
    """VANISH action configuration."""

    target: TargetConfig
    max_wait_time: int | None = Field(None, alias="maxWaitTime", ge=0)
    """In milliseconds; 0 is a single look."""
    poll_interval: int | None = Field(None, alias="pollInterval", ge=1)

    model_config = {"populate_by_name": True}


class WaitCondition(BaseModel):
    """Condition for WAIT action."""

    type: Literal["javascript", "variable"]
    expression: str


class ExistsActionConfig(BaseModel):
    """EXISTS action configuration.

    Checks if a target exists on screen without waiting.
    Returns boolean result that can be stored in a variable.
    """

    target: TargetConfig
    search_options: SearchOptions | None = Field(None, alias="searchOptions")
    output_variable: str | None = Field(None, alias="outputVariable")

    model_config = {"populate_by_name": True}


class WaitActionConfig(BaseModel):
    """WAIT action configuration."""

    wait_for: Literal["time", "target", "state", "condition"] = Field(
        default="time", alias="waitFor"
    )
    duration: int | None = None
    target: TargetConfig | None = None
    state_id: str | None = Field(None, alias="stateId")
    condition: WaitCondition | None = None
    check_interval: int | None = Field(None, alias="checkInterval")
    max_wait_time: int | None = Field(None, alias="maxWaitTime")
    log_progress: bool | None = Field(None, alias="logProgress")

    model_config = {"populate_by_name": True}
