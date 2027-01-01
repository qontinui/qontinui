"""
Execution control models for action behavior.

This module provides models for controlling how actions are executed,
including timing, repetition, retries, and error handling.
"""

from typing import Literal

from pydantic import BaseModel, Field

from .logging import LoggingOptions


class RepetitionOptions(BaseModel):
    """Repetition configuration for actions."""

    count: int | None = None
    pause_between: int | None = Field(None, alias="pauseBetween")
    stop_on_success: bool | None = Field(None, alias="stopOnSuccess")
    stop_on_failure: bool | None = Field(None, alias="stopOnFailure")

    model_config = {"populate_by_name": True}


class BaseActionSettings(BaseModel):
    """Base settings that apply to all actions."""

    pause_before_begin: int | None = Field(None, alias="pauseBeforeBegin")
    pause_after_end: int | None = Field(None, alias="pauseAfterEnd")
    illustrate: Literal["YES", "NO", "USE_GLOBAL"] | None = None
    logging_options: LoggingOptions | None = Field(None, alias="loggingOptions")

    model_config = {"populate_by_name": True}


class ExecutionSettings(BaseModel):
    """Execution control settings of one action.

    Attributes:
        timeout: For how many milliseconds the action may wait for something and be
            tried again; 0 is no limit. An attempt that is under way goes on after it,
            and an action that succeeded does not fail because of it. The actions
            inside the action have this limit too.
        continue_on_error: Whether the run goes on after this action failed. It
            wins over the failure strategy of the configuration; error connections
            of the action win over both. The action has failed either way.
    """

    timeout: int | None = Field(None, ge=0)
    retry_count: int | None = Field(None, alias="retryCount")
    repetition: RepetitionOptions | None = None
    continue_on_error: bool | None = Field(None, alias="continueOnError")

    model_config = {"populate_by_name": True}
