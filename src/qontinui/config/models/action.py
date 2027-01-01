"""
Core action model and configuration mapping.

This module provides the main Action model that wraps all action types,
along with utilities for type-safe configuration access.
"""

from collections.abc import Mapping
from typing import Any, Self

from pydantic import BaseModel, ValidationError, model_validator

from .code_actions import CodeBlockActionConfig, CustomFunctionActionConfig
from .control_flow import (
    BreakActionConfig,
    ContinueActionConfig,
    IfActionConfig,
    LoopActionConfig,
    SwitchActionConfig,
    TryCatchActionConfig,
)
from .data_operations import (
    FilterActionConfig,
    GetVariableActionConfig,
    MapActionConfig,
    MathOperationActionConfig,
    ReduceActionConfig,
    SetVariableActionConfig,
    SortActionConfig,
    StringOperationActionConfig,
)
from .execution import BaseActionSettings, ExecutionSettings
from .expectations import ActionExpectations
from .find_actions import (
    ExistsActionConfig,
    FindActionConfig,
    FindStateActionConfig,
    FindStateImageActionConfig,
    VanishActionConfig,
    WaitActionConfig,
)
from .keyboard_actions import (
    HotkeyActionConfig,
    KeyDownActionConfig,
    KeyPressActionConfig,
    KeyUpActionConfig,
    TypeActionConfig,
)
from .mouse_actions import (
    ClickActionConfig,
    DragActionConfig,
    HighlightActionConfig,
    MouseDownActionConfig,
    MouseMoveActionConfig,
    MouseUpActionConfig,
    ScrollActionConfig,
)
from .shell_actions import AIPromptActionConfig, ShellActionConfig, ShellScriptActionConfig
from .state_actions import GoToStateActionConfig, RunWorkflowActionConfig, ScreenshotActionConfig

# Exported name of each execution setting -> its field in ExecutionSettings
_EXECUTION_FIELDS = {
    "timeout": "timeout",
    "retryCount": "retry_count",
    "continueOnError": "continue_on_error",
}


class Action(BaseModel):
    """
    Main action model - supports both graph and sequential formats.

    Position is optional - required for graph format, not needed for sequential.
    Config can be parsed into type-specific models using get_typed_config().
    """

    id: str
    type: str
    name: str | None = None
    config: dict[str, Any]
    base: BaseActionSettings | None = None
    execution: ExecutionSettings | None = None
    position: tuple[int, int] | None = None  # Optional: only for graph format
    expectations: ActionExpectations | None = None

    @model_validator(mode="before")
    @classmethod
    def _collect_execution_settings(cls, data: Any) -> Any:
        """Accept execution settings beside the config, where the web app puts them.

        Those under "execution" win.
        """
        if not isinstance(data, dict):
            return data
        execution = data.get("execution") or {}
        if not isinstance(execution, dict):
            return data
        beside = {
            name: data[alias]
            for alias, name in _EXECUTION_FIELDS.items()
            if data.get(alias) is not None and alias not in execution
        }
        return {**data, "execution": {**beside, **execution}} if beside else data

    @model_validator(mode="after")
    def _refuse_invalid_options(self) -> Self:
        """Say what is wrong with search options or a negative repetition before a run."""
        config_class = ACTION_CONFIG_MAP.get(self.type)
        try:
            if config_class:
                config_class.model_validate(self.config)
        except ValidationError as e:
            # Each kind of target that was tried is part of the place. Only options
            # that contradict each other are no fault of one place
            problems = {
                ".".join(
                    str(p)
                    for p in problem["loc"]
                    if not str(p)[:1].isupper() and not str(p).startswith("function-")
                )
                + (": " if problem["loc"] else "")
                + problem["msg"]
                for problem in e.errors()
                if _refused_on_loading(problem)
            }
            if problems:
                raise ValueError(
                    f"action '{self.id}': {'; '.join(sorted(problems))}"
                ) from e
        return self


def _refused_on_loading(problem: Mapping[str, Any]) -> bool:
    """Any other problem fails only its action, when a run comes to it."""
    place = set(problem["loc"])
    return (
        not place
        or bool({"searchOptions", "search_options"} & place)
        # A negative number of repeats or delay
        or problem["type"] == "greater_than_equal"
        and bool({"repetition", "workflowRepetition"} & place)
    )


# Mapping of action types to their config models
ACTION_CONFIG_MAP: dict[str, type[BaseModel]] = {
    # Find actions
    "FIND": FindActionConfig,
    "FIND_STATE": FindStateActionConfig,
    "FIND_STATE_IMAGE": FindStateImageActionConfig,
    "EXISTS": ExistsActionConfig,
    "VANISH": VanishActionConfig,
    "WAIT": WaitActionConfig,
    # Mouse actions
    "CLICK": ClickActionConfig,
    "DOUBLE_CLICK": ClickActionConfig,
    "RIGHT_CLICK": ClickActionConfig,
    "MOUSE_MOVE": MouseMoveActionConfig,
    "MOUSE_DOWN": MouseDownActionConfig,
    "MOUSE_UP": MouseUpActionConfig,
    "DRAG": DragActionConfig,
    "SCROLL": ScrollActionConfig,
    "MOUSE_SCROLL": ScrollActionConfig,
    "HIGHLIGHT": HighlightActionConfig,
    # Keyboard actions
    "TYPE": TypeActionConfig,
    "KEY_PRESS": KeyPressActionConfig,
    "KEY_DOWN": KeyDownActionConfig,
    "KEY_UP": KeyUpActionConfig,
    "HOTKEY": HotkeyActionConfig,
    # Control flow actions
    "IF": IfActionConfig,
    "LOOP": LoopActionConfig,
    "BREAK": BreakActionConfig,
    "CONTINUE": ContinueActionConfig,
    "SWITCH": SwitchActionConfig,
    "TRY_CATCH": TryCatchActionConfig,
    # Data actions
    "SET_VARIABLE": SetVariableActionConfig,
    "GET_VARIABLE": GetVariableActionConfig,
    "SORT": SortActionConfig,
    "FILTER": FilterActionConfig,
    "MAP": MapActionConfig,
    "REDUCE": ReduceActionConfig,
    "STRING_OPERATION": StringOperationActionConfig,
    "MATH_OPERATION": MathOperationActionConfig,
    # State actions
    "GO_TO_STATE": GoToStateActionConfig,
    "RUN_WORKFLOW": RunWorkflowActionConfig,
    "SCREENSHOT": ScreenshotActionConfig,
    # Code execution actions
    "CODE_BLOCK": CodeBlockActionConfig,
    "CUSTOM_FUNCTION": CustomFunctionActionConfig,
    # Shell actions
    "SHELL": ShellActionConfig,
    "SHELL_SCRIPT": ShellScriptActionConfig,
    # AI actions
    "AI_PROMPT": AIPromptActionConfig,
}


def get_typed_config(action: Action) -> BaseModel:
    """
    Get type-safe config model for an action.

    Args:
        action: The action to get config for

    Returns:
        Type-specific config model instance

    Raises:
        ValueError: If action type is unknown
        ValidationError: If config data is invalid
    """
    config_class = ACTION_CONFIG_MAP.get(action.type)
    if config_class is None:
        raise ValueError(f"Unknown action type: {action.type}")

    return config_class.model_validate(action.config)
