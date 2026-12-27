"""
Code execution action configuration models.

This module provides configuration models for Python code execution actions,
including inline code blocks and custom functions.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field


class SandboxOverrides(BaseModel):
    """Override defaults for the AST security scanner sandbox.

    Allows per-action tuning of the scanner mode and deny lists.
    """

    mode: Literal["enforce", "warn"] = "warn"
    additional_denied_imports: list[str] = []
    additional_denied_patterns: list[str] = []


class ErrorHandling(BaseModel):
    """Error handling configuration for code execution.

    With on_error "fail" the action fails, and continue_on_error says whether the
    run goes on after it, as the one in the action's execution settings does.

    With "retry" it is tried again up to retries times before it fails. Without
    retries the retry count of the action's execution settings or else of the
    configuration counts, but it is tried again at least once.
    """

    on_error: Literal["fail", "skip", "retry", "fallback"] = Field(alias="onError")
    retries: int | None = Field(None, ge=0)
    fallback_value: Any | None = Field(None, alias="fallbackValue")
    continue_on_error: bool | None = Field(None, alias="continueOnError")

    model_config = {"populate_by_name": True}

    def retries_or(self, retry_count: int) -> int:
        """How often to try again, where retry_count applies to actions in general."""
        if self.on_error != "retry":
            return retry_count
        return max(1, retry_count) if self.retries is None else self.retries


class CodeBlockActionConfig(BaseModel):
    """CODE_BLOCK action configuration.

    Executes inline Python code or loads code from external .py file with access to:
    - action_result: Previous action result
    - variables: Workflow variables
    - workflow_state: Current workflow state
    - active_states: Active state machine states

    Phase 1: Inline code execution
    Phase 2: File-based code execution with imports
    """

    # Code source (inline or file)
    code_source: Literal["inline", "file"] | None = Field("inline", alias="codeSource")

    # Inline code (Phase 1)
    code: str | None = None

    # File-based code (Phase 2)
    file_path: str | None = Field(None, alias="filePath")
    function_name: str | None = Field(None, alias="functionName")

    # Common configuration
    inputs: dict[str, str] | None = None
    output_variable: str | list[str] | None = Field(None, alias="outputVariable")
    include_previous_result: bool | None = Field(None, alias="includePreviousResult")
    allowed_imports: list[str] | None = Field(None, alias="allowedImports")
    timeout: int | None = None  # seconds
    error_handling: ErrorHandling | None = Field(None, alias="errorHandling")
    description: str | None = None
    debug: bool | None = None
    sandbox_overrides: SandboxOverrides | None = Field(None, alias="sandboxOverrides")

    model_config = {"populate_by_name": True}


class CustomFunctionActionConfig(BaseModel):
    """CUSTOM_FUNCTION action configuration.

    Executes a pre-registered custom Python function uploaded by the user.
    """

    function_id: str = Field(alias="functionId")
    function_name: str = Field(alias="functionName")
    inputs: dict[str, Any] | None = None
    outputs: dict[str, str] | None = None  # Maps output keys to variable names
    timeout: int | None = None  # seconds
    error_handling: ErrorHandling | None = Field(None, alias="errorHandling")
    description: str | None = None

    model_config = {"populate_by_name": True}
