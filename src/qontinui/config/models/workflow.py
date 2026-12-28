"""
Workflow and graph structure models.

This module provides models for workflow definitions, including connections,
variables, settings, and metadata.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field, RootModel, model_validator

from .action import Action
from .base_types import WorkflowVisibility
from .expectations import WorkflowExpectations
from .nesting import refuse_child_cycles


class Connection(BaseModel):
    """Connection from one action to another in graph format."""

    action: str = Field(..., description="Target action ID")
    type: str = Field(..., description="Connection type (main, error, success)")
    index: int = Field(..., description="Input index on target action")

    model_config = {"populate_by_name": True}


class Connections(RootModel):
    """
    Connections between actions in graph format.

    Root structure: Dict[source_action_id, Dict[connection_type, List[List[Connection]]]]

    Example:
        {
            "action1": {
                "main": [[{"action": "action2", "type": "main", "index": 0}]],
                "error": [[{"action": "action3", "type": "error", "index": 0}]]
            }
        }

    Connection types:
        - main: Followed when the action succeeded, and when it failed but the run
          goes on and it has no error connection
        - error: Followed instead of all others when the action failed
        - success: Followed beside main when the action succeeded
        - true/false: Followed beside main, by the condition of an IF
        - case_N/default: Followed beside main, by the case a SWITCH matched

    The web app's canvas stores the branches of an IF, SWITCH or LOOP as the lists
    under main instead; execution/connection_resolver.py tells which list is which.
    """

    root: dict[str, dict[str, list[list[Connection]]]]

    def get_connections(
        self, action_id: str, connection_type: str = "main"
    ) -> list[list[Connection]]:
        """Get connections for an action by type."""
        return self.root.get(action_id, {}).get(connection_type, [])

    def get_all_connections(self, action_id: str) -> dict[str, list[list[Connection]]]:
        """Get all connections for an action."""
        return self.root.get(action_id, {})


class WorkflowMetadata(BaseModel):
    """Metadata about the workflow."""

    created: str | None = None
    updated: str | None = None
    author: str | None = None
    description: str | None = None
    version: str | None = None
    view_mode: Literal["sequential", "graph"] | None = Field(
        None,
        alias="viewMode",
        description="Whether the web app shows the workflow as a list or on a canvas",
    )

    model_config = {"populate_by_name": True}


class Variables(BaseModel):
    """
    The variables a workflow starts with.

    Scopes, of which the first wins if several define a variable:
        - local: Of one run of this workflow. Workflows that call it, or that it
          calls, do not see them.
        - process, global_vars: Shared by all workflows of a run. A called workflow
          sets those here only if nothing has set them before.
    """

    local: dict[str, Any] | None = None
    process: dict[str, Any] | None = None
    global_vars: dict[str, Any] | None = Field(None, alias="global")

    model_config = {"populate_by_name": True}


class WorkflowSettings(BaseModel):
    """
    Workflow-level settings.

    These settings apply to the entire workflow execution.

    What happens after a failed action is not set here but by, in this order: the
    action's error connections, its own continueOnError, and the failure strategy
    of the configuration's execution settings.
    """

    timeout: int | None = None
    retry_count: int | None = Field(None, alias="retryCount")
    parallel_execution: bool | None = Field(None, alias="parallelExecution")
    max_parallel_actions: int | None = Field(None, alias="maxParallelActions")

    model_config = {"populate_by_name": True}


class Workflow(BaseModel):
    """
    Complete workflow definition - graph format only.

    All workflows use graph-based execution with connections and positioned actions.
    Clean, modern structure without backward compatibility cruft.
    """

    id: str = Field(..., description="Unique workflow identifier")
    name: str = Field(..., description="Human-readable workflow name")
    version: str = Field(..., description="Workflow version (e.g., '1.0.0')")
    format: Literal["graph"] = Field(
        default="graph", description="Workflow format (always 'graph')"
    )
    actions: list[Action] = Field(..., description="List of actions in workflow")
    connections: Connections = Field(..., description="Action connections (REQUIRED)")
    visibility: WorkflowVisibility = Field(
        default=WorkflowVisibility.PUBLIC,
        description="Workflow visibility level (public, internal, or system)",
    )
    variables: Variables | None = Field(
        None, description="Workflow variables (local, process, global)"
    )
    settings: WorkflowSettings | None = Field(
        None, description="Workflow-level execution settings"
    )
    metadata: WorkflowMetadata | None = Field(
        None, description="Workflow metadata (author, description, etc.)"
    )
    tags: list[str] | None = Field(None, description="Tags for categorizing workflows")
    initial_state_ids: list[str] | None = Field(
        None,
        alias="initialStateIds",
        description="Initial active states when workflow starts. Required for Main category workflows for model-based GUI automation.",
    )
    expectations: WorkflowExpectations | None = Field(
        None,
        description="What a run must do to succeed. Without a success criterion every action that runs must succeed.",
    )

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def _refuse_child_cycles(self) -> "Workflow":
        refuse_child_cycles(self.actions)
        return self
