"""Graph-based workflow execution engine.

This module provides the main GraphExecutor class that orchestrates execution
of graph-format workflows using the GraphTraverser.
"""

import logging
from typing import TYPE_CHECKING, Any, Union

from ..action_executors.base import ActionOutcome
from ..config import Action, Workflow
from ..exceptions import ActionExecutionError
from .coroutine_runner import run_coroutine_sync
from .execution_state import ExecutionState
from .graph_traverser import GraphTraverser, TraversalState

if TYPE_CHECKING:
    from qontinui_schemas.config.models.action import Action as SchemaAction
    from qontinui_schemas.config.models.workflow import Workflow as SchemaWorkflow

# Accept both local and qontinui_schemas types
WorkflowType = Union[Workflow, "SchemaWorkflow"]
ActionType = Union[Action, "SchemaAction"]

logger = logging.getLogger(__name__)


class GraphExecutor:
    """Main executor for graph-based workflows.

    The GraphExecutor orchestrates the execution of workflows by:
    1. Validating workflow structure using GraphTraverser
    2. Walking the graph with GraphTraverser, as RUN_WORKFLOW does
    3. Delegating individual action execution to the action executor
    4. Recording how each action ended
    5. Managing execution hooks for monitoring and debugging

    Note: All actions are executed sequentially, which is appropriate for GUI
    automation where only one action can interact with the UI at a time (single
    mouse, keyboard, and screen).

    Attributes:
        workflow: The workflow to execute
        action_executor: ActionExecutor instance for running individual actions
        traverser: GraphTraverser for graph navigation
        hooks: List of execution hooks
        execution_state: Current execution state
    """

    def __init__(self, workflow: WorkflowType, action_executor: Any) -> None:
        """Initialize graph executor.

        Args:
            workflow: The workflow to execute (local or schema type)
            action_executor: ActionExecutor instance for running actions
        """
        self.workflow = workflow
        self.action_executor = action_executor

        # Initialize graph components
        self.traverser = GraphTraverser(workflow)

        # Execution hooks
        self.hooks: list[Any] = []

        # Execution state
        self.execution_state: ExecutionState | None = None

        logger.info(f"Initialized GraphExecutor for workflow '{workflow.name}'")

    def add_hook(self, hook: Any):
        """Add an execution hook.

        Args:
            hook: ExecutionHook instance
        """
        self.hooks.append(hook)
        logger.debug(f"Added execution hook: {type(hook).__name__}")

    def remove_hook(self, hook: Any):
        """Remove an execution hook.

        Args:
            hook: ExecutionHook instance to remove
        """
        if hook in self.hooks:
            self.hooks.remove(hook)
            logger.debug(f"Removed execution hook: {type(hook).__name__}")

    def execute(self) -> dict[str, Any]:
        """Execute the workflow.

        This is the main entry point for workflow execution. It:
        1. Validates workflow structure
        2. Initializes execution state
        3. Executes actions in graph order
        4. Returns final execution context

        Returns:
            Dictionary with "success", "context" (the variables at the end), "summary"
            and "results". The summary lists in "errors" the actions that failed, and
            in "tolerated_errors" failures inside one that did not make it fail.

            Without a success criterion the run succeeded if "errors" is empty. With
            one it did if it met the criterion, and what failed is listed as tolerated.
            Otherwise "unmet_criterion" says why it did not; else that is None.

        Raises:
            ValueError: If workflow validation fails, also because the workflow has
                an expectation that cannot be checked
            RuntimeError: If execution encounters critical errors
        """
        logger.info(f"Starting execution of workflow '{self.workflow.name}'")

        # Step 1: Validate workflow structure
        is_valid, errors = self.traverser.validate_workflow()
        if not is_valid:
            error_msg = f"Workflow validation failed: {'; '.join(errors)}"
            logger.error(error_msg)
            raise ValueError(error_msg)

        # Step 2: Initialize execution state
        state = self.execution_state = ExecutionState(self.workflow)

        # Step 3: Execute workflow
        try:
            config = getattr(self.action_executor, "config", None)
            with state.observing(getattr(self.action_executor, "context", None)):
                state.ended_early = not run_coroutine_sync(
                    self.traverser.walk(self._run_action, config)
                )
        except Exception as e:
            logger.error(f"Workflow execution failed: {e}", exc_info=True)
            raise

        # Step 4: Finalize execution
        state.conclude()

        logger.info(
            f"Workflow execution completed in {state.get_elapsed_time():.2f}s - "
            f"{len(state.execution_order)} actions executed"
        )

        # Return results
        return {
            "success": state.succeeded,
            "context": self._variables(),
            "summary": state.get_summary(),
            "results": state.action_results,
        }

    def _variables(self) -> dict[str, Any]:
        """The current variables of all scopes, as the actions see them."""
        variables = getattr(self.action_executor, "variable_context", None)
        return variables.get_all_variables() if variables else {}

    async def _run_action(self, action: ActionType) -> ActionOutcome:
        """Run one action, record how it ended, and tell the hooks.

        Args:
            action: The action to run (local or schema type)

        Returns:
            How the action ended; an exception counts as a failure
        """
        logger.info(f"Executing action '{action.id}' (type={action.type})")
        state = self.execution_state
        assert state is not None

        state.mark_executing(action.id)
        self._call_hooks("before_action", action, self._variables())

        outcome: ActionOutcome
        try:
            outcome = await self.action_executor.run_action(action)
        except Exception as e:
            outcome = ActionOutcome(success=False, error=e)
        state.tolerated_errors.extend(outcome.tolerated)
        state.note_children(outcome)

        if not outcome.success:
            error = outcome.error or ActionExecutionError(
                action_type=action.type,
                reason="the action did not succeed",
                action_id=action.id,
            )
            state.mark_failed(action.id, error)
            self._call_hooks("on_error", action, self._variables(), error)
            return outcome

        variables = self._variables()
        result = {
            "success": True,
            "action_id": action.id,
            "action_type": action.type,
            "context": variables,
        }
        state.mark_completed(action.id, result)
        self._call_hooks("after_action", action, variables, result)
        return outcome

    def _call_hooks(self, event: str, *args: Any) -> None:
        """Call one hook method on every hook; a broken hook stops nothing."""
        for hook in self.hooks:
            try:
                getattr(hook, event)(*args)
            except Exception as e:
                logger.warning(f"Hook {type(hook).__name__}.{event} failed: {e}")

    def get_execution_progress(self) -> dict[str, Any]:
        """Get current execution progress.

        Returns:
            Dictionary with progress information
        """
        if not self.execution_state:
            return {"status": "not_started"}

        total = len(self.execution_state.action_states)
        completed = sum(
            1
            for s in self.execution_state.action_states.values()
            if s == TraversalState.COMPLETED
        )
        failed = sum(
            1
            for s in self.execution_state.action_states.values()
            if s == TraversalState.FAILED
        )

        progress_percent = (completed / total * 100) if total > 0 else 0

        return {
            "status": (
                "executing" if self.execution_state.end_time is None else "completed"
            ),
            "total_actions": total,
            "completed": completed,
            "failed": failed,
            "progress_percent": progress_percent,
            "elapsed_time": self.execution_state.get_elapsed_time(),
            "current_action": (
                self.execution_state.execution_order[-1]
                if self.execution_state.execution_order
                else None
            ),
        }

    def get_execution_statistics(self) -> dict[str, Any]:
        """Get detailed execution statistics.

        Returns:
            Dictionary with execution statistics
        """
        if not self.execution_state:
            return {"error": "No execution state available"}

        # Basic statistics
        stats = self.execution_state.get_summary()

        # Add graph statistics
        stats["graph"] = {
            "total_actions": len(self.workflow.actions),
            "entry_points": len(self.traverser.find_entry_points()),
            "exit_points": len(self.traverser.find_exit_points()),
            "orphaned_actions": len(self.traverser.find_orphaned_actions()),
        }

        # Add action type distribution
        action_types: dict[str, int] = {}
        for action in self.workflow.actions:
            action_types[action.type] = action_types.get(action.type, 0) + 1
        stats["action_types"] = action_types

        # Add performance metrics
        if self.execution_state.execution_order:
            avg_time_per_action = self.execution_state.get_elapsed_time() / len(
                self.execution_state.execution_order
            )
            stats["performance"] = {
                "total_time": self.execution_state.get_elapsed_time(),
                "actions_executed": len(self.execution_state.execution_order),
                "avg_time_per_action": avg_time_per_action,
            }

        return stats
