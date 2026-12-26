"""Graph-based workflow execution engine.

This module provides the main GraphExecutor class that orchestrates execution
of graph-format workflows using the GraphTraverser.
"""

import logging
import time
from typing import TYPE_CHECKING, Any, Union

from ..action_executors.base import ActionOutcome
from ..config import Action, Workflow
from ..exceptions import ActionExecutionError
from .coroutine_runner import run_coroutine_sync
from .graph_traverser import GraphTraverser, TraversalState

if TYPE_CHECKING:
    from qontinui_schemas.config.models.action import Action as SchemaAction
    from qontinui_schemas.config.models.workflow import Workflow as SchemaWorkflow

# Accept both local and qontinui_schemas types
WorkflowType = Union[Workflow, "SchemaWorkflow"]
ActionType = Union[Action, "SchemaAction"]

logger = logging.getLogger(__name__)


class ExecutionState:
    """Tracks state during workflow execution."""

    def __init__(self, workflow: WorkflowType) -> None:
        """Initialize execution state.

        Args:
            workflow: The workflow being executed (local or schema type)
        """
        self.workflow = workflow
        self.context: dict[str, Any] = {}
        self.action_states: dict[str, TraversalState] = {}
        self.action_results: dict[str, dict[str, Any]] = {}
        self.execution_order: list[str] = []
        self.errors: list[dict[str, Any]] = []
        self.tolerated_errors: list[dict[str, str]] = []
        self.start_time: float | None = None
        self.end_time: float | None = None

        # Those that a control-flow action runs are part of it, and not counted
        children = GraphTraverser(workflow).find_control_flow_children()
        for action in workflow.actions:
            if action.id not in children:
                self.action_states[action.id] = TraversalState.PENDING

    def mark_executing(self, action_id: str):
        """Mark action as currently executing."""
        self.action_states[action_id] = TraversalState.EXECUTING
        logger.debug(f"Action '{action_id}' state: EXECUTING")

    def mark_completed(self, action_id: str, result: dict[str, Any]):
        """Mark action as completed."""
        self.action_states[action_id] = TraversalState.COMPLETED
        self.action_results[action_id] = result
        self.execution_order.append(action_id)
        logger.debug(
            f"Action '{action_id}' state: COMPLETED (success={result.get('success', False)})"
        )

    def mark_failed(self, action_id: str, error: Any):
        """Mark action as failed."""
        self.action_states[action_id] = TraversalState.FAILED
        self.execution_order.append(action_id)
        self.errors.append(
            {
                "action_id": action_id,
                "error": str(error) or type(error).__name__,
                "timestamp": time.time(),
            }
        )
        logger.error(f"Action '{action_id}' state: FAILED - {error}")

    def mark_skipped(self, action_id: str, reason: str):
        """Mark action as skipped."""
        self.action_states[action_id] = TraversalState.SKIPPED
        logger.debug(f"Action '{action_id}' state: SKIPPED - {reason}")

    def is_pending(self, action_id: str) -> bool:
        """Check if action is pending."""
        return self.action_states.get(action_id) == TraversalState.PENDING

    def is_completed(self, action_id: str) -> bool:
        """Check if action is completed."""
        return self.action_states.get(action_id) == TraversalState.COMPLETED

    def get_elapsed_time(self) -> float:
        """Get elapsed execution time in seconds."""
        if self.start_time is None:
            return 0.0
        end = self.end_time if self.end_time else time.time()
        return end - self.start_time

    def get_summary(self) -> dict[str, Any]:
        """Get execution summary."""
        completed = sum(
            1 for s in self.action_states.values() if s == TraversalState.COMPLETED
        )
        failed = sum(
            1 for s in self.action_states.values() if s == TraversalState.FAILED
        )
        skipped = sum(
            1 for s in self.action_states.values() if s == TraversalState.SKIPPED
        )
        pending = sum(
            1 for s in self.action_states.values() if s == TraversalState.PENDING
        )

        return {
            "workflow_id": self.workflow.id,
            "workflow_name": self.workflow.name,
            "total_actions": len(self.action_states),
            "completed": completed,
            "failed": failed,
            "skipped": skipped,
            "pending": pending,
            "execution_order": self.execution_order,
            "elapsed_time": self.get_elapsed_time(),
            "success": not self.errors,
            "errors": self.errors,
            "tolerated_errors": self.tolerated_errors,
        }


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

    def execute(self, initial_context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute the workflow.

        This is the main entry point for workflow execution. It:
        1. Validates workflow structure
        2. Initializes execution state
        3. Executes actions in graph order
        4. Returns final execution context

        Args:
            initial_context: Initial context variables (optional)

        Returns:
            Dictionary with "success", which no failed action allows, "context",
            "summary" and "results". The summary lists in "errors" the actions that
            failed, and in "tolerated_errors" failures inside one that did not make
            it fail.

        Raises:
            ValueError: If workflow validation fails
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
        self.execution_state = ExecutionState(self.workflow)
        self.execution_state.start_time = time.time()

        # Initialize context from workflow variables and initial context
        self.execution_state.context = self._initialize_context(initial_context)

        # Step 3: Execute workflow
        try:
            config = getattr(self.action_executor, "config", None)
            run_coroutine_sync(self.traverser.walk(self._run_action, config))
        except Exception as e:
            logger.error(f"Workflow execution failed: {e}", exc_info=True)
            self.execution_state.end_time = time.time()
            raise

        # Step 4: Finalize execution
        self.execution_state.end_time = time.time()
        self._mark_unreached_skipped(self.execution_state)

        logger.info(
            f"Workflow execution completed in {self.execution_state.get_elapsed_time():.2f}s - "
            f"{len(self.execution_state.execution_order)} actions executed"
        )

        # Return results
        return {
            "success": not self.execution_state.errors,
            "context": self.execution_state.context,
            "summary": self.execution_state.get_summary(),
            "results": self.execution_state.action_results,
        }

    def _initialize_context(
        self, initial_context: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Initialize execution context from workflow variables and initial context.

        Args:
            initial_context: User-provided initial context

        Returns:
            Initialized context dictionary
        """
        context: dict[str, Any] = {}

        # Add workflow variables
        if self.workflow.variables:
            if self.workflow.variables.local:
                context.update(self.workflow.variables.local)
            if self.workflow.variables.process:
                context.update(self.workflow.variables.process)
            if self.workflow.variables.global_vars:
                context.update(self.workflow.variables.global_vars)

        # Override with initial context
        if initial_context:
            context.update(initial_context)

        logger.debug(f"Initialized context with {len(context)} variables")
        return context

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
        self._call_hooks("before_action", action, state.context)

        outcome: ActionOutcome
        try:
            outcome = await self.action_executor.run_action(action)
        except Exception as e:
            outcome = ActionOutcome(success=False, error=e)
        state.tolerated_errors.extend(outcome.tolerated)

        if not outcome.success:
            error = outcome.error or ActionExecutionError(
                action_type=action.type,
                reason="the action did not succeed",
                action_id=action.id,
            )
            state.mark_failed(action.id, error)
            self._call_hooks("on_error", action, state.context, error)
            return outcome

        result = {
            "success": True,
            "action_id": action.id,
            "action_type": action.type,
            "context": state.context.copy(),
        }
        state.mark_completed(action.id, result)
        self._call_hooks("after_action", action, state.context, result)
        return outcome

    def _call_hooks(self, event: str, *args: Any) -> None:
        """Call one hook method on every hook; a broken hook stops nothing."""
        for hook in self.hooks:
            try:
                getattr(hook, event)(*args)
            except Exception as e:
                logger.warning(f"Hook {type(hook).__name__}.{event} failed: {e}")

    def _mark_unreached_skipped(self, state: ExecutionState) -> None:
        for action in self.workflow.actions:
            if state.is_pending(action.id):
                state.mark_skipped(action.id, "not reached")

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
