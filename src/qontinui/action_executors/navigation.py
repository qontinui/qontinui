"""Navigation action executors for state transitions and workflow execution.

This module provides specialized executors for navigation-related actions that
change the application state or execute nested workflows.
"""

import asyncio
import logging
from typing import Any

from ..config.schema import Action, GoToStateActionConfig, RunWorkflowActionConfig
from ..exceptions import ActionExecutionError, StateNotFoundException
from ..execution.execution_state import ExecutionState
from ..execution.failure_rules import FailureRules, active_rules
from ..execution.graph_traverser import GraphTraverser
from .base import ActionExecutorBase, ActionOutcome, failure_reason
from .registry import register_executor

logger = logging.getLogger(__name__)


@register_executor
class NavigationActionExecutor(ActionExecutorBase):
    """Executor for navigation actions: GO_TO_STATE and RUN_WORKFLOW.

    This executor handles state machine navigation and nested workflow execution.
    It coordinates with the state executor for pathfinding and with the workflow
    executor for running nested workflows.

    Supported actions:
        - GO_TO_STATE: Navigate to target states using pathfinding
        - RUN_WORKFLOW: Execute nested workflow with optional repetition

    Example:
        >>> context = ExecutionContext(...)
        >>> executor = NavigationActionExecutor(context)
        >>>
        >>> # Execute GO_TO_STATE action
        >>> goto_action = Action(type="GO_TO_STATE", config={"stateIds": ["state1"]})
        >>> goto_config = GoToStateActionConfig(state_ids=["state1"])
        >>> executor.execute(goto_action, goto_config)
        True
        >>>
        >>> # Execute RUN_WORKFLOW action
        >>> workflow_action = Action(type="RUN_WORKFLOW", config={"workflowId": "wf1"})
        >>> workflow_config = RunWorkflowActionConfig(workflow_id="wf1")
        >>> executor.execute(workflow_action, workflow_config)
        True
    """

    def get_supported_action_types(self) -> list[str]:
        """Get list of action types handled by this executor.

        Returns:
            List containing "GO_TO_STATE" and "RUN_WORKFLOW"
        """
        return ["GO_TO_STATE", "RUN_WORKFLOW"]

    async def execute(self, action: Action, typed_config: Any) -> bool | ActionOutcome:
        """Execute navigation action with validated configuration.

        Args:
            action: Pydantic Action model with type, id, config
            typed_config: Type-specific validated configuration object
                - GoToStateActionConfig for GO_TO_STATE actions
                - RunWorkflowActionConfig for RUN_WORKFLOW actions

        Returns:
            bool: True if action succeeded, False otherwise

        Raises:
            ActionExecutionError: If action execution fails critically
            StateNotFoundException: If target state not found (GO_TO_STATE)
        """
        logger.debug(f"Executing navigation action: {action.type}")

        if action.type == "GO_TO_STATE":
            return await self._execute_go_to_state(action, typed_config)
        elif action.type == "RUN_WORKFLOW":
            outcome = await self._execute_run_workflow(action, typed_config)
            self.context.cut_short = outcome.cut_short
            if name := typed_config.output_variable:
                self.context.variable_context.set(name, outcome.success)
            return outcome
        else:
            logger.error(f"Unknown navigation action type: {action.type}")
            raise ActionExecutionError(
                action_type=action.type,
                reason=f"Navigation executor does not handle {action.type}",
                action_id=action.id,
            )

    async def _execute_go_to_state(
        self, action: Action, typed_config: GoToStateActionConfig
    ) -> bool:
        """Execute GO_TO_STATE action - navigate to target states.

        The navigation API searches the screen for the target states first and
        returns success without navigation if all are visible. Otherwise it
        navigates to them using the qontinui library's pathfinding (which uses
        the multistate library for multi-target pathfinding).

        The multistate library will find the optimal path to reach ALL specified states.
        Note: Transitions may activate additional states beyond the targets. For example,
        if there's a transition A -> {B,C} and you request GO_TO_STATE([B]), the
        transition will be executed, activating both B and C.

        Args:
            action: Pydantic Action model
            typed_config: Pre-validated GoToStateActionConfig

        Returns:
            bool: True if navigation succeeded, False otherwise

        Raises:
            StateNotFoundException: If any target state doesn't exist
            ActionExecutionError: If navigation fails
        """
        logger.debug("Executing GO_TO_STATE action")

        # Get target state IDs from config
        state_ids = (
            typed_config.state_ids
            if typed_config
            else action.config.get("stateIds", [])
        )
        logger.debug(f"Target state IDs: {state_ids}")

        if not state_ids:
            raise ActionExecutionError(
                action_type="GO_TO_STATE",
                reason="stateIds is required and must not be empty",
                action_id=action.id,
            )

        if not self.context.state_executor:
            logger.warning("GO_TO_STATE: No state executor available")
            raise ActionExecutionError(
                action_type="GO_TO_STATE",
                reason="No state executor available for navigation",
                action_id=action.id,
            )

        # Validate all target states exist
        target_states = []
        for state_id in state_ids:
            if state_id not in self.context.config.state_map:
                raise StateNotFoundException(state_id, action_id=action.id)
            target_states.append(self.context.config.state_map[state_id])

        target_names = [st.name for st in target_states]

        # REMOVED: Don't override workflow_executor - it's already set by the runner
        # The runner calls navigation_api.set_workflow_executor() immediately after
        # load_configuration() with the proper executor that can execute workflows.
        # Overriding it here with self.context.workflow_executor (which may be None)
        # breaks navigation transitions.
        from .. import navigation_api

        logger.info(
            f"Navigating to {len(state_ids)} state(s): {', '.join(target_names)}"
        )

        try:
            success = await navigation_api.open_states_async(
                target_names,
                monitor_index=getattr(self.context, "monitor_index", None),
            )

            if success:
                logger.info(f"Successfully navigated to: {', '.join(target_names)}")
                self._emit_action_success(
                    action,
                    {
                        "state_ids": state_ids,
                        "state_names": target_names,
                        "navigation_successful": True,
                    },
                )
            else:
                logger.warning(f"Failed to navigate to: {', '.join(target_names)}")
                self._emit_action_failure(
                    action,
                    "Navigation failed to reach target states",
                    {"state_ids": state_ids, "state_names": target_names},
                )

            return success

        except Exception as e:
            logger.error(f"Navigation failed with exception: {e}", exc_info=True)
            self._emit_action_failure(
                action,
                f"Navigation exception: {e}",
                {"state_ids": state_ids, "state_names": target_names},
            )
            raise ActionExecutionError(
                action_type="GO_TO_STATE",
                reason=f"Navigation failed: {e}",
                action_id=action.id,
            ) from e

    async def _execute_run_workflow(
        self, action: Action, typed_config: RunWorkflowActionConfig
    ) -> ActionOutcome:
        """Execute RUN_WORKFLOW action - run nested workflow with optional repetition.

        This method executes a nested workflow by looking it up in the config's
        workflow_map and then executing its actions. It supports:
        - Single execution (no repetition)
        - Fixed repetition count with delay
        - Retry until success with max attempts

        The called workflow does not see the caller's local variables. The ones in
        "variables" are passed to it as local variables of its own, where "${name}"
        stands for a variable of the caller.

        Args:
            action: Pydantic Action model
            typed_config: Pre-validated RunWorkflowActionConfig

        Returns:
            How the action ended. Without untilSuccess it succeeds if every run does;
            a failed run ends the repetition unless the run goes on after such a
            failure, past this action and not at an error connection of it. With
            untilSuccess the failures before the success are tolerated. A timeout that
            ends the repetition before the last run is a failure too.

        Raises:
            ActionExecutionError: If workflow_id is missing or unknown
        """
        logger.debug("Executing RUN_WORKFLOW action")

        # Get workflow ID from config
        workflow_id = action.config.get("workflowId")
        if not workflow_id:
            raise ActionExecutionError(
                action_type="RUN_WORKFLOW",
                reason="workflowId is required",
                action_id=action.id,
            )

        # Look up workflow in config
        workflow = self.context.config.workflow_map.get(workflow_id)
        if not workflow:
            raise ActionExecutionError(
                action_type="RUN_WORKFLOW",
                reason=f"Workflow '{workflow_id}' not found in config",
                action_id=action.id,
            )

        logger.info(f"Found workflow: '{workflow.name}' (id: {workflow_id})")

        try:
            arguments = {
                name: self.context.variable_context.resolve(value)
                for name, value in (typed_config.variables or {}).items()
            }
        except ValueError as e:
            raise ActionExecutionError(
                action_type="RUN_WORKFLOW", reason=str(e), action_id=action.id
            ) from e

        repetition = typed_config.repetition
        if repetition is None or not repetition.enabled:
            # No repetition - execute once
            logger.debug("Executing workflow once (no repetition)")
            return await self._execute_workflow_once(
                workflow, workflow_id, 1, 1, arguments
            )

        # Repetition enabled
        max_repeats = repetition.max_repeats
        delay_ms = repetition.delay or 0
        until_success = bool(repetition.until_success)
        delay_seconds = delay_ms / 1000.0
        total_runs = max_repeats + 1

        logger.info(
            f"Executing workflow with repetition: max_repeats={max_repeats}, "
            f"delay={delay_ms}ms, until_success={until_success}"
        )

        tolerated: list[dict[str, str]] = []
        failed_runs: list[tuple[int, ActionOutcome]] = []
        cut_short = None
        run_num = 0
        while run_num < total_runs:
            run_num += 1
            outcome = await self._execute_workflow_once(
                workflow, workflow_id, run_num, total_runs, arguments
            )
            tolerated.extend(outcome.tolerated)
            if not outcome.success:
                failed_runs.append((run_num, outcome))
                if not until_success and (
                    outcome.cut_short or not self._repeats_after(action, outcome)
                ):
                    break
            elif until_success:
                break

            if run_num < total_runs:
                if halted := self.context.halt_reason():
                    failed_runs.append((run_num + 1, ActionOutcome(False, halted)))
                    break
                if not self.context.may_try_again_in(delay_seconds):
                    cut_short = (
                        f"the timeout ended the repetition after {run_num} of "
                        f"{total_runs} runs"
                    )
                    logger.warning(f"Action {action.id}: {cut_short}")
                    break
                if delay_seconds > 0:
                    logger.debug(f"Waiting {delay_ms}ms before next run")
                    self.context.time.wait(delay_seconds, self.context.stop_event)

        logger.info(f"Completed {run_num}/{total_runs} runs, {len(failed_runs)} failed")
        if not until_success:
            # The run that a timeout cut short is the one to report
            failed_runs.sort(key=lambda run: not run[1].cut_short)
        reasons = [
            f"run {number} of {total_runs}: {_reason_of(outcome)}"
            for number, outcome in failed_runs
        ]
        if until_success and outcome.success:
            tolerated += [{"action_id": action.id, "error": r} for r in reasons]
            reasons = []
        if cut_short and not until_success:
            reasons.insert(0, cut_short)
        if not reasons:
            return ActionOutcome(success=True, tolerated=tuple(tolerated))

        # The last run is the one that untilSuccess gave up after
        reason = reasons[-1 if until_success else 0]
        if cut_short and until_success:
            reason = f"{cut_short}; {reason}"
        if len(failed_runs) > 1 or (failed_runs and reason == cut_short):
            reason += f" ({len(failed_runs)} runs failed)"
        return ActionOutcome(
            success=False,
            error=ActionExecutionError(
                action_type=action.type, reason=reason, action_id=action.id
            ),
            tolerated=tuple(tolerated),
            cut_short=bool(cut_short) or any(run.cut_short for _, run in failed_runs),
        )

    def _repeats_after(self, action: Action, outcome: ActionOutcome) -> bool:
        rules = active_rules.get() or FailureRules.of(self.context.config)
        return not rules.has_error_connection(action.id) and rules.goes_on_after(
            action, outcome
        )

    async def _execute_workflow_once(
        self,
        workflow: Any,
        workflow_id: str,
        run_num: int,
        total_runs: int,
        arguments: dict[str, Any],
    ) -> ActionOutcome:
        """Execute a workflow once and emit events.

        Args:
            workflow: Workflow object to execute
            workflow_id: ID of the workflow
            run_num: Current run number (1-indexed)
            total_runs: Total number of runs planned
            arguments: Local variables to pass to the workflow

        Returns:
            Whether the run succeeded, as ExecutionState.conclude() decides, else
            the success criterion that it did not meet and the first failure
        """
        logger.info(
            f"Executing workflow '{workflow.name}' (run {run_num}/{total_runs})"
        )

        self.context.emit_event(
            "workflow_started",
            {
                "workflow_id": workflow_id,
                "workflow_name": workflow.name,
                "workflow_format": workflow.format,
                "action_count": len(workflow.actions),
                "run_number": run_num,
                "total_runs": total_runs,
            },
        )

        failures: list[str] = []
        is_cut_short = False
        tolerated: list[dict[str, str]] = []
        executed_count = 0
        state = ExecutionState(workflow)

        async def run_nested(nested_action: Action) -> ActionOutcome:
            nonlocal executed_count, is_cut_short
            outcome = await self.context.run_action(nested_action)
            executed_count += outcome.started
            tolerated.extend(outcome.tolerated)
            state.note_children(outcome)
            if outcome.success:
                state.mark_completed(nested_action.id, {"success": True})
            else:
                reason = _reason_of(outcome)
                state.mark_failed(nested_action.id, reason)
                failure = f"action '{nested_action.id}' failed: {reason}"
                if outcome.cut_short and not is_cut_short:
                    is_cut_short = True
                    failures.insert(0, failure)
                else:
                    failures.append(failure)
            return outcome

        try:
            traverser = GraphTraverser(workflow)
            is_valid, errors = traverser.validate_workflow()
            if is_valid:
                with (
                    self.context.inside_workflow(workflow, arguments),
                    state.observing(self.context),
                ):
                    # A task of its own, so that the stack does not grow with each call
                    state.ended_early = not await asyncio.create_task(
                        traverser.walk(run_nested, self.context.config)
                    )
                state.conclude()
                tolerated.extend(state.tolerated_errors)
                if state.succeeded:
                    failures.clear()
                elif state.unmet_criterion:
                    failures[:1] = ["; ".join([state.unmet_criterion, *failures[:1]])]
            else:
                failures.append(f"it is not valid: {'; '.join(errors)}")
        except Exception as e:
            logger.error(f"Exception during workflow execution: {e}", exc_info=True)
            failures.append(failure_reason(e))

        event: dict[str, Any] = {
            "workflow_id": workflow_id,
            "workflow_name": workflow.name,
            "success": not failures,
            "run_number": run_num,
            "total_runs": total_runs,
            "actions_executed": executed_count,
            "total_actions": len(workflow.actions),
        }
        if failures:
            event["errors"] = failures
        self.context.emit_event("workflow_completed", event)

        status = "FAILED" if failures else "SUCCESS"
        logger.info(
            f"Completed workflow '{workflow.name}' (run {run_num}/{total_runs}): {status} "
            f"({executed_count}/{len(workflow.actions)} actions)"
        )

        error = None
        if failures:
            more = f" (and {len(failures) - 1} more)" if len(failures) > 1 else ""
            error = ActionExecutionError(
                action_type="RUN_WORKFLOW",
                reason=_shortened(f"workflow '{workflow.name}': {failures[0]}{more}"),
            )
        return ActionOutcome(
            success=not failures,
            error=error,
            tolerated=tuple(tolerated),
            cut_short=bool(failures) and is_cut_short,
        )


def _reason_of(outcome: ActionOutcome) -> str:
    return failure_reason(outcome.error) if outcome.error else "it did not succeed"


def _shortened(reason: str) -> str:
    """The reason without its middle if it is long.

    A failure names every workflow and action it passed through. The start tells
    where it happened and the end what went wrong.
    """
    if len(reason) <= 2000:
        return reason
    return f"{reason[:500]} ... {reason[-1000:]}"
