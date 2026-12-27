"""Runs control flow actions for the registry of action executors.

The adapter gives a ControlFlowExecutor the variables and the action callback of the
execution context, and reports how each action ended as an event.
"""

import logging
from typing import Any

from ..actions.control_flow import (
    BreakLoop,
    ContinueLoop,
    ControlFlowExecutor,
    case_output,
    describe_failures,
    loop_iterators,
)
from ..config import (
    Action,
    BreakActionConfig,
    ContinueActionConfig,
    IfActionConfig,
    LoopActionConfig,
    SwitchActionConfig,
    TryCatchActionConfig,
)
from ..exceptions import ActionExecutionError
from ..execution.failure_rules import FailureRules, active_rules
from .base import (
    ActionExecutorBase,
    ActionOutcome,
    ChildRun,
    ExecutionContext,
    failure_reason,
)
from .registry import register_executor

logger = logging.getLogger(__name__)


@register_executor
class ControlFlowExecutorAdapter(ActionExecutorBase):
    """Runs control flow actions with ControlFlowExecutor.

    Nested actions and conditions use the VariableContext of the execution context
    itself, so a variable that a nested action sets has its new value, in its own
    scope, for everything that runs after it.

    Supported Actions:
        - LOOP: FOR, WHILE, and FOREACH loops with break/continue support
        - IF: Conditional branching with condition evaluation
        - SWITCH: Case-based branching with multiple conditions
        - TRY_CATCH: Error handling with try, catch, and finally blocks
        - BREAK: Exit current loop (raises BreakLoop exception)
        - CONTINUE: Skip to next loop iteration (raises ContinueLoop exception)

    Example:
        context = ExecutionContext(...)
        adapter = ControlFlowExecutorAdapter(context)

        # Execute a loop
        loop_action = Action(type="LOOP", config={
            "loopType": "FOR",
            "iterations": 5,
            "iteratorVariable": "i",
            "actions": ["action-1", "action-2"]
        })
        success = adapter.execute(loop_action, LoopActionConfig(...))

        # Execute an IF condition
        if_action = Action(type="IF", config={
            "condition": {"type": "variable", "variableName": "count", "expectedValue": 0},
            "thenActions": ["action-1"],
            "elseActions": ["action-2"]
        })
        success = adapter.execute(if_action, IfActionConfig(...))
    """

    def __init__(self, context: ExecutionContext) -> None:
        """Initialize adapter with execution context.

        Args:
            context: Execution context containing all dependencies
        """
        super().__init__(context)
        self._executor = ControlFlowExecutor(
            action_executor=self._run_action_by_id,
            variables=context.variable_context,
            action_context=context,
        )
        # About the one action that this executor is created for
        self._children: dict[str, ChildRun] = {}
        self._tolerated: list[dict[str, str]] = []
        self._tolerant = False
        logger.debug("ControlFlowExecutorAdapter initialized")

    def get_supported_action_types(self) -> list[str]:
        """Get list of control flow action types this executor handles.

        Returns:
            List containing: LOOP, IF, SWITCH, TRY_CATCH, BREAK, CONTINUE
        """
        return ["LOOP", "IF", "SWITCH", "TRY_CATCH", "BREAK", "CONTINUE"]

    async def execute(self, action: Action, typed_config: Any) -> bool | ActionOutcome:
        """Execute control flow action with validated configuration.

        Args:
            action: Pydantic Action model with type, config, etc.
            typed_config: Type-specific validated configuration object

        Returns:
            How the action ended

        Raises:
            BreakLoop, ContinueLoop: For the loop that encloses the action
            ActionExecutionError: If action execution fails critically
        """
        action_type = action.type
        logger.debug(f"Executing control flow action: {action_type}")

        try:
            # Route to appropriate handler
            if action_type == "LOOP":
                return await self._execute_loop(action, typed_config)
            elif action_type == "IF":
                return await self._execute_if(action, typed_config)
            elif action_type == "SWITCH":
                return await self._execute_switch(action, typed_config)
            elif action_type == "TRY_CATCH":
                return await self._execute_try_catch(action, typed_config)
            elif action_type == "BREAK":
                return await self._execute_break(action, typed_config)
            elif action_type == "CONTINUE":
                return await self._execute_continue(action, typed_config)
            else:
                raise ActionExecutionError(
                    action_type=action_type,
                    reason=f"Unsupported control flow action type: {action_type}",
                )

        except (BreakLoop, ContinueLoop) as signal:
            # On its way to the loop it tells of this action what an outcome would
            signal.outcome = ActionOutcome(
                success=not signal.errors,
                branch=signal.branch,
                children=self._children,
                tolerated=tuple(self._tolerated),
                goes_on=True,
            )
            signal.branch = None
            raise

        except ActionExecutionError:
            # Re-raise our own exceptions
            raise

        except Exception as e:
            logger.error(
                f"Unexpected error executing {action_type}: {e}", exc_info=True
            )
            raise ActionExecutionError(
                action_type=action_type,
                reason=f"Control flow execution failed: {e}",
            ) from e

    # ========================================================================
    # Action Type Handlers
    # ========================================================================

    async def _execute_loop(
        self, action: Action, typed_config: LoopActionConfig
    ) -> ActionOutcome:
        """Execute LOOP action.

        Args:
            action: Action model
            typed_config: Validated LoopActionConfig

        Returns:
            How the loop ended
        """
        logger.info(
            f"Executing LOOP action: type={typed_config.loop_type}, "
            f"max_iterations={typed_config.max_iterations}"
        )
        self._tolerant = typed_config.break_on_error is False
        result = await self._executor.execute_loop(action)

        errors = result["errors"]
        if self._tolerant:
            tolerated = [e for e in errors if e.get("goes_on")]
            self._tolerated += [
                {"action_id": e["action_id"], "error": e["message"]} for e in tolerated
            ]
            errors = [e for e in errors if not e.get("goes_on")]
        return self._finish(
            action,
            result["success"],
            errors,
            {
                "iterations_completed": result["iterations_completed"],
                "stopped_early": result["stopped_early"],
                "loop_type": result["loop_type"],
            },
            # Ending the loop is a failure of its own
            goes_on=not typed_config.break_on_error,
        )

    async def _execute_if(
        self, action: Action, typed_config: IfActionConfig
    ) -> ActionOutcome:
        """Execute IF action.

        Args:
            action: Action model
            typed_config: Validated IfActionConfig

        Returns:
            How the action ended, with "true" or "false" as its branch
        """
        logger.info("Executing IF action")
        result = await self._executor.execute_if(action)
        branches = {"then": "true", "else": "false"}
        return self._finish(
            action,
            result["success"],
            result["errors"],
            {
                "condition_result": result["condition_result"],
                "branch_taken": result["branch_taken"],
                "actions_executed": result["actions_executed"],
            },
            branch=branches.get(result["branch_taken"]),
        )

    async def _execute_switch(
        self, action: Action, typed_config: SwitchActionConfig
    ) -> ActionOutcome:
        """Execute SWITCH action.

        Args:
            action: Action model
            typed_config: Validated SwitchActionConfig

        Returns:
            How the action ended, with "case_N" or "default" as its branch
        """
        logger.info("Executing SWITCH action")
        result = await self._executor.execute_switch(action)
        case_index = result["case_index"]
        chosen = case_index >= 0 or result["matched_case"] == "default"
        return self._finish(
            action,
            result["success"],
            result["errors"],
            {
                "expression_value": result["expression_value"],
                "matched_case": result["matched_case"],
                "case_index": result["case_index"],
                "actions_executed": result["actions_executed"],
            },
            branch=case_output(case_index) if chosen else None,
        )

    async def _execute_try_catch(
        self, action: Action, typed_config: TryCatchActionConfig
    ) -> ActionOutcome:
        """Execute TRY_CATCH action.

        Args:
            action: Action model
            typed_config: Validated TryCatchActionConfig

        Returns:
            How the action ended
        """
        logger.info("Executing TRY_CATCH action")
        result = await self._executor.execute_try_catch(action)
        return self._finish(
            action,
            result["success"],
            result["errors"],
            {
                "branch_taken": result["branch_taken"],
                "try_actions_executed": result["try_actions_executed"],
                "catch_actions_executed": result["catch_actions_executed"],
                "finally_actions_executed": result["finally_actions_executed"],
                "error_caught": result["error_caught"],
            },
        )

    def _finish(
        self,
        action: Action,
        success: bool,
        errors: list[dict[str, Any]],
        details: dict[str, Any],
        branch: str | None = None,
        goes_on: bool = True,
    ) -> ActionOutcome:
        """Report how the action ended, and build its outcome.

        Args:
            action: Action model
            success: Whether it succeeded
            errors: What made it fail
            details: What else the event tells
            branch: Output that it chose
            goes_on: Whether the run goes on after the action if it went on after
                every failure inside it
        """
        if self._tolerated:
            details = {**details, "tolerated_errors": self._tolerated}
        error = None
        if success:
            self._emit_action_success(action, details)
        else:
            reason = describe_failures(errors)
            error = ActionExecutionError(
                action_type=action.type, reason=reason, action_id=action.id
            )
            self._emit_action_failure(action, reason, {**details, "errors": errors})
        return ActionOutcome(
            success=success,
            error=error,
            branch=branch,
            children=self._children,
            tolerated=tuple(self._tolerated),
            goes_on=bool(goes_on and errors and all(e.get("goes_on") for e in errors)),
        )

    async def _execute_break(
        self, action: Action, typed_config: BreakActionConfig
    ) -> bool:
        """Execute BREAK action.

        Args:
            action: Action model
            typed_config: Validated BreakActionConfig

        Returns:
            True if the action has a condition that is not met

        Raises:
            BreakLoop: To signal loop break
            ActionExecutionError: If there is no loop to signal
        """
        logger.info("Executing BREAK action")

        try:
            # This will raise BreakLoop if condition is met (or no condition)
            await self._executor.execute_break(action)
            # If we get here, the break condition was not met
            logger.debug("BREAK condition not met, continuing")
            return True

        except BreakLoop:
            # Expected exception - re-raise to propagate
            self._require_loop(action)
            self._emit_action_success(
                action,
                {
                    "message": (
                        typed_config.message if typed_config else "Break triggered"
                    )
                },
            )
            raise

    async def _execute_continue(
        self, action: Action, typed_config: ContinueActionConfig
    ) -> bool:
        """Execute CONTINUE action.

        Args:
            action: Action model
            typed_config: Validated ContinueActionConfig

        Returns:
            True if the action has a condition that is not met

        Raises:
            ContinueLoop: To signal iteration skip
            ActionExecutionError: If there is no loop to signal
        """
        logger.info("Executing CONTINUE action")

        try:
            # This will raise ContinueLoop if condition is met (or no condition)
            await self._executor.execute_continue(action)
            # If we get here, the continue condition was not met
            logger.debug("CONTINUE condition not met, continuing")
            return True

        except ContinueLoop:
            # Expected exception - re-raise to propagate
            self._require_loop(action)
            self._emit_action_success(
                action,
                {
                    "message": (
                        typed_config.message if typed_config else "Continue triggered"
                    )
                },
            )
            raise

    def _require_loop(self, action: Action) -> None:
        """Fail a BREAK or CONTINUE that no loop of its workflow encloses."""
        if loop_iterators.get() is None:
            # Without the signal as cause, which would be reported in its place
            raise ActionExecutionError(
                action_type=action.type,
                reason=f"{action.type} is not inside a loop of its workflow",
                action_id=action.id,
            ) from None

    # ========================================================================
    # Nested Actions
    # ========================================================================

    async def _run_action_by_id(self, action_id: str) -> dict[str, Any]:
        """Run a nested action of the configuration.

        Args:
            action_id: Action ID to execute

        Returns:
            Result dictionary with "success", and if it failed "error" and "goes_on"

        Raises:
            BreakLoop, ContinueLoop: For the loop that encloses the action
        """
        action = self._get_action_by_id(action_id)
        if action is None:
            return {
                "success": False,
                "error": "there is no such action",
                "goes_on": self._tolerant
                or self._rules().failure_strategy == "continue",
            }
        try:
            outcome = await self.context.run_action(action)
        except (BreakLoop, ContinueLoop) as signal:
            assert signal.outcome is not None  # Set where it left the action
            self._add_child(action_id, signal.outcome, goes_on=True)
            raise
        goes_on = outcome.success or (
            not outcome.halted
            and (self._tolerant or self._rules().goes_on_after(action, outcome))
        )
        self._add_child(action_id, outcome, goes_on)
        if outcome.success:
            return {"success": True}
        reason = (
            failure_reason(outcome.error) if outcome.error else "it did not succeed"
        )
        return {"success": False, "error": reason, "goes_on": goes_on}

    def _add_child(self, action_id: str, outcome: ActionOutcome, goes_on: bool) -> None:
        self._children[action_id] = ChildRun(outcome, goes_on)
        self._tolerated.extend(outcome.tolerated)

    def _rules(self) -> FailureRules:
        """The rules of the walk, or without one those of the configuration."""
        return active_rules.get() or FailureRules.of(self.context.config)

    def _get_action_by_id(self, action_id: str) -> Action | None:
        """Get action from config by ID.

        Args:
            action_id: Action ID to find

        Returns:
            Action model or None if not found
        """
        # Access action_map through context.config
        if hasattr(self.context.config, "action_map"):
            action_map = self.context.config.action_map
            return action_map.get(action_id)  # type: ignore[no-any-return]
        return None
