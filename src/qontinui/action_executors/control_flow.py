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
    inside_loop,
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
from .base import ActionExecutorBase, ExecutionContext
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
        logger.debug("ControlFlowExecutorAdapter initialized")

    def get_supported_action_types(self) -> list[str]:
        """Get list of control flow action types this executor handles.

        Returns:
            List containing: LOOP, IF, SWITCH, TRY_CATCH, BREAK, CONTINUE
        """
        return ["LOOP", "IF", "SWITCH", "TRY_CATCH", "BREAK", "CONTINUE"]

    async def execute(self, action: Action, typed_config: Any) -> bool:
        """Execute control flow action with validated configuration.

        Args:
            action: Pydantic Action model with type, config, etc.
            typed_config: Type-specific validated configuration object

        Returns:
            True if action succeeded, False otherwise

        Raises:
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

        except (BreakLoop, ContinueLoop):
            # Let control flow exceptions propagate
            # These are part of normal loop control flow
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
    ) -> bool:
        """Execute LOOP action.

        Args:
            action: Action model
            typed_config: Validated LoopActionConfig

        Returns:
            True if loop completed successfully
        """
        logger.info(
            f"Executing LOOP action: type={typed_config.loop_type}, "
            f"max_iterations={typed_config.max_iterations}"
        )

        try:
            result = await self._executor.execute_loop(action)

            # Check success
            if result.get("success"):
                self._emit_action_success(
                    action,
                    {
                        "iterations_completed": result.get("iterations_completed", 0),
                        "stopped_early": result.get("stopped_early", False),
                        "loop_type": result.get("loop_type"),
                    },
                )
                return True
            else:
                self._emit_action_failure(
                    action,
                    "Loop execution failed",
                    {
                        "iterations_completed": result.get("iterations_completed", 0),
                        "errors": result.get("errors", []),
                    },
                )
                return False

        except Exception as e:
            logger.error(f"Loop execution failed: {e}")
            self._emit_action_failure(action, str(e))
            return False

    async def _execute_if(self, action: Action, typed_config: IfActionConfig) -> bool:
        """Execute IF action.

        Args:
            action: Action model
            typed_config: Validated IfActionConfig

        Returns:
            True if condition evaluation and branch execution succeeded
        """
        logger.info("Executing IF action")

        try:
            result = await self._executor.execute_if(action)

            # Check success
            if result.get("success"):
                self._emit_action_success(
                    action,
                    {
                        "condition_result": result.get("condition_result"),
                        "branch_taken": result.get("branch_taken"),
                        "actions_executed": result.get("actions_executed", 0),
                    },
                )
                return True
            else:
                self._emit_action_failure(
                    action,
                    "IF execution failed",
                    {
                        "condition_result": result.get("condition_result"),
                        "errors": result.get("errors", []),
                    },
                )
                return False

        except (BreakLoop, ContinueLoop):
            raise

        except Exception as e:
            logger.error(f"IF execution failed: {e}")
            self._emit_action_failure(action, str(e))
            return False

    async def _execute_switch(
        self, action: Action, typed_config: SwitchActionConfig
    ) -> bool:
        """Execute SWITCH action.

        Args:
            action: Action model
            typed_config: Validated SwitchActionConfig

        Returns:
            True if switch evaluation and branch execution succeeded
        """
        logger.info("Executing SWITCH action")

        try:
            result = await self._executor.execute_switch(action)

            # Check success
            if result.get("success"):
                self._emit_action_success(
                    action,
                    {
                        "expression_value": result.get("expression_value"),
                        "matched_case": result.get("matched_case"),
                        "case_index": result.get("case_index"),
                        "actions_executed": result.get("actions_executed", 0),
                    },
                )
                return True
            else:
                self._emit_action_failure(
                    action,
                    "SWITCH execution failed",
                    {
                        "expression_value": result.get("expression_value"),
                        "errors": result.get("errors", []),
                    },
                )
                return False

        except (BreakLoop, ContinueLoop):
            raise

        except Exception as e:
            logger.error(f"SWITCH execution failed: {e}")
            self._emit_action_failure(action, str(e))
            return False

    async def _execute_try_catch(
        self, action: Action, typed_config: TryCatchActionConfig
    ) -> bool:
        """Execute TRY_CATCH action.

        Args:
            action: Action model
            typed_config: Validated TryCatchActionConfig

        Returns:
            True if execution succeeded overall
        """
        logger.info("Executing TRY_CATCH action")

        try:
            result = await self._executor.execute_try_catch(action)

            # Check success
            if result.get("success"):
                self._emit_action_success(
                    action,
                    {
                        "branch_taken": result.get("branch_taken"),
                        "try_actions_executed": result.get("try_actions_executed", 0),
                        "catch_actions_executed": result.get(
                            "catch_actions_executed", 0
                        ),
                        "finally_actions_executed": result.get(
                            "finally_actions_executed", 0
                        ),
                        "error_caught": result.get("error_caught"),
                    },
                )
                return True
            else:
                self._emit_action_failure(
                    action,
                    "TRY_CATCH execution failed",
                    {
                        "branch_taken": result.get("branch_taken"),
                        "error_caught": result.get("error_caught"),
                        "errors": result.get("errors", []),
                    },
                )
                return False

        except (BreakLoop, ContinueLoop):
            raise

        except Exception as e:
            logger.error(f"TRY_CATCH execution failed: {e}")
            self._emit_action_failure(action, str(e))
            return False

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
        if not inside_loop.get():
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
            Result dictionary with "success", and "error" if there is no such action

        Raises:
            BreakLoop, ContinueLoop: For the loop that encloses the action
        """
        action = self._get_action_by_id(action_id)
        if action is None:
            return {"success": False, "error": f"Action not found: {action_id}"}
        return {"success": await self.context.execute_action(action)}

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
