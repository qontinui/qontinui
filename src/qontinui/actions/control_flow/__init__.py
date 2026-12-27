"""Control flow actions: LOOP, IF, SWITCH, TRY_CATCH, BREAK and CONTINUE.

ControlFlowExecutor runs them all through one specialized executor each, which share
a ControlFlowContext: the variables of the run, and a way to run nested actions.
"""

from typing import Any

from qontinui.actions.data_operations import VariableContext
from qontinui.config import Action, get_typed_config

from .condition_evaluator import ConditionEvaluator
from .conditional_executor import ConditionalExecutor
from .context import ActionRunner, ControlFlowContext, describe_failures
from .exceptions import BreakLoop, ContinueLoop, loop_iterators
from .flow_control_executor import FlowControlExecutor
from .loop_executor import LoopExecutor
from .switch_executor import SwitchExecutor, case_output
from .try_catch_executor import TryCatchExecutor

__all__ = [
    "ActionRunner",
    "ControlFlowContext",
    "ControlFlowExecutor",
    "BreakLoop",
    "ContinueLoop",
    "loop_iterators",
    "LoopExecutor",
    "ConditionalExecutor",
    "FlowControlExecutor",
    "TryCatchExecutor",
    "ConditionEvaluator",
    "SwitchExecutor",
    "case_output",
    "describe_failures",
]


class ControlFlowExecutor:
    """Runs LOOP, IF, SWITCH, TRY_CATCH, BREAK and CONTINUE actions.

    The variables live in one VariableContext, which the nested actions change
    directly: conditions and expressions always see the current values.

    Example:
        >>> async def run_action(action_id: str) -> dict[str, Any]:
        ...     return {"success": True}
        >>> executor = ControlFlowExecutor(run_action)
        >>> loop_action = Action(
        ...     id='loop-1',
        ...     type='LOOP',
        ...     config={
        ...         'loopType': 'FOR',
        ...         'iterations': 10,
        ...         'iteratorVariable': 'i',
        ...         'actions': ['action-1', 'action-2']
        ...     }
        ... )
        >>> result = await executor.execute_loop(loop_action)
    """

    def __init__(
        self,
        action_executor: ActionRunner,
        variables: VariableContext | None = None,
        action_context: Any | None = None,
    ) -> None:
        """Initialize the control flow executor.

        Args:
            action_executor: Runs a nested action by its ID and returns its result
            variables: Variables to read and set, shared with whatever runs the
                       nested actions. If None, starts with an empty context.
            action_context: Execution context of the action executors, which image
                           conditions and match collections search with. If None,
                           they raise.
        """
        self.variables = variables if variables is not None else VariableContext()
        context = ControlFlowContext(self.variables, action_executor, action_context)

        self._loop_executor = LoopExecutor(context)
        self._conditional_executor = ConditionalExecutor(context)
        self._flow_control_executor = FlowControlExecutor(context)
        self._switch_executor = SwitchExecutor(context)
        self._try_catch_executor = TryCatchExecutor(context)

    async def execute_loop(self, action: Action) -> dict[str, Any]:
        """Execute a LOOP action (FOR, WHILE, or FOREACH).

        Args:
            action: The loop action to execute

        Returns:
            Dictionary containing:
                - success: Whether loop completed successfully
                - iterations_completed: Number of iterations executed
                - stopped_early: Whether loop was broken early
                - errors: List of errors encountered (if any)
                - duration_ms: Total execution time in milliseconds

        Raises:
            ValueError: If loop configuration is invalid
        """
        config = get_typed_config(action)
        return await self._loop_executor.execute_loop(config, action.id)  # type: ignore[arg-type]

    async def execute_if(self, action: Action) -> dict[str, Any]:
        """Execute an IF action (conditional branching).

        Args:
            action: The IF action to execute

        Returns:
            Dictionary containing:
                - success: Whether execution succeeded
                - condition_result: Boolean result of condition evaluation
                - branch_taken: 'then' or 'else'
                - actions_executed: Number of actions executed
                - errors: List of errors encountered (if any)
        """
        config = get_typed_config(action)
        return await self._conditional_executor.execute_if(action, config)  # type: ignore[arg-type]

    async def execute_break(self, action: Action) -> None:
        """Execute a BREAK action (exit loop).

        Args:
            action: The BREAK action to execute

        Raises:
            BreakLoop: Always raises to signal loop break
        """
        await self._flow_control_executor.execute_break(action)

    async def execute_continue(self, action: Action) -> None:
        """Execute a CONTINUE action (skip to next iteration).

        Args:
            action: The CONTINUE action to execute

        Raises:
            ContinueLoop: Always raises to signal iteration skip
        """
        await self._flow_control_executor.execute_continue(action)

    async def execute_switch(self, action: Action) -> dict[str, Any]:
        """Execute a SWITCH action (case-based branching).

        Args:
            action: The SWITCH action to execute

        Returns:
            Dictionary containing:
                - success: Whether execution succeeded
                - expression_value: Result of expression evaluation
                - matched_case: Value of the matched case (or 'default')
                - case_index: Index of matched case (-1 for default)
                - actions_executed: Number of actions executed
                - errors: List of errors encountered (if any)
        """
        config = get_typed_config(action)
        return await self._switch_executor.execute_switch(action, config)  # type: ignore[arg-type]

    async def execute_try_catch(self, action: Action) -> dict[str, Any]:
        """Execute a TRY_CATCH action (error handling).

        Args:
            action: The TRY_CATCH action to execute

        Returns:
            Dictionary containing:
                - success: Whether execution succeeded overall
                - branch_taken: 'try' or 'catch'
                - try_actions_executed: Number of try actions executed
                - catch_actions_executed: Number of catch actions executed
                - finally_actions_executed: Number of finally actions executed
                - error_caught: Error information if an error was caught
                - errors: List of errors encountered (if any)
        """
        config = get_typed_config(action)
        return await self._try_catch_executor.execute_try_catch(action, config)  # type: ignore[arg-type]
