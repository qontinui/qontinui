"""Try-catch execution for error handling.

This module provides the TryCatchExecutor class which handles TRY_CATCH
error handling operations with try, catch, and finally blocks.
"""

import logging
from typing import Any

from qontinui.config import Action, TryCatchActionConfig

from .context import ControlFlowContext, describe_failures
from .exceptions import BreakLoop, ContinueLoop

logger = logging.getLogger(__name__)


def _try_block_error(errors: list[dict[str, Any]]) -> dict[str, Any]:
    """The failures of the try actions as the one error that is caught."""
    return {
        "type": "TryBlockError",
        "message": describe_failures(errors),
        "details": errors,
        "goes_on": all(error["goes_on"] for error in errors),
        "cut_short": any(error.get("cut_short") for error in errors),
    }


class TryCatchExecutor:
    """Executor for TRY_CATCH error handling operations.

    This class handles try-catch-finally error handling logic, executing
    try actions and falling back to catch actions on error. Finally actions
    are always executed regardless of success or failure. Error information
    can be captured to a variable for inspection in catch blocks.

    The executor maintains no state between executions.

    Example:
        >>> context = ControlFlowContext(
        ...     VariableContext({"data": None}), run_action
        ... )
        >>> executor = TryCatchExecutor(context)
        >>> try_catch_action = Action(
        ...     id='try-catch-1',
        ...     type='TRY_CATCH',
        ...     config={
        ...         'tryActions': ['risky-action-1'],
        ...         'catchActions': ['error-handler-1'],
        ...         'finallyActions': ['cleanup-1'],
        ...         'errorVariable': 'error'
        ...     }
        ... )
        >>> result = executor.execute_try_catch(try_catch_action)
        >>> print(result['branch_taken'])  # 'try' or 'catch'
    """

    def __init__(self, context: ControlFlowContext) -> None:
        """Initialize the try-catch executor.

        Args:
            context: Variables, and a way to run the nested actions
        """
        self.context = context
        logger.debug("TryCatchExecutor initialized")

    async def execute_try_catch(
        self, action: Action, config: TryCatchActionConfig
    ) -> dict[str, Any]:
        """Execute a TRY_CATCH action (error handling).

        Executes the try actions and falls back to catch actions if an error
        occurs. Finally actions are executed regardless of success or failure.
        Returns detailed execution statistics including which branch was taken
        and how many actions were executed.

        Args:
            action: The TRY_CATCH action to execute
            config: Validated TRY_CATCH action configuration

        Returns:
            Dictionary containing:
                - success: Whether execution succeeded overall
                - branch_taken: 'try' or 'catch'
                - try_actions_executed: Number of try actions executed
                - catch_actions_executed: Number of catch actions executed
                - finally_actions_executed: Number of finally actions executed
                - error_caught: Error information if an error was caught
                - errors: List of errors encountered (if any)
                - action_id: ID of the action executed

        Raises:
            BreakLoop, ContinueLoop: From the actions, once the finally actions ran.
                All other exceptions are caught and handled
        """
        logger.info("Executing TRY_CATCH (action_id=%s)", action.id)

        result: dict[str, Any] = {
            "success": True,
            "branch_taken": None,
            "try_actions_executed": 0,
            "catch_actions_executed": 0,
            "finally_actions_executed": 0,
            "error_caught": None,
            "errors": [],
            "action_id": action.id,
        }

        error_caught = None
        loop_signal: BreakLoop | ContinueLoop | None = None

        # Execute try block
        try:
            logger.debug("Executing TRY block with %d actions", len(config.try_actions))
            try_result = await self.context.run_actions(config.try_actions)
            result["try_actions_executed"] = try_result["actions_executed"]

            # Check if try block had errors
            if try_result["errors"]:
                # Treat errors in try block as caught errors
                error_caught = _try_block_error(try_result["errors"])
                result["branch_taken"] = "catch"
                logger.debug("TRY block had errors, executing CATCH block")
            else:
                result["branch_taken"] = "try"
                logger.debug("TRY block succeeded")

        except (BreakLoop, ContinueLoop) as e:
            loop_signal = e
            if e.errors:
                # Caught here, before the signal goes on to the loop
                error_caught = _try_block_error(e.errors)
                e.errors = []

        except Exception as e:
            # Unexpected exception during try block execution
            logger.warning("TRY block raised exception: %s", str(e), exc_info=True)
            error_caught = {
                "type": type(e).__name__,
                "message": str(e),
            }
            result["branch_taken"] = "catch"

        # Execute catch block if an error was caught
        if error_caught and config.catch_actions:
            # Set error variable if specified
            if config.error_variable:
                self.context.variables.set(config.error_variable, error_caught)
                logger.debug(
                    "Set error variable '%s' = %s", config.error_variable, error_caught
                )

            try:
                logger.debug(
                    "Executing CATCH block with %d actions", len(config.catch_actions)
                )
                catch_result = await self.context.run_actions(config.catch_actions)
                result["catch_actions_executed"] = catch_result["actions_executed"]
                result["error_caught"] = error_caught

                # Propagate catch errors to main errors list
                if errors := catch_result["errors"]:
                    if error_caught.get("cut_short"):
                        # Else the error would not say what the timeout ended
                        caught = error_caught["message"]
                        message = f"{caught}; catchActions: {describe_failures(errors)}"
                        errors = [{**error_caught, "message": message}]
                    result["errors"].extend(errors)
                    result["success"] = False

            except (BreakLoop, ContinueLoop) as e:
                loop_signal = e
                result["errors"].extend(e.errors)

            except Exception as e:
                # Unexpected exception during catch block execution
                logger.error("CATCH block raised exception: %s", str(e), exc_info=True)
                result["success"] = False
                if isinstance(result["errors"], list):
                    result["errors"].append(
                        {
                            "type": "CatchBlockError",
                            "message": f"Catch block failed: {str(e)}",
                        }
                    )

        elif error_caught:
            # Error occurred but no catch block defined
            logger.debug("Error occurred but no CATCH block defined")
            result["error_caught"] = error_caught
            result["success"] = False
            if isinstance(result["errors"], list):
                result["errors"].append(error_caught)

        # Execute finally block (always executed)
        if config.finally_actions:
            running = self.context.action_context
            limit_around = running.finally_limit if running else None
            if running:
                running.finally_limit = running.waits_until
            try:
                logger.debug(
                    "Executing FINALLY block with %d actions",
                    len(config.finally_actions),
                )
                finally_result = await self.context.run_actions(
                    config.finally_actions
                )
                result["finally_actions_executed"] = finally_result["actions_executed"]

                if finally_result["errors"]:
                    for error in finally_result["errors"]:
                        # Only the finally actions themselves go on after a timeout
                        error["goes_on"] &= not error.get("cut_short")
                    result["errors"].extend(finally_result["errors"])
                    result["success"] = False

            except (BreakLoop, ContinueLoop) as e:
                loop_signal = e
                result["errors"].extend(e.errors)

            except Exception as e:
                # Unexpected exception during finally block execution
                logger.error(
                    "FINALLY block raised exception: %s", str(e), exc_info=True
                )
                if isinstance(result["errors"], list):
                    result["errors"].append(
                        {
                            "type": "FinallyBlockError",
                            "message": f"Finally block failed: {str(e)}",
                        }
                    )
                # Finally failures always mark as failed
                result["success"] = False

            finally:
                if running:
                    running.finally_limit = limit_around

        if loop_signal is not None:
            # Every failure that no CATCH handled, whichever block sent the signal
            loop_signal.errors = [
                {"action_id": action.id, **e} for e in result["errors"]
            ]
            raise loop_signal
        return result
