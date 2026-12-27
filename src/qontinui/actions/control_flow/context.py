"""What the control flow executors share: variables, and a way to run actions."""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from qontinui.actions.data_operations import VariableContext

from .exceptions import BreakLoop, ContinueLoop

logger = logging.getLogger(__name__)

ActionRunner = Callable[[str], Awaitable[dict[str, Any]]]
"""Runs the action with an ID: {"success": bool}, with an "error" if it failed."""


@dataclass(frozen=True)
class ControlFlowContext:
    """Shared context of the control flow executors.

    Attributes:
        variables: The variables of the run. The nested actions change the same
            object, so a condition always reads the current values.
        execute_action: Runs a nested action by its ID
        action_context: Execution context of the action executors, which searches
            of the screen use. Without it they raise.
    """

    variables: VariableContext
    execute_action: ActionRunner
    action_context: Any | None = None

    async def run_actions(self, action_ids: list[str]) -> dict[str, Any]:
        """Run actions in sequence; a failed one does not keep the next from running.

        Args:
            action_ids: IDs of the actions

        Returns:
            Dictionary containing:
                - actions_executed: Number of actions executed
                - errors: One entry for each action that failed

        Raises:
            BreakLoop, ContinueLoop: From an action, with the failures before it
        """
        errors: list[dict[str, Any]] = []

        for action_id in action_ids:
            logger.debug("Executing action: %s", action_id)
            try:
                result = await self.execute_action(action_id)
            except (BreakLoop, ContinueLoop) as e:
                e.errors = [*errors, *e.errors]
                raise
            except Exception as e:
                logger.error("Action %s raised: %s", action_id, e, exc_info=True)
                errors.append(
                    {
                        "action_id": action_id,
                        "type": type(e).__name__,
                        "message": str(e),
                    }
                )
            else:
                if not result["success"]:
                    logger.warning("Action %s failed", action_id)
                    errors.append(
                        {
                            "action_id": action_id,
                            "message": result.get("error", "Action failed"),
                        }
                    )

        return {"actions_executed": len(action_ids), "errors": errors}
