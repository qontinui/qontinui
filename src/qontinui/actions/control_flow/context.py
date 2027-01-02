"""What the control flow executors share: variables, and a way to run actions."""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from qontinui.actions.data_operations import VariableContext

from .exceptions import BreakLoop, ContinueLoop

logger = logging.getLogger(__name__)

ActionRunner = Callable[[str], Awaitable[dict[str, Any]]]
"""Runs the action with an ID and returns a dictionary.

It has "success", and if the action failed can have "error", why it did, and "goes_on",
whether the actions listed after it still run, without which they do, and "cut_short",
whether a timeout made it fail.
"""


def describe_failures(errors: list[dict[str, Any]]) -> str:
    """Say in one line what the first of these failures is, and how many there are.

    One that a timeout cut short comes first: that is what ended the run of the actions.
    """
    if not errors:
        return "it gave no reason"
    first = next((e for e in errors if e.get("cut_short")), errors[0])
    text = str(first["message"])
    if "action_id" in first:
        text = f"action '{first['action_id']}' failed: {text}"
    return f"{text} (and {len(errors) - 1} more)" if len(errors) > 1 else text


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
        """Run actions in sequence, up to a failure after which the run does not go on.

        Args:
            action_ids: IDs of the actions

        Returns:
            Dictionary containing:
                - actions_executed: Number of actions executed
                - errors: One entry for each action that failed, with "goes_on"

        Raises:
            BreakLoop, ContinueLoop: From an action, with the failures before it
        """
        errors: list[dict[str, Any]] = []
        executed = 0

        for action_id in action_ids:
            logger.debug("Executing action: %s", action_id)
            executed += 1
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
                        "message": str(e) or type(e).__name__,
                        "goes_on": True,
                    }
                )
            else:
                if not result["success"]:
                    logger.warning("Action %s failed", action_id)
                    goes_on = result.get("goes_on", True)
                    error = {
                        "action_id": action_id,
                        "message": result.get("error", "Action failed"),
                        "goes_on": goes_on,
                    }
                    if result.get("cut_short"):
                        error["cut_short"] = True
                    errors.append(error)
                    if not goes_on:
                        break

        return {"actions_executed": executed, "errors": errors}
