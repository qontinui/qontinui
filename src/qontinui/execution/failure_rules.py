"""What a run does after an action failed.

The walk of a workflow and the control-flow actions in it ask the same rules, so a
failure means the same as a step of the workflow and as a step of a loop.
"""

from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qontinui_schemas.config.models.workflow import Connections as SchemaConnections

    from ..action_executors.base import ActionOutcome
    from ..config import Connections


class FailureRules:
    """Decides whether the run goes on after a failed action.

    The first of these that applies decides:
        1. An action that failed or never started when the run was stopped or its time
           was up, or because the timeout of an action around it was over, ends the run.
        2. The action has an error connection: the run goes on there.
        3. The action's own continueOnError.
        4. The failure is that of actions inside it, and the run went on after each
           of them: it goes on after this one too.
        5. The failure strategy: "continue" goes on, all others end the run.
    """

    def __init__(
        self,
        failure_strategy: str = "stop",
        connections: "Connections | SchemaConnections | None" = None,
    ) -> None:
        """Initialize the rules.

        Args:
            failure_strategy: Failure strategy of the configuration
            connections: Connections of the workflow that is run
        """
        self.failure_strategy = failure_strategy
        self.connections = connections

    @classmethod
    def of(
        cls, config: Any, connections: "Connections | SchemaConnections | None" = None
    ) -> "FailureRules":
        """The rules that a configuration sets."""
        settings = getattr(config, "execution_settings", None)
        return cls(settings.failure_strategy if settings else "stop", connections)

    def goes_on_after(self, action: Any, outcome: "ActionOutcome") -> bool:
        """Whether the run goes on after this action failed as it did."""
        if outcome.halted:
            return False
        if self.has_error_connection(action.id):
            return True
        own = _continue_on_error(action)
        if own is not None:
            return own
        return outcome.goes_on or self.failure_strategy == "continue"

    def has_error_connection(self, action_id: str) -> bool:
        """Whether a failure of the action has somewhere of its own to go on."""
        return self.connections is not None and any(
            self.connections.get_connections(action_id, "error")
        )


def _continue_on_error(action: Any) -> bool | None:
    """What the action itself says; a code action can say it in its config too."""
    if action.execution and action.execution.continue_on_error is not None:
        return bool(action.execution.continue_on_error)
    if action.type not in ("CODE_BLOCK", "CUSTOM_FUNCTION"):
        return None
    handling = action.config.get("errorHandling") or action.config.get("error_handling")
    if not isinstance(handling, dict):
        return None
    own = handling.get("continueOnError", handling.get("continue_on_error"))
    return None if own is None else bool(own)


active_rules: ContextVar[FailureRules | None] = ContextVar("active_rules", default=None)
"""Rules of the workflow that is being walked."""
