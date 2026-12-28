"""Whether a run of a workflow meets the workflow's success criterion.

A workflow without one succeeds if every action that ran did. A success criterion takes
the place of that rule: a run that meets it succeeds although actions failed, and one
that does not fails although none did.
"""

import ast
import logging
from collections.abc import Callable, Collection
from types import CodeType
from typing import TYPE_CHECKING, Any, cast

from qontinui_schemas.config.models.expectations import (
    AllActionsPassCriteria,
    CheckpointPassedCriteria,
    CustomCriteria,
    MaxFailuresCriteria,
    MinMatchesCriteria,
    RequiredStatesCriteria,
    SuccessCriteria,
)

if TYPE_CHECKING:
    from .execution_state import ExecutionState

logger = logging.getLogger(__name__)

_SAFE_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.Compare,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.And,
    ast.Or,
    ast.Not,
    ast.USub,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Mod,
)


def _expression_values(state: "ExecutionState | None") -> dict[str, Any]:
    """What the names in a custom expression stand for; without a state all is zero."""
    total = passed = failed = skipped = matches = 0
    states: set[str] = set()
    checkpoints: tuple[set[str], set[str]] = (set(), set())
    if state is not None:
        summary = state.get_summary()
        total = summary["total_actions"]
        passed, failed = summary["completed"], summary["failed"]
        skipped = summary["skipped"]
        matches = state.match_count
        states = state.states_reached
        checkpoints = state.named_actions()
    return {
        "total_actions": total,
        "successful_actions": passed,
        "failed_actions": failed,
        "failures": failed,
        "skipped_actions": skipped,
        "match_count": matches,
        # Only their number is known, so an expression can only ask for their len()
        "matches": (None,) * matches,
        "states_reached": states,
        "states": states,
        "checkpoints_passed": checkpoints[0],
        "checkpoints": checkpoints[0],
        "checkpoints_failed": checkpoints[1],
    }


def _is_len_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "len"
        and len(node.args) == 1
        and not node.keywords
    )


def _compiled(expression: str) -> tuple[CodeType, list[str]]:
    """Compile a custom expression that can do no harm.

    Returns:
        The code, and the names of the values it reads

    Raises:
        ValueError: If it is no expression, does what is not allowed, or reads a value
            that there is not
    """
    try:
        parsed = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError) as e:
        raise ValueError(f"it is no Python expression: {e}") from e
    nodes = list(ast.walk(parsed))
    functions = {id(cast(ast.Call, n).func) for n in nodes if _is_len_call(n)}
    for node in nodes:
        if not isinstance(node, _SAFE_NODES) and not _is_len_call(node):
            raise ValueError(f"it uses {type(node).__name__}, which is not allowed")
    known = _expression_values(None)
    names = sorted({n.id for n in nodes if isinstance(n, ast.Name) and id(n) not in functions})
    if unknown := [name for name in names if name not in known]:
        raise ValueError(f"it uses {', '.join(unknown)}, but there is only {', '.join(known)}")
    return compile(parsed, "<custom_expression>", "eval"), names


def _value_of(code: CodeType, values: dict[str, Any]) -> Any:
    return eval(code, {"__builtins__": {}, "len": len}, values)


def _checkpoint_names(criterion: CheckpointPassedCriteria) -> list[str]:
    own = [criterion.checkpoint_name] if criterion.checkpoint_name else []
    return own + [name for name in criterion.checkpoints or [] if name not in own]


class SuccessCriteriaEvaluator:
    """Tells whether a run met a success criterion, and why."""

    def evaluate(self, criterion: SuccessCriteria, state: "ExecutionState") -> tuple[bool, str]:
        """Evaluate a criterion at the end of a run.

        Args:
            criterion: Success criterion that refusals() has nothing against
            state: What happened in the run

        Returns:
            Whether the criterion is met, and what that rests on
        """
        evaluators: dict[type, Callable[[Any, ExecutionState], tuple[bool, str]]] = {
            AllActionsPassCriteria: self._all_actions_pass,
            MinMatchesCriteria: self._min_matches,
            MaxFailuresCriteria: self._max_failures,
            CheckpointPassedCriteria: self._checkpoint_passed,
            RequiredStatesCriteria: self._required_states,
            CustomCriteria: self._custom,
        }
        return evaluators[type(criterion)](criterion, state)

    @staticmethod
    def _all_actions_pass(_: AllActionsPassCriteria, state: "ExecutionState") -> tuple[bool, str]:
        counts = state.get_summary()
        failed, total = counts["failed"], counts["total_actions"]
        if failed:
            return False, f"{failed} of {total} actions failed"
        return True, f"none of the {total} actions failed"

    @staticmethod
    def _min_matches(criterion: MinMatchesCriteria, state: "ExecutionState") -> tuple[bool, str]:
        found, wanted = state.match_count, criterion.min_matches
        return found >= wanted, f"{found} matches were found, and {wanted} are needed"

    @staticmethod
    def _max_failures(criterion: MaxFailuresCriteria, state: "ExecutionState") -> tuple[bool, str]:
        failed, allowed = state.get_summary()["failed"], criterion.max_failures
        return failed <= allowed, f"{failed} actions failed, and {allowed} may"

    @staticmethod
    def _checkpoint_passed(
        criterion: CheckpointPassedCriteria, state: "ExecutionState"
    ) -> tuple[bool, str]:
        passed, failed = state.named_actions()
        problems = [
            f"checkpoint '{name}' {'failed' if name in failed else 'did not run'}"
            for name in _checkpoint_names(criterion)
            if name not in passed
        ]
        return not problems, "; ".join(problems) or "every checkpoint passed"

    @staticmethod
    def _required_states(
        criterion: RequiredStatesCriteria, state: "ExecutionState"
    ) -> tuple[bool, str]:
        missing = [name for name in criterion.required_states if name not in state.states_reached]
        reached = ", ".join(sorted(state.states_reached)) or "none"
        if missing:
            return False, f"not reached: {', '.join(missing)} (reached: {reached})"
        return True, f"every required state was reached (reached: {reached})"

    @staticmethod
    def _custom(criterion: CustomCriteria, state: "ExecutionState") -> tuple[bool, str]:
        code, names = _compiled(criterion.custom_expression)
        values = _expression_values(state)
        shown = {
            name: sorted(value) if isinstance(value, set) else value
            for name, value in values.items()
            if name in names and name != "matches"
        }
        if "matches" in names:
            shown["len(matches)"] = state.match_count
        which = f"'{criterion.custom_expression}' with " + ", ".join(
            f"{name} = {value}" for name, value in shown.items()
        )
        try:
            result = _value_of(code, values)
        except Exception as e:
            return False, f"{which} failed: {type(e).__name__}: {e}"
        if not isinstance(result, bool):
            return False, f"{which} is {result!r}, which is neither True nor False"
        return result, f"{which} is {result}"


def unmet_criterion(criterion: SuccessCriteria, state: "ExecutionState") -> str | None:
    """Why a run did not meet a success criterion.

    A run that a failure or a stop ended early does not meet any, because what it would
    still have done is unknown.

    Args:
        criterion: Success criterion that refusals() has nothing against
        state: What happened in the run

    Returns:
        A sentence that names the criterion, or None if it is met
    """
    met, reason = SuccessCriteriaEvaluator().evaluate(criterion, state)
    if met and state.ended_early:
        met, reason = False, "the run ended before all of its actions had their turn"
    logger.info(f"Success criterion '{criterion.type}' met: {met} ({reason})")
    if met:
        return None
    described = f" ({criterion.description})" if criterion.description else ""
    return f"success criterion '{criterion.type}'{described} is not met: {reason}"


def refusals(workflow: Any, state_names: Collection[str] | None = None) -> list[str]:
    """Name the expectations of a workflow that no run of it could check.

    Args:
        workflow: The workflow
        state_names: Names of all states, or None if they are not known here

    Returns:
        One sentence for each expectation that is refused
    """
    expectations = getattr(workflow, "expectations", None)
    if expectations is None:
        return []

    asked: list[str] = []
    if limits := expectations.global_:
        asked += [
            f"global.{name}"
            for name in type(limits).model_fields
            if (value := getattr(limits, name)) is not None
            # Partial matches are allowed anyway
            and value is not (name == "allow_partial_matches")
        ]
    if defaults := expectations.action_defaults:
        asked += [
            f"action_defaults.{name}"
            for name in type(defaults).model_fields
            # A delay between retries asks for nothing without retries
            if getattr(defaults, name) and name != "retry_delay_ms"
        ]
    asked += [f"checkpoints.{name}" for name in expectations.checkpoints or {}]
    problems = [f"expectations.{name} is not supported" for name in asked]

    if (criterion := expectations.success_criteria) is not None:
        problems += [
            f"success criterion '{criterion.type}' cannot be checked: {reason}"
            for reason in _criterion_problems(criterion, workflow, state_names)
        ]
    return problems


def _criterion_problems(
    criterion: SuccessCriteria, workflow: Any, state_names: Collection[str] | None
) -> list[str]:
    if isinstance(criterion, MinMatchesCriteria) and criterion.min_matches < 0:
        return [f"min_matches is {criterion.min_matches}"]
    if isinstance(criterion, MaxFailuresCriteria) and criterion.max_failures < 0:
        return [f"max_failures is {criterion.max_failures}"]
    if isinstance(criterion, CheckpointPassedCriteria):
        names = _checkpoint_names(criterion)
        if not names:
            return ["it names no checkpoint"]
        actions = {action.name for action in workflow.actions}
        return [
            f"the workflow has no action with the name '{name}'"
            for name in names
            if name not in actions
        ]
    if isinstance(criterion, RequiredStatesCriteria):
        if not criterion.required_states:
            return ["it names no state"]
        if state_names is None:
            return []
        return [
            f"there is no state with the name '{name}'"
            for name in criterion.required_states
            if name not in state_names
        ]
    if isinstance(criterion, CustomCriteria):
        try:
            code, _ = _compiled(criterion.custom_expression)
            _value_of(code, _expression_values(None))
        except (ValueError, TypeError) as e:
            return [f"'{criterion.custom_expression}': {e}"]
        except ArithmeticError:
            return []  # Such as a division by a number that is zero before the run
    return []
