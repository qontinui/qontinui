"""Whether a run of a workflow meets the workflow's success criterion.

A workflow without one succeeds if every action that ran did. A success criterion takes
the place of that rule: a run that meets it succeeds although actions failed, and one
that does not fails although none did.
"""

import ast
import logging
from collections.abc import Callable, Collection
from types import CodeType
from typing import TYPE_CHECKING, Any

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

_MAX_EXPRESSION_LENGTH = 1000

_NUMBER, _BOOL, _TEXT, _NAMES, _ANYTHING = "number", "bool", "text", "names", "anything"
_NUMERIC = {_NUMBER, _BOOL}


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
        "matches": range(matches),
        "states_reached": states,
        "states": states,
        "checkpoints_passed": checkpoints[0],
        "checkpoints": checkpoints[0],
        "checkpoints_failed": checkpoints[1],
    }


class _ExpressionCheck:
    """Finds out what an expression gives, and refuses one that could do harm.

    An expression can compare and combine numbers, texts and sets of names. Only numbers
    can be calculated with, so no value of an expression can grow large.
    """

    def __init__(self) -> None:
        self.names: set[str] = set()
        """Names of the values that the expression reads."""

    def kind_of(self, node: ast.AST) -> str:
        """What kind of value a part of the expression gives.

        Raises:
            ValueError: If it does what is not allowed, reads a value that there is not,
                or could only fail
        """
        match node:
            case ast.Constant(value=bool()):
                return _BOOL
            case ast.Constant(value=int() | float()):
                return _NUMBER
            case ast.Constant(value=str()):
                return _TEXT
            case ast.Name(id="matches"):
                raise ValueError("only the number of the matches is known: use len(matches)")
            case ast.Name(id=name):
                return self._read(name)
            case ast.Call(func=ast.Name(id="len"), args=[ast.Name(id="matches")], keywords=[]):
                self._read("matches")
                return _NUMBER
            case ast.Call(func=ast.Name(id="len"), args=[counted], keywords=[]):
                if self.kind_of(counted) not in (_TEXT, _NAMES):
                    raise ValueError(f"{ast.unparse(counted)} has no len()")
                return _NUMBER
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                self.kind_of(operand)
                return _BOOL
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return self._calculated(operand)
            case ast.BinOp(op=ast.Add() | ast.Sub() | ast.Mult() | ast.Div() | ast.Mod()):
                return self._calculated(node.left, node.right)
            case ast.BoolOp(values=values):
                kinds = {self.kind_of(value) for value in values}
                if kinds == _NUMERIC:
                    return _NUMBER
                return kinds.pop() if len(kinds) == 1 else _ANYTHING
            case ast.Compare(left=left, ops=ops, comparators=comparators):
                kinds_in_order = [self.kind_of(part) for part in (left, *comparators)]
                for op, *pair in zip(ops, kinds_in_order, kinds_in_order[1:], strict=False):
                    self._refuse_senseless(op, *pair)
                return _BOOL
        used = node.op if isinstance(node, ast.BinOp | ast.UnaryOp) else node
        raise ValueError(f"it uses {type(used).__name__}, which is not allowed")

    def _read(self, name: str) -> str:
        known = _expression_values(None)
        if name not in known:
            raise ValueError(f"it uses {name}, but there is only {', '.join(known)}")
        self.names.add(name)
        return _NAMES if isinstance(known[name], set) else _NUMBER

    def _calculated(self, *operands: ast.expr) -> str:
        for operand in operands:
            if self.kind_of(operand) not in _NUMERIC:
                raise ValueError(f"{ast.unparse(operand)} is no number to calculate with")
        return _NUMBER

    @staticmethod
    def _refuse_senseless(op: ast.cmpop, left: str, right: str) -> None:
        if isinstance(op, ast.Eq | ast.NotEq):
            return
        if isinstance(op, ast.In | ast.NotIn):
            if left != _TEXT or right not in (_TEXT, _NAMES):
                raise ValueError(f"it asks whether {left} is in {right}")
        elif isinstance(op, ast.Is | ast.IsNot):
            raise ValueError(f"it uses {type(op).__name__}, which is not allowed")
        elif {left, right} - _NUMERIC and (left != right or left == _ANYTHING):
            raise ValueError(f"it compares the size of {left} and {right}")


def _compiled(expression: str) -> tuple[CodeType, set[str]]:
    """Compile a custom expression that can do no harm and gives True or False.

    Returns:
        The code, and the names of the values it reads

    Raises:
        ValueError: If it is no such expression
    """
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError(
            f"it is {len(expression)} characters long, and {_MAX_EXPRESSION_LENGTH} are allowed"
        )
    try:
        parsed = ast.parse(expression.strip(), mode="eval")
        check = _ExpressionCheck()
        if check.kind_of(parsed.body) != _BOOL:
            raise ValueError("it must give True or False, as a comparison does")
        return compile(parsed, "<custom_expression>", "eval"), check.names
    except SyntaxError as e:
        raise ValueError(f"it is no Python expression: {e}") from e
    except (RecursionError, MemoryError) as e:
        raise ValueError("it is nested too deeply") from e


def names_of(action: Any) -> set[str]:
    """The names by which a success criterion can ask for an action."""
    # The model of qontinui_schemas has no expectations
    expectations = getattr(action, "expectations", None)
    return {action.name, expectations and expectations.checkpoint_name} - {None, ""}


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
        which = f"'{criterion.custom_expression}'"
        try:
            code, names = _compiled(criterion.custom_expression)
            values = _expression_values(state)
            shown = {
                name: sorted(value) if isinstance(value, set) else value
                for name, value in values.items()
                if name in names and name != "matches"
            }
            if "matches" in names:
                shown["len(matches)"] = state.match_count
            if shown:
                which += " with " + ", ".join(f"{name} = {value}" for name, value in shown.items())
            result: bool = eval(code, {"__builtins__": {}, "len": len}, values)
        except Exception as e:
            return False, f"{which} failed: {type(e).__name__}: {e}"
        return result, f"{which} is {result}"


def unmet_criterion(criterion: SuccessCriteria, state: "ExecutionState") -> str | None:
    """Why a run did not meet a success criterion.

    A run that ended early does not meet any, because what it would still have done is
    unknown.

    Args:
        criterion: Success criterion that refusals() has nothing against
        state: What happened in the run

    Returns:
        A sentence that names the criterion, or None if it is met
    """
    met, reason = SuccessCriteriaEvaluator().evaluate(criterion, state)
    if met and state.ended_early:
        met, reason = False, "the run ended before all of it was done"
    logger.info(f"Success criterion '{criterion.type}' met: {met} ({reason})")
    if met:
        return None
    described = f" ({criterion.description})" if criterion.description else ""
    return f"success criterion '{criterion.type}'{described} is not met: {reason}"


def refusals(workflow: Any, state_names: Collection[str] | None = None) -> list[str]:
    """Name the expectations of a workflow and its actions that no run could check.

    Args:
        workflow: The workflow
        state_names: Names of all states, or None if they are not known here

    Returns:
        One sentence for each expectation that is refused
    """
    problems = [problem for action in workflow.actions for problem in _action_problems(action)]
    # The model of qontinui_schemas has no expectations
    expectations = getattr(workflow, "expectations", None)
    if expectations is None:
        return problems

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
    problems += [f"expectations.{name} is not supported" for name in asked]

    if (criterion := expectations.success_criteria) is not None:
        problems += [
            f"success criterion '{criterion.type}' cannot be checked: {reason}"
            for reason in _criterion_problems(criterion, workflow, state_names)
        ]
    return problems


_INSTEAD = {
    "is_terminal_on_failure": "continueOnError: false in the execution settings of the action",
    "max_retries": "retryCount in the execution settings of the action",
    "capture_checkpoint_after": "checkpoint_name alone, which makes the action a checkpoint",
}
"""What the library has for an expectation of an action that it does not support."""


def _action_problems(action: Any) -> list[str]:
    # The model of qontinui_schemas has no expectations
    expectations = getattr(action, "expectations", None)
    if expectations is None:
        return []
    asked = [
        name
        for name in type(expectations).model_fields
        # A delay between retries asks for nothing without retries
        if name not in ("checkpoint_name", "retry_delay_ms")
        and (value := getattr(expectations, name)) is not None
        # The editor leaves these when nothing is asked for; no duration at all is a limit
        and (value or name == "max_duration_ms")
    ]
    return [
        f"action '{action.id}': expectations.{name} is not supported"
        + (f"; use {_INSTEAD[name]}" if name in _INSTEAD else "")
        for name in asked
    ]


def _shortened(expression: str) -> str:
    return expression if len(expression) <= 100 else expression[:100] + "..."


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
        actions = {name for action in workflow.actions for name in names_of(action)}
        return [
            f"the workflow has no action with the name or the checkpoint name '{name}'"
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
            _compiled(criterion.custom_expression)
        except ValueError as e:
            return [f"'{_shortened(criterion.custom_expression)}': {e}"]
    return []
