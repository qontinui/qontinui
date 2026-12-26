"""Condition evaluation for control flow operations.

This module provides the ConditionEvaluator class which evaluates various types
of conditions used in control flow operations (IF, WHILE, BREAK, CONTINUE).
"""

import logging
import re
from typing import Any

from qontinui.actions.data_operations.evaluator import SafeEvaluator
from qontinui.config import ConditionConfig
from qontinui.orchestration.execution_context import ExecutionContext

logger = logging.getLogger(__name__)


def compare_values(actual: Any, operator: str, expected: Any) -> bool:
    """Compare two values using the specified operator.

    Supports standard comparison operators (==, !=, >, <, >=, <=) as well as
    special operators:
    - contains: Check if expected is in actual (for strings/lists)
    - matches: Check if actual matches expected regex pattern

    Args:
        actual: Actual value to compare
        operator: Comparison operator string
        expected: Expected value to compare against

    Returns:
        Result of comparison as boolean

    Raises:
        ValueError: If operator is unknown or comparison is invalid for the types
    """
    try:
        if operator == "==":
            return actual == expected  # type: ignore[no-any-return]
        elif operator == "!=":
            return actual != expected  # type: ignore[no-any-return]
        elif operator == ">":
            return actual > expected  # type: ignore[no-any-return]
        elif operator == "<":
            return actual < expected  # type: ignore[no-any-return]
        elif operator == ">=":
            return actual >= expected  # type: ignore[no-any-return]
        elif operator == "<=":
            return actual <= expected  # type: ignore[no-any-return]
        elif operator == "contains":
            return expected in actual
        elif operator == "matches":
            pattern = str(expected)
            text = str(actual)
            return bool(re.match(pattern, text))
        else:
            raise ValueError(f"Unknown operator: {operator}")

    except TypeError as e:
        logger.error(
            "Type error comparing values: %s %s %s - %s",
            actual,
            operator,
            expected,
            str(e),
        )
        raise ValueError(
            f"Cannot compare {type(actual).__name__} and {type(expected).__name__} "
            f"with operator '{operator}'"
        ) from e


class ConditionEvaluator:
    """Evaluates conditions for control flow operations.

    This class handles evaluation of multiple condition types including:
    - variable: Compare variable values with operators
    - expression: Evaluate Python expressions
    - image_exists: Check if an image is found on screen
    - image_vanished: Check if an image is NOT found on screen
    - text_exists: Check if text is found on screen

    The evaluator uses an ExecutionContext to access variables and maintain
    execution state during condition evaluation.

    Example:
        >>> context = ExecutionContext({"counter": 5})
        >>> evaluator = ConditionEvaluator(context)
        >>> condition = ConditionConfig(
        ...     type="variable",
        ...     variable_name="counter",
        ...     operator=">",
        ...     expected_value=3
        ... )
        >>> result = await evaluator.evaluate_condition(condition)
        >>> print(result)  # True
    """

    def __init__(
        self, context: ExecutionContext, action_context: Any | None = None
    ) -> None:
        """Initialize the condition evaluator.

        Args:
            context: ExecutionContext providing variable access and state management
            action_context: Execution context of the action executors, which image
                conditions search with
        """
        self.context = context
        self.action_context = action_context
        logger.debug("ConditionEvaluator initialized with context")

    async def evaluate_condition(self, condition: ConditionConfig) -> bool:
        """Evaluate a condition and return boolean result.

        Supports multiple condition types:
        - image_exists: Check if image is found on screen
        - image_vanished: Check if image is NOT found on screen
        - text_exists: Check if text is found on screen
        - variable: Compare variable value
        - expression: Evaluate Python expression

        Args:
            condition: Condition configuration specifying type and parameters

        Returns:
            True if condition is met, False otherwise

        Raises:
            ValueError: If condition type is unknown or configuration is invalid
            VisualSearchError: If the screen could not be searched for an image
                or a text
        """
        logger.debug("Evaluating condition: type=%s", condition.type)

        if condition.type == "variable":
            return self._evaluate_variable_condition(condition)

        elif condition.type == "expression":
            return self._evaluate_expression_condition(condition)

        elif condition.type == "image_exists":
            return await self._evaluate_image_exists_condition(condition)

        elif condition.type == "image_vanished":
            return not await self._evaluate_image_exists_condition(condition)

        elif condition.type == "text_exists":
            return await self._evaluate_text_exists_condition(condition)

        else:
            raise ValueError(f"Unknown condition type: {condition.type}")

    def _evaluate_variable_condition(self, condition: ConditionConfig) -> bool:
        """Evaluate a variable-based condition.

        Compares a variable's value against an expected value using a specified
        operator. Supports standard comparison operators and special operators
        like 'contains' and 'matches'.

        Args:
            condition: Condition configuration with variable_name, operator,
                      and expected_value

        Returns:
            Boolean result of the comparison

        Raises:
            ValueError: If variable_name is not specified
        """
        if not condition.variable_name:
            raise ValueError("Variable condition requires 'variable_name'")

        var_name = condition.variable_name
        if not self.context.has_variable(var_name):
            logger.warning(
                "Variable '%s' not found in context, treating as None", var_name
            )
            var_value = None
        else:
            var_value = self.context.get_variable(var_name)

        expected = condition.expected_value
        operator = condition.operator or "=="

        logger.debug(
            "Variable condition: %s %s %s (actual=%s)",
            var_name,
            operator,
            expected,
            var_value,
        )

        return compare_values(var_value, operator, expected)

    def _evaluate_expression_condition(self, condition: ConditionConfig) -> bool:
        """Evaluate a Python expression condition.

        Executes a Python expression in a restricted context with access to
        workflow variables. The expression should return a truthy/falsy value.

        Uses SafeEvaluator which performs AST-based whitelist validation before
        evaluation, blocking dangerous operations (imports, file I/O, exec, etc.).

        SECURITY NOTE:
        Designed for TRUSTED INPUT ONLY (automation scripts written by developers).
        Do not use with user-provided input from web forms, APIs, or CLI arguments.
        For untrusted scenarios, run Qontinui in isolated containers/VMs.

        See docs/SECURITY.md for the full security model.

        Args:
            condition: Condition configuration with expression string

        Returns:
            Boolean result of expression evaluation

        Raises:
            ValueError: If expression is not specified or evaluation fails
        """
        if not condition.expression:
            raise ValueError("Expression condition requires 'expression'")

        expression = condition.expression
        logger.debug("Evaluating expression: %s", expression)

        # Create evaluation context with both namespaced and direct variable access
        variables = self.context.variables
        eval_context = {"variables": variables, **variables}

        # SafeEvaluator surfaces a mix of error types (ValueError for unsafe ops /
        # empty input / unknown names / arithmetic failures, SyntaxError for
        # malformed Python). Normalise them into a single ValueError with a
        # consistent "Invalid expression" prefix so callers get a uniform error
        # surface regardless of which underlying failure was hit.
        try:
            result = SafeEvaluator.safe_eval(expression, eval_context)
        except (ValueError, SyntaxError) as e:
            raise ValueError(f"Invalid expression: {e}") from e
        except Exception as e:  # NameError, ZeroDivisionError, TypeError, etc.
            raise ValueError(f"Invalid expression: {e}") from e

        logger.debug("Expression result: %s", result)
        return bool(result)

    async def _evaluate_image_exists_condition(
        self, condition: ConditionConfig
    ) -> bool:
        """Evaluate image-exists condition by the search FIND and CLICK use.

        Args:
            condition: Condition configuration with the ID of an image or StateImage

        Returns:
            True if image found, False if it is not on screen

        Raises:
            ValueError: If image_id is not specified, there is no action context,
                or the image has no file to search for
            VisualSearchError: If the search failed, so whether the image is on
                screen is unknown
        """
        if not condition.image_id:
            raise ValueError("Image condition requires 'image_id'")
        if self.action_context is None:
            raise ValueError(
                f"Image condition on '{condition.image_id}' requires an action "
                "context to search with"
            )

        # Import here to avoid circular dependencies
        from ...action_executors.target_resolver import TargetResolver
        from ...config import ImageTarget

        result = await TargetResolver(self.action_context).locate(
            ImageTarget(type="image", image_ids=[condition.image_id])
        )
        exists = result is not None and result.success
        logger.debug(
            "Image exists check result: image_id=%s, exists=%s",
            condition.image_id,
            exists,
        )
        return exists

    async def _evaluate_text_exists_condition(self, condition: ConditionConfig) -> bool:
        """Evaluate text-exists condition by the search FIND and CLICK use.

        Args:
            condition: Condition configuration with text to search for

        Returns:
            True if text found, False if it is not on screen

        Raises:
            ValueError: If text is not specified, or there is no action context
            VisualSearchError: If the search failed, so whether the text is on
                screen is unknown
        """
        if not condition.text:
            raise ValueError("Text condition requires 'text'")
        if self.action_context is None:
            raise ValueError(
                f"Text condition on '{condition.text}' requires an action "
                "context to search with"
            )

        # Import here to avoid circular dependencies
        from ...action_executors.target_resolver import TargetResolver
        from ...config import TextTarget

        result = await TargetResolver(self.action_context).locate(
            TextTarget(text=condition.text)
        )
        exists = result is not None and result.success
        logger.debug(
            "Text exists check result: text=%s, exists=%s", condition.text, exists
        )
        return exists
