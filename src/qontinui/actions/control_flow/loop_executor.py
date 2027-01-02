"""Loop executor for control flow operations.

This module provides the LoopExecutor class which handles execution of all loop
types (FOR, WHILE, FOREACH) with proper variable management, condition evaluation,
and error handling.
"""

import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from qontinui.config import LoopActionConfig, LoopCollection

from .condition_evaluator import ConditionEvaluator
from .context import ControlFlowContext, describe_failures
from .exceptions import BreakLoop, ContinueLoop, loop_iterators

if TYPE_CHECKING:
    from qontinui.actions.action_result import ActionResult

logger = logging.getLogger(__name__)


def _count(result: dict[str, Any], wanted: int | None) -> str:
    """How many iterations the loop had, of how many if that is known."""
    done = str(result["iterations_completed"])
    return done if wanted is None else f"{done} of {wanted}"


class LoopExecutor:
    """Executor for loop operations (FOR, WHILE, FOREACH).

    This class manages execution of all loop types including:
    - FOR loops: Fixed iteration count
    - WHILE loops: Condition-based iteration
    - FOREACH loops: Iterate over collections

    Iterator variables are set in the local scope. One that a loop around this one
    also counts with has its value back afterwards; any other tells where the loop
    stopped. BREAK and CONTINUE reach the executor as BreakLoop and ContinueLoop.

    Example:
        >>> context = ControlFlowContext(VariableContext(), run_action)
        >>> executor = LoopExecutor(context)
        >>> config = LoopActionConfig(
        ...     loop_type="FOR",
        ...     iterations=10,
        ...     iterator_variable="i",
        ...     actions=["action-1", "action-2"]
        ... )
        >>> result = executor.execute_loop(config)
    """

    def __init__(self, context: ControlFlowContext) -> None:
        """Initialize the loop executor.

        Args:
            context: Variables, and a way to run the nested actions
        """
        self.context = context
        self.action_context = context.action_context
        self.condition_evaluator = ConditionEvaluator(
            context.variables, context.action_context
        )
        logger.debug("LoopExecutor initialized")

    async def execute_loop(
        self, config: LoopActionConfig, action_id: str
    ) -> dict[str, Any]:
        """Execute a LOOP action (FOR, WHILE, or FOREACH).

        Args:
            config: Loop configuration specifying type and parameters
            action_id: ID of the loop action (for logging and results)

        Returns:
            Dictionary containing:
                - success: False if the loop could not run to its end, was ended by
                    an error or cut short by a limit, or if an action in it failed
                    and break_on_error is not False
                - iterations_completed: Number of iterations executed
                - stopped_early: Whether loop was broken early
                - errors: List of errors encountered (if any)
                - duration_ms: Total execution time in milliseconds
                - action_id: The action ID
                - loop_type: The type of loop executed
        """
        logger.info(
            "Starting %s loop (action_id=%s, max_iterations=%s)",
            config.loop_type,
            action_id,
            config.max_iterations,
        )

        errors_list: list[dict[str, Any]] = []
        result: dict[str, Any] = {
            "success": True,
            "iterations_completed": 0,
            "stopped_early": False,
            "errors": errors_list,
            "action_id": action_id,
            "loop_type": config.loop_type,
        }

        start_time = time.time()
        iterator = config.iterator_variable
        around = loop_iterators.get() or frozenset()
        token = loop_iterators.set(around | {iterator} if iterator else around)
        shared = iterator if iterator in around else None
        outer = self.context.variables.get(shared) if shared else None

        try:
            if config.loop_type == "FOR":
                result.update(await self._execute_for_loop(config))
            elif config.loop_type == "WHILE":
                result.update(await self._execute_while_loop(config))
            elif config.loop_type == "FOREACH":
                result.update(await self._execute_foreach_loop(config))
            else:
                raise ValueError(f"Unknown loop type: {config.loop_type}")

        except BreakLoop as e:
            logger.info("Loop broken: %s", e.message)
            result["stopped_early"] = True
            result["break_message"] = e.message
            # Recover the iteration count the inner loop accrued before the
            # break — its partial result dict was never merged (the await
            # raised before result.update() could run).
            result["iterations_completed"] = e.iterations_completed
            errors_list.extend(e.errors)
            is_cut_short = any(error.get("cut_short") for error in e.errors)
            if is_cut_short or (e.errors and config.break_on_error is not False):
                result["success"] = False

        except Exception as e:
            logger.error("Loop could not run: %s", e, exc_info=True)
            result["success"] = False
            is_cut_short = bool(self.action_context and self.action_context.cut_short)
            errors_list.append(
                {
                    "type": type(e).__name__,
                    "message": str(e),
                    "cut_short": is_cut_short,
                }
            )

        finally:
            loop_iterators.reset(token)
            if shared:
                self.context.variables.set(shared, outer)
            end_time = time.time()
            result["duration_ms"] = (end_time - start_time) * 1000

            logger.info(
                "Loop completed: %d iterations, success=%s, stopped_early=%s",
                result["iterations_completed"],
                result["success"],
                result.get("stopped_early", False),
            )

        return result

    @staticmethod
    def _fail(result: dict[str, Any], error_type: str, message: str) -> None:
        """Record a failure of the loop itself, not of an action in it."""
        result["success"] = False
        result["errors"].append({"type": error_type, "message": message})

    def _is_halted(self, result: dict[str, Any]) -> bool:
        """Whether the run is over; the loop has then failed."""
        halted = self.action_context and self.action_context.halt_reason()
        if not halted:
            return False
        self._fail(result, type(halted).__name__, str(halted))
        return True

    def _is_out_of_time(
        self, result: dict[str, Any], wanted: int | None = None
    ) -> bool:
        """Whether a timeout ends the loop before the next iteration.

        Args:
            result: Result of the loop so far. If a timeout ends the loop, it has failed
            wanted: How many iterations it was to have, None if that is not known
        """
        if self.action_context is None or self.action_context.may_try_again_in(0):
            return False
        self._fail_by_timeout(result, f"after {_count(result, wanted)} iterations")
        return True

    @staticmethod
    def _fail_by_timeout(result: dict[str, Any], where: str) -> None:
        """Record that a timeout ended the loop, as the first reason to report."""
        result["success"] = False
        message = f"the timeout ended the loop {where}"
        result["errors"].insert(
            0, {"type": "TimeoutError", "message": message, "cut_short": True}
        )

    def _fail_at_limit(self, result: dict[str, Any], max_iterations: int) -> None:
        logger.warning("Loop cut short at max_iterations (%d)", max_iterations)
        self._fail(
            result,
            "MaxIterationsExceeded",
            f"cut short after {max_iterations} iterations (maxIterations)",
        )

    async def _run_iteration(
        self,
        config: LoopActionConfig,
        result: dict[str, Any],
        wanted: int | None = None,
    ) -> bool:
        """Run the loop's body once and count it, with its failures, in result.

        Args:
            config: Loop configuration
            result: Result of the loop so far
            wanted: How many iterations it was to have, None if that is not known

        Returns:
            Whether the loop goes on

        Raises:
            BreakLoop: With the count and the failures of every iteration, because
                execute_loop never gets result then
        """
        try:
            errors = (await self.context.run_actions(config.actions))["errors"]
        except ContinueLoop as e:
            logger.debug("Continue to next iteration: %s", e.message)
            errors = e.errors
        except BreakLoop as e:
            e.iterations_completed = result["iterations_completed"] + 1
            e.errors = [*result["errors"], *e.errors]
            raise

        result["iterations_completed"] += 1
        if not errors:
            return True
        cut_short = [e for e in errors if e.get("cut_short")]
        if cut_short:
            result["errors"].extend(e for e in errors if e not in cut_short)
            where = f"in iteration {_count(result, wanted)}"
            self._fail_by_timeout(result, f"{where}: {describe_failures(cut_short)}")
            return False
        result["errors"].extend(errors)
        ended = config.break_on_error or not all(e.get("goes_on") for e in errors)
        if ended or config.break_on_error is None:
            result["success"] = False
        if ended:
            logger.warning("Loop ended by an error")
        return not ended

    async def _execute_for_loop(self, config: LoopActionConfig) -> dict[str, Any]:
        """Execute a FOR loop (fixed iteration count).

        Args:
            config: Loop configuration with iterations count

        Returns:
            Partial result dictionary with iterations_completed and errors

        Raises:
            ValueError: If iterations is not specified
        """
        if config.iterations is None:
            raise ValueError("FOR loop requires 'iterations' to be specified")

        iterations = config.iterations
        max_iterations = config.max_iterations or 10000  # Safety limit

        errors_list: list[dict[str, Any]] = []
        result: dict[str, Any] = {"iterations_completed": 0, "errors": errors_list}

        for i in range(min(iterations, max_iterations)):
            if self._is_halted(result) or self._is_out_of_time(result, iterations):
                break
            logger.debug("FOR loop iteration %d/%d", i + 1, iterations)

            # Set iterator variable if specified
            if config.iterator_variable:
                self.context.variables.set(config.iterator_variable, i)
                logger.debug("Set %s = %d", config.iterator_variable, i)

            if not await self._run_iteration(config, result, iterations):
                break
        else:
            if iterations > max_iterations:
                self._fail_at_limit(result, max_iterations)

        return result

    async def _execute_while_loop(self, config: LoopActionConfig) -> dict[str, Any]:
        """Execute a WHILE loop (condition-based).

        Args:
            config: Loop configuration with condition

        Returns:
            Partial result dictionary with iterations_completed and errors

        Raises:
            ValueError: If condition is not specified
        """
        if config.condition is None:
            raise ValueError("WHILE loop requires 'condition' to be specified")

        max_iterations = config.max_iterations or 10000  # Safety limit
        errors_list: list[dict[str, Any]] = []
        result: dict[str, Any] = {"iterations_completed": 0, "errors": errors_list}

        iteration = 0
        while True:
            if self._is_halted(result):
                break

            # Evaluate condition
            try:
                condition_result = await self.condition_evaluator.evaluate_condition(
                    config.condition
                )
            except Exception as e:
                # Not a false condition: the loop did not end as configured
                logger.error("Failed to evaluate WHILE condition: %s", str(e))
                self._fail(
                    result,
                    "ConditionEvaluationError",
                    f"condition of iteration {iteration + 1}: {e}",
                )
                break

            if not condition_result:
                logger.debug(
                    "WHILE condition false, exiting loop after %d iterations", iteration
                )
                break

            if iteration >= max_iterations:
                self._fail_at_limit(result, max_iterations)
                break

            if self._is_out_of_time(result):
                break

            logger.debug("WHILE loop iteration %d", iteration)

            # Set iterator variable if specified
            if config.iterator_variable:
                self.context.variables.set(config.iterator_variable, iteration)

            if not await self._run_iteration(config, result):
                break

            iteration += 1

        return result

    async def _execute_foreach_loop(self, config: LoopActionConfig) -> dict[str, Any]:
        """Execute a FOREACH loop (iterate over collection).

        Args:
            config: Loop configuration with collection

        Returns:
            Partial result dictionary with iterations_completed and errors

        Raises:
            ValueError: If collection is not specified, or its items cannot be read
            VisualSearchError: If the screen could not be searched for the matches
        """
        if config.collection is None:
            raise ValueError("FOREACH loop requires 'collection' to be specified")

        items = await self._get_collection(config.collection)

        if not items:
            logger.info("FOREACH collection is empty, skipping loop")
            return {"iterations_completed": 0, "errors": []}

        max_iterations = config.max_iterations or len(items)
        errors_list: list[dict[str, Any]] = []
        result: dict[str, Any] = {"iterations_completed": 0, "errors": errors_list}

        for index, item in enumerate(items[:max_iterations]):
            if self._is_halted(result) or self._is_out_of_time(result, len(items)):
                break
            logger.debug("FOREACH iteration %d/%d", index + 1, len(items))

            if config.collection.type == "matches":
                item = self._publish_match(item)

            # Set iterator variable if specified
            if config.iterator_variable:
                self.context.variables.set(config.iterator_variable, item)

            if not await self._run_iteration(config, result, len(items)):
                break
        else:
            if len(items) > max_iterations:
                self._fail_at_limit(result, max_iterations)

        return result

    async def _get_collection(self, collection_config: LoopCollection) -> list[Any]:
        """Get collection items for FOREACH loop.

        Supports three collection types:
        - variable: Read from a variable containing a list/tuple
        - range: Generate a range of numbers
        - matches: Search for a target and take every match, each as an
            ActionResult of its own

        Args:
            collection_config: Collection configuration from LoopActionConfig

        Returns:
            List of items to iterate over

        Raises:
            ValueError: If the configuration is invalid, or the variable is missing or
                not iterable
            VisualSearchError: If the screen could not be searched for the matches
        """
        logger.debug("Getting collection: type=%s", collection_config.type)

        if collection_config.type == "variable":
            if not collection_config.variable_name:
                raise ValueError("Variable collection requires 'variable_name'")

            var_name = collection_config.variable_name
            if not self.context.variables.exists(var_name):
                raise ValueError(f"Collection variable '{var_name}' not found")

            items = self.context.variables.get(var_name)
            if not isinstance(items, list | tuple):
                raise ValueError(
                    f"Collection variable '{var_name}' is not iterable (got {type(items).__name__})"
                )

            return list(items)

        elif collection_config.type == "range":
            start = collection_config.start or 0
            end = collection_config.end
            step = collection_config.step or 1

            if end is None:
                raise ValueError("Range collection requires 'end'")

            if step == 0:
                raise ValueError("Range collection 'step' cannot be zero")

            return list(range(start, end, step))

        elif collection_config.type == "matches":
            return await self._find_matches(collection_config)

        else:
            raise ValueError(f"Unknown collection type: {collection_config.type}")

    async def _find_matches(
        self, collection_config: LoopCollection
    ) -> list["ActionResult"]:
        """Search for the target as FIND does, but for all of its matches.

        Args:
            collection_config: Collection configuration with the target

        Returns:
            One result per match, empty if the target is not on screen

        Raises:
            ValueError: If there is no target, no action context to search with, the
                target cannot be searched for, or it has more matches than a search
                returns
            VisualSearchError: If the screen could not be searched
            TimeoutError: If a timeout ended the search before its own
        """
        target = collection_config.target
        if target is None:
            raise ValueError("Matches collection requires 'target'")
        if self.action_context is None:
            raise ValueError(
                "Matches collection requires an action context to search with"
            )

        # Import here to avoid circular dependencies
        from ...action_executors.target_resolver import TargetResolver

        targets = TargetResolver(self.action_context)
        found = await targets.resolve(target, find_all=True, wait=True)
        if found is None:
            if targets.cut_short_ms is not None:
                raise TimeoutError(
                    "the timeout ended the search for the matches after "
                    f"{targets.cut_short_ms} ms"
                )
            return []

        search_options = getattr(target, "search_options", None)
        limit = search_options.max_matches if search_options else None
        if found.limit_reached and (not limit or limit > len(found.matches)):
            raise ValueError(
                f"the target has more than the {len(found.matches)} matches that a "
                "search returns; raise its similarity or set maxMatches"
            )
        return [replace(found, matches=(match,)) for match in found.matches]

    def _publish_match(self, result: "ActionResult") -> dict[str, Any]:
        """Make a match the last find result, so the loop's body can act on it.

        Args:
            result: Result that holds only this match

        Returns:
            The match as plain data for the iterator variable: its target point in
            the screen coordinates that a click takes, its size, its score, and the
            text that was read there if a text was searched for. The place of an
            element in a browser page is not known, so its x and y are None.
        """
        assert self.action_context is not None
        in_page = not result.has_screen_position
        self.action_context.update_last_action_result(result)
        # So that a click without a target means this match too. TYPE does as well,
        # unless a field of a page was clicked before: it goes to that field.
        self.action_context.note_find(result, in_page)
        [match] = result.matches
        point = None if in_page else result.to_screen(match)
        region = match.region
        return {
            "x": point.x if point else None,
            "y": point.y if point else None,
            "width": region.width if region else 0,
            "height": region.height if region else 0,
            "score": float(match.score),
            "text": match.match_object.ocr_text,
        }
