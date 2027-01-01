"""TransitionSet processor for Qontinui framework.

Processes @transition_set, @outgoing_transition, and @incoming_transition annotations
to configure the state machine transitions.
Ported from Brobot's TransitionSetProcessor.
"""

import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable, Collection, Mapping
from typing import Any, cast

from ..execution.coroutine_runner import resolve_awaitable
from ..model.transition.enhanced_state_transition import CodeStateTransition, returned_false
from ..model.transition.state_transition_service import StateTransitionService
from ..model.transition.state_transitions import StateTransitions
from ..model.transition.state_transitions_joint_table import StateTransitionsJointTable
from .incoming_transition import get_incoming_transition_metadata, is_incoming_transition
from .outgoing_transition import get_outgoing_transition_metadata, is_outgoing_transition
from .state import get_state_metadata
from .transition_set import get_transition_metadata as get_transition_set_metadata
from .transition_set import is_transition_set

logger = logging.getLogger(__name__)


def _run_within(method: Callable[[], Any], limit: float) -> Any:
    """Run a method of a transition set to its end, or fail if that takes too long.

    An ``async`` method is cancelled at the limit. A plain one cannot be interrupted,
    and neither can a thread that an ``async`` one waits for: they end before this
    fails, so that they never send input together with a later step.

    Args:
        method: The method, which may be ``async``
        limit: Seconds it may take

    Returns:
        What the method returns

    Raises:
        TimeoutError: If it took longer
    """
    started = time.monotonic()
    late = TimeoutError(f"{method.__qualname__} took longer than its timeout of {limit} s")

    def in_time(outcome: Any) -> Any:
        if time.monotonic() - started > limit:
            raise late
        return outcome

    async def cancelled_at_limit(awaitable: Awaitable[Any]) -> Any:
        try:
            async with asyncio.timeout(limit) as scope:
                outcome = await awaitable
        except TimeoutError:
            if scope.expired():
                raise late from None
            raise
        # It can hold the thread past the limit without a pause. Measured here, since
        # the end of the event loop is no part of the method.
        return in_time(outcome)

    outcome = method()
    if inspect.isawaitable(outcome):
        return resolve_awaitable(cancelled_at_limit(outcome))
    return in_time(outcome)


class TransitionSetProcessor:
    """Processes @transition_set annotations with @outgoing_transition and @incoming_transition.

    Port of TransitionSetProcessor from Brobot framework.

    This processor:
    1. Discovers all classes decorated with @transition_set
    2. Finds all @outgoing_transition methods (transitions FROM other states)
    3. Finds the @incoming_transition method (arrival verification)
    4. Creates and registers StateTransition objects that combine both
    5. Executes OutgoingTransition first, then IncomingTransition(s)
    """

    def __init__(
        self,
        joint_table: StateTransitionsJointTable,
        transition_service: StateTransitionService,
    ) -> None:
        """Initialize the transition set processor.

        Args:
            joint_table: State transitions joint table
            transition_service: Service for transition management
        """
        self.joint_table = joint_table
        self.transition_service = transition_service
        self._transition_set_instances: dict[type, Any] = {}
        # Each by its class and the name of its outgoing method
        self._registered: set[tuple[type, str]] = set()

    def process_transition_sets(
        self,
        module: Any = None,
        state_ids: Mapping[str, int] | None = None,
        registered_states: Collection[type] | None = None,
    ) -> int:
        """Process all transition set annotations in the given module.

        With state_ids, a transition that names a state which only a later module
        registers is refused and not kept for later: forward references between
        modules are not supported.

        A transition that was registered before is not registered again. One that was
        refused is tried again.

        Args:
            module: Module to scan for annotations. If None, scans
                   the entire application.
            state_ids: ID of each registered state by its name, which the transitions
                get. Without it they only name their states.
            registered_states: The state classes that state_ids are of. A transition from
                or to any other is refused, even if its name is in state_ids. Without
                them, the names alone count.

        Returns:
            Number of transitions registered

        Raises:
            ExceptionGroup: If classes could not be constructed, or transitions name
                states that are not in state_ids or registered_states, if given. It
                holds every error; all other transitions are registered.
        """
        errors: list[Exception] = []
        logger.info("=== TRANSITION SET PROCESSOR START ===")
        logger.info("Processing Brobot transition set annotations...")

        transition_count = 0

        # Find all transition set classes
        transition_set_classes = self._find_decorated_classes(module, is_transition_set)
        logger.info(f"Found {len(transition_set_classes)} classes with @transition_set decorator")

        for transition_set_class in transition_set_classes:
            # Create instance if needed
            try:
                transition_set_instance = self._get_or_create_instance(transition_set_class)
            except Exception as e:
                errors.append(e)
                continue

            self._transition_set_instances[transition_set_class] = transition_set_instance

            # Get transition set metadata
            metadata = get_transition_set_metadata(transition_set_class)
            if metadata is None:
                continue

            # Get target states from metadata
            target_states = metadata.to_states if metadata.to_states else []

            if not target_states:
                logger.warning(
                    f"No target states defined for transition set: {transition_set_class.__name__}"
                )
                continue

            target_state_names = [self._get_state_name(state) for state in target_states]
            logger.info(f"Processing transition set for states: {', '.join(target_state_names)}")

            # Find @incoming_transition method (arrival verification)
            incoming_transition_method = self._find_incoming_transition(transition_set_instance)

            # Find all @outgoing_transition methods
            outgoing_transitions = self._find_outgoing_transitions(transition_set_instance)

            # Register each outgoing transition with its corresponding incoming transition
            for outgoing_method, outgoing_metadata in outgoing_transitions:
                key = (transition_set_class, outgoing_method.__name__)
                if key in self._registered:
                    continue

                source_state = outgoing_metadata["from_state"]
                source_state_name = self._get_state_name(source_state)
                priority = outgoing_metadata["priority"]
                name = f"{metadata.name}.{outgoing_method.__name__}"

                logger.debug(
                    f"Registering transition: {source_state_name} -> {', '.join(target_state_names)} (priority: {priority})"
                )

                # Create combined transition function that executes outgoing then incoming
                transition_function = self._create_combined_transition(
                    outgoing_method,
                    outgoing_metadata["timeout"],
                    incoming_transition_method,
                    source_state_name,
                    set(target_state_names),
                )

                # Create CodeStateTransition
                code_transition = CodeStateTransition(
                    name=name,
                    description=outgoing_metadata["description"],
                    priority=priority,
                    path_cost=metadata.path_cost,
                    stays_visible=metadata.stays_visible,
                    from_state=source_state_name,
                    activate_names=set(target_state_names),
                    action=transition_function,
                )

                if state_ids is not None:
                    try:
                        code_transition.resolve_names(state_ids)
                    except ValueError as e:
                        errors.append(e)
                        continue

                if registered_states is not None:
                    named = (source_state, *target_states)
                    others = [s for s in named if s not in registered_states]
                    if others:
                        classes = ", ".join(f"{s.__module__}.{s.__qualname__}" for s in others)
                        errors.append(
                            ValueError(
                                f"Transition '{name}' names states that were not registered: "
                                f"{classes}"
                            )
                        )
                        continue

                # Create StateTransitions container for the source state
                state_transitions = (
                    StateTransitions.builder()
                    .with_state_name(source_state_name)
                    .add_transition(code_transition)
                    .build()
                )

                # Add to joint table
                self.joint_table.add_to_joint_table(state_transitions)
                self._registered.add(key)
                transition_count += 1

        logger.info(
            f"Transition set processing complete. "
            f"{transition_count} transitions registered from {len(transition_set_classes)} transition sets."
        )

        if errors:
            raise ExceptionGroup("Transition sets could not be registered", errors)

        return transition_count

    def _find_incoming_transition(self, instance: Any) -> Callable[..., Any] | None:
        """Find the @incoming_transition method in a transition set instance.

        Args:
            instance: Transition set instance

        Returns:
            The incoming_transition method or None
        """
        for name, method in inspect.getmembers(instance, inspect.ismethod):
            if is_incoming_transition(method):
                logger.debug(f"Found @incoming_transition method: {name}")
                return method

        logger.warning(f"No @incoming_transition method found in {instance.__class__.__name__}")
        return None

    def _find_outgoing_transitions(self, instance: Any) -> list[tuple[Any, ...]]:
        """Find all @outgoing_transition methods in a transition set instance.

        Args:
            instance: Transition set instance

        Returns:
            List of (method, metadata) tuples
        """
        transitions = []

        for name, method in inspect.getmembers(instance, inspect.ismethod):
            if is_outgoing_transition(method):
                metadata = get_outgoing_transition_metadata(method)
                if metadata:
                    logger.debug(f"Found @outgoing_transition method: {name}")
                    transitions.append((method, metadata))

        return transitions

    def _create_combined_transition(
        self,
        outgoing_method: Callable[..., Any],
        outgoing_timeout: float,
        incoming_method: Callable[..., Any] | None,
        source_name: str,
        target_names: set[str],
    ) -> Callable[..., Any]:
        """Create a combined transition function that executes outgoing then incoming.

        According to Brobot's design:
        1. Execute the outgoing transition first
        2. Then execute all incoming transitions for states to activate

        Either method may be ``async``. One fails if it returns False or takes longer
        than its timeout. If the incoming one is not required, any failure of it, also
        an error that it raises, only gives a warning.

        Args:
            outgoing_method: The outgoing_transition method
            outgoing_timeout: Its limit in seconds
            incoming_method: The incoming_transition method (optional)
            source_name: Source state name
            target_names: Set of target state names to activate

        Returns:
            Function that returns False if a method failed, and raises what they raise,
            unless it was not required
        """

        def combined_transition() -> bool:
            target_names_str = ", ".join(sorted(target_names))

            # Step 1: Execute the outgoing transition FIRST
            logger.debug(f"Executing outgoing_transition: {source_name} -> {target_names_str}")
            if returned_false(_run_within(outgoing_method, outgoing_timeout)):
                logger.warning(f"Outgoing transition failed: {source_name} -> {target_names_str}")
                return False

            # Step 2: Execute the incoming transition(s) for verification
            incoming_metadata = get_incoming_transition_metadata(incoming_method)
            if incoming_method and incoming_metadata:
                logger.debug(
                    f"Executing incoming_transition to verify arrival at {target_names_str}"
                )
                required = incoming_metadata["required"]
                reason = "it returned False"
                try:
                    confirmed = not returned_false(
                        _run_within(incoming_method, incoming_metadata["timeout"])
                    )
                except Exception as e:
                    if required:
                        raise
                    confirmed, reason = False, f"{type(e).__name__}: {e}"
                if not confirmed and required:
                    logger.error(
                        f"Required incoming_transition verification failed for {target_names_str}"
                    )
                    return False
                if not confirmed:
                    logger.warning(
                        f"Optional incoming_transition verification failed for "
                        f"{target_names_str}: {reason}"
                    )

            logger.debug(f"Transition successful: {source_name} -> {target_names_str}")
            return True

        return combined_transition

    def _get_state_name(self, state_class: type) -> str:
        """Get the name of a state class.

        Args:
            state_class: State class

        Returns:
            State name
        """
        metadata = get_state_metadata(state_class)
        if metadata and metadata.get("name"):
            return cast(str, metadata["name"])

        class_name = state_class.__name__
        # Remove "State" suffix if present
        if class_name.endswith("State"):
            return class_name[:-5]
        return class_name

    def _find_decorated_classes(self, module: Any, predicate: Callable[..., Any]) -> list[type]:
        """Find all classes matching the predicate.

        Args:
            module: Module to scan (None for all)
            predicate: Function to test if class matches

        Returns:
            List of matching classes
        """
        classes = []

        if module is None:
            # Scan all loaded modules
            import sys

            for _name, mod in sys.modules.items():
                if mod is not None:
                    classes.extend(self._scan_module(mod, predicate))
        else:
            classes.extend(self._scan_module(module, predicate))

        return list(dict.fromkeys(classes))

    def _scan_module(self, module: Any, predicate: Callable[..., Any]) -> list[type]:
        """Scan a module for matching classes.

        Args:
            module: Module to scan
            predicate: Function to test if class matches

        Returns:
            List of matching classes
        """
        classes = []

        try:
            for _name, obj in inspect.getmembers(module):
                if inspect.isclass(obj) and predicate(obj):
                    classes.append(obj)
        except (AttributeError, ImportError, TypeError):
            # Some modules don't like being inspected due to:
            # - AttributeError: Missing attributes during inspection
            # - ImportError: Circular imports or missing dependencies
            # - TypeError: Invalid module structure or metaclass issues
            pass

        return classes

    def _get_or_create_instance(self, cls: type) -> Any:
        """Get or create an instance of a class.

        Args:
            cls: Class to instantiate, without arguments

        Returns:
            The instance

        Raises:
            Exception: What the constructor raises, with a note that names the class
        """
        if cls in self._transition_set_instances:
            return self._transition_set_instances[cls]

        try:
            return cls()
        except Exception as e:
            e.add_note(f"While constructing {cls.__module__}.{cls.__qualname__}")
            raise
