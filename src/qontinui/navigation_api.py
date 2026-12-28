"""High-level navigation API for qontinui - to be called by the runner.

This module provides a simple API that the runner can use without needing to understand
the internal state management, pathfinding, or navigation details.

IMPORTANT ARCHITECTURE NOTE:
The qontinui library is responsible for ALL state management, including:
- Loading states and transitions from configuration
- Building the state graph
- Managing active states
- Finding paths between states
- Executing transitions

The runner should ONLY call the public API functions in this module.
The runner should NOT create StateMemory, Navigator, or any other state management objects.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

from qontinui import registry
from qontinui.config_exceptions import NavigationConfigurationError

if TYPE_CHECKING:
    from qontinui.json_executor.config_parser import RecognitionSettings
    from qontinui.model.state.state import State
    from qontinui.model.state.state_image import StateImage
    from qontinui.model.state.state_service import StateService
    from qontinui.multistate_integration.pathfinding_navigator import (
        PathfindingNavigator,
    )
    from qontinui.navigation_visibility import Visibility
    from qontinui.state_management.state_memory import StateMemory

logger = logging.getLogger(__name__)


# Global navigation instance
_navigator: PathfindingNavigator | None = None
_state_memory: StateMemory | None = None
_state_service: StateService | None = None
_recognition: RecognitionSettings | None = None
_workflow_executor: Any | None = None
_initialized = False
# Workflows the current configuration's load added to the registry
_loaded_workflows: dict[str, Any] = {}
_loaded_state_images: dict[str, StateImage] = {}


def load_configuration(config_dict: dict[str, Any]) -> bool:
    """Load states and transitions from configuration.

    This is the main initialization function that should be called after
    the runner loads the JSON config file.

    The loading process follows these steps:
    1. Create StateService to manage all states
    2. Load states from config_dict["states"] using state_loader
    3. Load transitions from config_dict["transitions"] using transition_loader
    4. Initialize StateMemory with the populated StateService
    5. Initialize PathfindingNavigator for state navigation

    Note: Images and workflows must already be registered in the registry
    before calling this function.

    Args:
        config_dict: Complete configuration dictionary including states, transitions, etc.

    Returns:
        True (a configuration that cannot be loaded raises instead)

    Raises:
        NavigationConfigurationError: Lists every bad state and transition. No
            configuration is loaded afterwards, not even a previous one.

    Example:
        >>> from qontinui import navigation_api, registry
        >>> # Register images and workflows first
        >>> registry.register_image("img-1", my_image)
        >>> registry.register_workflow("wf-1", my_workflow)
        >>> # Then load configuration
        >>> navigation_api.load_configuration(config)
        >>> navigation_api.open_state("Target State")
    """
    global _navigator, _state_memory, _state_service, _initialized
    global _loaded_workflows, _loaded_state_images, _recognition

    logger.info("Loading qontinui configuration...")

    # Drop any previous configuration first, so that a failed load leaves nothing and
    # this one cannot reference the previous one's workflows
    _drop_configuration()

    # Loading registers inline workflows and StateImages; a failed load takes them
    # out again
    workflows_before = registry.snapshot_workflows()

    try:
        from qontinui.config.state_loader import (
            load_states_from_config,
            state_images_by_id,
        )
        from qontinui.config.transition_loader import load_transitions_from_config
        from qontinui.json_executor.config_parser import RecognitionSettings
        from qontinui.model.state.state_service import StateService
        from qontinui.multistate_integration.pathfinding_navigator import (
            PathfindingNavigator,
        )
        from qontinui.state_management.state_memory import StateMemory

        recognition = RecognitionSettings.of(config_dict)
        state_service = StateService()

        # Load both, so one failed load reports every bad entry
        errors = load_states_from_config(config_dict, state_service)
        _loaded_state_images = state_images_by_id(state_service)
        errors += load_transitions_from_config(config_dict, state_service)
        if errors:
            raise NavigationConfigurationError(errors)

        states = state_service.get_all_states()
        logger.info(f"Loaded {len(states)} states from configuration")

        state_memory = StateMemory(state_service=state_service)  # type: ignore[arg-type]

        # States marked with is_initial = True are activated as starting states
        initial_states = []
        for state in states:
            if state.is_initial and state.id is not None:
                initial_states.append(state.id)
                state_memory.add_active_state(state.id)
                logger.debug(f"Activated initial state: {state.name} (ID: {state.id})")

        if initial_states:
            logger.info(f"Activated {len(initial_states)} initial state(s)")
        else:
            logger.warning(
                "No initial states found - navigation may require explicit state activation"
            )

        # The runner calls set_workflow_executor() later to inject an executor
        # that has access to all workflows
        navigator = PathfindingNavigator(state_memory, workflow_executor=None)

        for state in states:
            if state.id is not None:
                navigator.multistate_adapter.register_qontinui_state(state)

        for state in states:
            for transition in state.transitions:
                logger.debug(
                    f"Registering transition: {transition.id} from state '{state.name}'"  # type: ignore[attr-defined]
                )
                navigator.multistate_adapter.register_qontinui_transition(transition)  # type: ignore[arg-type]

    except NavigationConfigurationError as e:
        registry.restore_workflows(workflows_before)
        _forget_state_images()
        logger.error(f"Failed to load configuration: {e}")
        raise
    except Exception as e:
        registry.restore_workflows(workflows_before)
        _forget_state_images()
        logger.error(f"Failed to load configuration: {e}", exc_info=True)
        raise NavigationConfigurationError([f"{type(e).__name__}: {e}"]) from e

    _loaded_workflows = {
        workflow_id: workflow
        for workflow_id, workflow in registry.snapshot_workflows()[0].items()
        if workflow_id not in workflows_before[0]
    }
    _navigator = navigator
    _state_memory = state_memory
    _state_service = state_service
    _recognition = recognition
    _initialized = True
    _set_mock_screen_source(get_active_states)

    logger.info(f"Navigation system initialized successfully with {len(states)} states")
    return True


def _set_mock_screen_source(source: Callable[[], list[str]] | None) -> None:
    """In mock mode the screen shows the states this module says are active."""
    from qontinui.mock.mock_state_management import get_mock_state_management

    get_mock_state_management().set_active_state_source(source)


def open_state(state_name: str) -> bool:
    """Navigate to the specified state by name.

    This is a convenience wrapper around open_states() for single state navigation.

    Args:
        state_name: Name of the state to navigate to

    Returns:
        True if navigation succeeded, False otherwise
    """
    return open_states([state_name])


def open_states(
    state_identifiers: list[str | int], monitor_index: int | None = None
) -> bool:
    """Navigate to multiple specified states.

    First searches the screen for the target states and the states remembered
    as active. A state found there is recorded as active; one with images that
    was not found is no longer considered active. The other states are searched
    too, and those found are where navigation starts from, unless every target
    or every remembered state is confirmed by an image of its own and no
    remembered one is missing. If all targets are on screen, returns success
    without navigation.

    Otherwise finds a path that activates ALL specified target states.
    The library handles all pathfinding, state detection, and transition execution.
    A target counts as reached if a transition on the path activated it or it was
    already active at the start, so a later transition may leave it again. Unless
    a transition has ``staysVisible`` set, it deactivates its source state.

    Transitions run on the calling thread. The search runs on its own event
    loop, so calling this from a running loop blocks that loop until it returns;
    async callers use open_states_async().

    Args:
        state_identifiers: List of state names (str) or state IDs (int) to navigate to.
                          All states must be reached for the navigation to succeed.
        monitor_index: Monitor to search for an image that is not configured to be
            on one, or None for all monitors

    Returns:
        True if navigation succeeded and ALL target states were reached (or were
        already active), False otherwise

    Raises:
        VisualSearchError: It is unknown whether a target or a remembered state
            is on screen, or which state is, so no transition was run
        PositionUnknownError: No state is remembered as active or found on
            screen, so there is nowhere to navigate from
    """
    targets = _resolve_targets(state_identifiers)
    if targets is None:
        return False

    search = _search_screen(targets, monitor_index)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        visibility = _run_search(search)
    else:
        # This thread's loop is busy running our caller
        context = contextvars.copy_context()
        with ThreadPoolExecutor(max_workers=1) as pool:
            visibility = pool.submit(context.run, _run_search, search).result()

    return _navigate(targets, visibility)


def _run_search(search: Coroutine[Any, Any, Visibility[int]]) -> Visibility[int]:
    """Run the search on a loop of its own, and do not wait for hung finds.

    asyncio.run() would, when it shuts the default executor down, so a find
    that timed out would still hold the caller. Closing a loop does not.
    """
    loop = asyncio.new_event_loop()
    loop.set_default_executor(ThreadPoolExecutor(thread_name_prefix="visual-search"))
    try:
        return loop.run_until_complete(search)
    finally:
        loop.close()


async def open_states_async(
    state_identifiers: list[str | int], monitor_index: int | None = None
) -> bool:
    """open_states() for callers on an event loop: the search is awaited there.

    Transitions still run on the calling thread. See open_states().
    """
    targets = _resolve_targets(state_identifiers)
    if targets is None:
        return False

    return _navigate(targets, await _search_screen(targets, monitor_index))


def _resolve_targets(state_identifiers: list[str | int]) -> list[State] | None:
    """Look up the target states, or log why navigation cannot start."""
    if not _initialized or not _navigator or not _state_service:
        logger.error(
            "Navigation system not initialized - call load_configuration() first"
        )
        return None

    if not state_identifiers:
        logger.error("No state identifiers provided")
        return None

    targets = []
    for identifier in state_identifiers:
        if isinstance(identifier, int):
            state = _state_service.get_state(identifier)
        elif isinstance(identifier, str):
            state = _state_service.get_state_by_name(identifier)
        else:
            logger.error(f"Invalid state identifier type: {type(identifier)}")
            return None
        if state is None or state.id is None:
            logger.error(f"State '{identifier}' not found in state service")
            return None
        targets.append(state)

    logger.info(f"Navigating to states: {state_identifiers}")
    return targets


async def _search_screen(
    targets: list[State], monitor_index: int | None
) -> Visibility[int]:
    """Look for the targets and the states believed active.

    Every other state is searched too, to find where we are, unless all targets
    or all believed states are confirmed by an image of their own and none of
    the believed ones is missing. What is believed is checked first because
    memory of a state with images never justifies real input on its own. A
    transition starts from a believed state the screen neither confirms nor
    refutes only if every other state with an image of its own could be searched
    and none is on screen. States with only shared images are not searched,
    since such an image does not tell which of its states is shown.
    """
    from qontinui.navigation_visibility import Visibility

    assert _state_memory and _state_service
    believed = set(_state_memory.active_states)
    states = _state_service.get_all_states()
    wanted = believed | {cast(int, state.id) for state in targets}
    checked = [s for s in states if s.id in wanted]
    try:
        seen = await _search_states(checked, monitor_index)
        seen.require_decided([cast(int, state.id) for state in checked])
    except Exception as e:
        logger.error(f"Not navigating: {e}")
        raise

    missing = believed & seen.not_found
    confirmed = {
        cast(int, s.id) for s in checked if s.id in seen.found and _has_own_images(s)
    }
    target_ids = {cast(int, state.id) for state in targets}
    if (
        confirmed
        and not missing
        and (target_ids <= confirmed or (believed and believed <= confirmed))
    ):
        _warn_of_uncertain_targets(targets, seen)
        return seen

    others = await _search_states(
        [s for s in states if s.id not in wanted], monitor_index, shared=False
    )
    # A remembered target without images counts as reached, unless memory is stale
    needs_transition = not target_ids <= (
        seen.found if missing else seen.found | believed
    )
    if needs_transition and not others.found and believed - missing - confirmed:
        try:
            others.require_decided(others.undecided)
        except Exception as e:
            logger.error(f"Not navigating: {e}")
            raise
    dropped: set[int] = set()
    if others.found:
        # A state seen by its own image outranks memory held by a shared one
        dropped = {
            cast(int, s.id)
            for s in checked
            if s.id in believed and not _has_own_images(s)
        }
        if missing:
            # Memory is proven stale, so what it cannot confirm is dropped too
            dropped |= believed - seen.found
    visibility = Visibility(
        found_by={
            key: label for key, label in seen.found_by.items() if key not in dropped
        }
        | others.found_by,
        not_found=seen.not_found | others.not_found | dropped,
        undecided=others.undecided,
        patterns_searched=seen.patterns_searched + others.patterns_searched,
    )
    _warn_of_uncertain_targets(targets, visibility)
    return visibility


def _warn_of_uncertain_targets(
    targets: list[State], visibility: Visibility[int]
) -> None:
    """Name the targets that may only look as if they were on screen.

    A shared image may belong to another state that was found by an image of its
    own. The target still counts as found, because both may be shown together
    and a needless transition is real input.
    """
    assert _state_service
    identified = [
        f"'{s.name}' ({visibility.found_by[s.id]})"
        for s in _state_service.get_all_states()
        if s.id in visibility.found_by and _has_own_images(s)
    ]
    if not identified:
        return
    for target in targets:
        if target.id in visibility.found_by and not _has_own_images(target):
            logger.warning(
                f"Target state '{target.name}' may not be on screen: it was found "
                f"only by a shared image ({visibility.found_by[target.id]}), while "
                f"an image of its own identified {', '.join(identified)}"
            )


def _has_own_images(state: State) -> bool:
    """Whether any image identifies this state alone."""
    return bool(state.unregistered_images) or not all(
        state_image.is_shared for state_image in state.state_images
    )


async def _search_states(
    states: list[State], monitor_index: int | None, *, shared: bool = True
) -> Visibility[int]:
    """Search the screen for these states.

    A state with images of its own is identified by those only. A state with
    only shared images is identified by them if `shared`, else not searched.
    """
    from qontinui.navigation_visibility import (
        find_visible_states,
        runtime_image_searches,
        unregistered_image_search,
    )

    searches = {}
    for state in states:
        images = list(state.state_images)
        missing = state.unregistered_images
        if _has_own_images(state):
            images = [i for i in images if not i.is_shared]
        elif shared:
            missing = state.unregistered_shared_images
        else:
            images = []
        searches[cast(int, state.id)] = [
            search
            for state_image in images
            for search in runtime_image_searches(
                f"state '{state.name}' image '{state_image.name}'", state_image
            )
        ] + [
            unregistered_image_search(f"state '{state.name}' image {image}")
            for image in missing
        ]
    return await find_visible_states(
        searches, monitor_index=monitor_index, recognition=_recognition
    )


def _navigate(targets: list[State], visibility: Visibility[int]) -> bool:
    """Record what the screen showed and run transitions to what it did not."""
    assert _navigator and _state_memory
    target_ids = [cast(int, state.id) for state in targets]
    names = [state.name for state in targets]

    # The screen wins over memory; a target with no images keeps its entry
    for state_id in visibility.found:
        _state_memory.add_active_state(state_id)
    for state_id in visibility.not_found:
        _state_memory.remove_active_state(state_id)

    # Imageless initial states are not assumed: not seeing a target is no
    # evidence of being back at the start, and a transition performs real input
    if not _state_memory.active_states:
        from qontinui.navigation_visibility import PositionUnknownError

        causes = [c for key in visibility.undecided for c in visibility.undecided[key]]
        error = PositionUnknownError(
            "No state is remembered as active and none was found on screen by "
            f"an image of its own, so there is no path to {names}. Show a known state, or use "
            "set_active_states() or reset_to_initial_state()."
            + (f" Searches that failed: {'; '.join(causes)}" if causes else "")
        )
        logger.error(str(error))
        raise error

    if visibility.found.issuperset(target_ids):
        logger.info(f"All target states already on screen: {names}")
        return True

    logger.info(
        f"Current active states: {_state_memory.get_active_state_names()}. Initiating navigation."
    )
    context = _navigator.navigate_to_states(target_ids, execute=True)

    if not context:
        logger.error("Navigation returned no context - pathfinding failed")
        return False

    if context.targets_reached == context.path.target_states:
        logger.info(f"Successfully navigated to all target states: {names}")
        return True

    logger.warning(
        f"Failed to navigate to all target states: reached "
        f"{context.targets_reached}, expected {context.path.target_states}"
    )
    return False


def set_workflow_executor(workflow_executor: Any) -> None:
    """Set the workflow executor for executing transition workflows.

    This should be called by the runner after load_configuration() to enable
    workflow execution during navigation.

    Args:
        workflow_executor: An executor that can run workflows (e.g., ActionExecutor)
    """
    global _workflow_executor, _navigator

    _workflow_executor = workflow_executor
    logger.info("Workflow executor set for navigation")

    # Update the navigator's transition executor if navigator exists
    if _navigator and _navigator.transition_executor:
        _navigator.transition_executor.workflow_executor = workflow_executor
        logger.info("Updated existing navigator with workflow executor")


def get_loaded_configuration() -> object | None:
    """What stands for the loaded configuration in unload_configuration()."""
    return _state_service


def unload_configuration(configuration: object) -> None:
    """Forget a configuration, unless another one has been loaded since.

    Args:
        configuration: What get_loaded_configuration() returned after it was loaded
    """
    if configuration is _state_service:
        _unload()


def _unload() -> None:
    global _workflow_executor

    _drop_configuration()
    _workflow_executor = None


def _drop_configuration() -> None:
    global _navigator, _state_memory, _state_service, _initialized
    global _loaded_workflows, _recognition

    _navigator = None
    _state_memory = None
    _state_service = None
    _recognition = None
    _initialized = False
    _set_mock_screen_source(None)
    registry.unregister_workflows(_loaded_workflows)
    _loaded_workflows = {}
    _forget_state_images()


def _forget_state_images() -> None:
    global _loaded_state_images

    registry.unregister_state_images(_loaded_state_images)
    _loaded_state_images = {}


def reset_for_tests() -> None:
    """Forget whatever is loaded, so that tests do not affect each other."""
    _unload()


def get_active_states() -> list[str]:
    """Get names of currently active states.

    Returns:
        List of active state names
    """
    if not _state_memory:
        return []

    return _state_memory.get_active_state_names()


def get_transition_count() -> int:
    """Count the transitions completed since the configuration was loaded."""
    if not _navigator:
        return 0
    statistics = _navigator.transition_executor.get_execution_statistics()
    return cast(int, statistics["successful"])


def watch_active_states() -> Callable[[], set[str]]:
    """Begin to note which states are active.

    Returns:
        A function that names the states that were active at some time since: also those
        that a path to another state only passed through
    """
    from qontinui.multistate_integration.enhanced_transition_executor import (
        ExecutionPhase,
    )

    memory, service, navigator = _state_memory, _state_service, _navigator
    if not (memory and service and navigator):
        return set
    # Being seen on the screen counts as a visit, but not being led to by a transition
    visits = {state.id: state.times_visited for state in service.get_all_states()}
    before = set(memory.active_states)
    history = navigator.transition_executor.execution_history
    transitions_before = len(history)

    def reached() -> set[str]:
        ids = before | memory.active_states
        for run in history[transitions_before:]:
            ids |= run.previous_states
            if run.phase == ExecutionPhase.COMPLETE:
                ids |= run.activated_states or set()
        return {
            state.name
            for state in service.get_all_states()
            if state.id in ids or state.times_visited > visits.get(state.id, 0)
        }

    return reached


def is_state_active(state_name: str) -> bool:
    """Check if a state is currently active.

    Args:
        state_name: State name to check

    Returns:
        True if state is active
    """
    if not _state_memory:
        return False

    return _state_memory.is_state_active(state_name)


def set_active_states(state_ids: list[str | int]) -> None:
    """Replace the active states, for a run that does not start at the initial ones.

    Args:
        state_ids: State IDs, as the configuration's strings or the library's ints

    Raises:
        RuntimeError: No configuration is loaded
        ValueError: An ID names no state; the active states are unchanged
    """
    if not _state_memory or not _state_service:
        raise RuntimeError("The navigation system is not initialized")

    int_ids = set()
    for state_id in state_ids:
        int_id = (
            state_id
            if isinstance(state_id, int)
            else _state_service.get_int_id(state_id)
        )
        if int_id is None or _state_service.get_state(int_id) is None:
            raise ValueError(f"Unknown state id: {state_id!r}")
        int_ids.add(int_id)

    _state_memory.set_active_states(int_ids)


def reset_to_initial_state() -> bool:
    """Reset navigation state to initial conditions.

    This function clears all active states and re-activates only the initial states.
    Should be called before each automation run to ensure consistent starting state.

    Returns:
        True if reset succeeded, False otherwise
    """
    global _state_memory, _state_service, _initialized

    if not _initialized:
        logger.warning("Navigation system not initialized - cannot reset state")
        return False

    if not _state_memory or not _state_service:
        logger.error("State memory or state service not available")
        return False

    try:
        logger.info("Resetting navigation state to initial conditions")

        # Clear all active states
        _state_memory.clear_active_states()
        logger.debug("Cleared all active states")

        # Re-activate initial states
        initial_state_count = 0
        for state in _state_service.get_all_states():
            if state.is_initial and state.id is not None:
                _state_memory.add_active_state(state.id)
                logger.debug(
                    f"Re-activated initial state: {state.name} (ID: {state.id})"
                )
                initial_state_count += 1

        logger.info(
            f"Reset complete - activated {initial_state_count} initial state(s)"
        )
        return True

    except Exception as e:
        logger.error(f"Failed to reset navigation state: {e}", exc_info=True)
        return False
