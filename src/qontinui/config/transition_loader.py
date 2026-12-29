"""Transition Loader - loads transitions from configuration into StateService.

This module implements Phase 3 of the State/Transition Loading Implementation Plan.
It parses transition definitions from JSON configuration and creates StateTransition
objects that are linked to their source and target states.

The loader handles:
- Creating TaskSequenceStateTransition objects from config
- Looking up states by string IDs
- Linking transitions to workflows from the registry
- Setting transition properties (timeout, retryCount, etc.)
- Managing multi-state activation/deactivation
- Error handling for missing states or workflows
"""

import itertools
import logging
from typing import Any  # noqa: E402

from qontinui import registry  # noqa: E402
from qontinui.model.state.state_service import StateService  # noqa: E402
from qontinui.model.transition.enhanced_state_transition import (  # noqa: E402
    StaysVisible,
    TaskSequenceStateTransition,
)

logger = logging.getLogger(__name__)


def load_transitions_from_config(
    config: dict[str, Any], state_service: StateService
) -> list[str]:
    """Load all transitions from configuration and link them to states.

    This function is the main entry point for Phase 3 of the state loading process.
    It extracts transition definitions from the config JSON, creates StateTransition
    objects, links them to workflows, and adds them to their source states.

    Args:
        config: Full configuration dictionary containing "transitions" array
        state_service: StateService with already-loaded states

    Returns:
        One message per problem (a bad transition, or a reference to a state or
        workflow that does not exist); empty if everything loaded

    Example:
        >>> config = {
        ...     "transitions": [
        ...         {
        ...             "id": "trans-1",
        ...             "type": "OutgoingTransition",
        ...             "workflows": ["workflow-demo-1"],
        ...             "timeout": 10000,
        ...             "retryCount": 3,
        ...             "fromState": "state-start",
        ...             "toState": "state-middle",
        ...             "staysVisible": false,
        ...             "activateStates": [],
        ...             "deactivateStates": []
        ...         }
        ...     ]
        ... }
        >>> errors = load_transitions_from_config(config, state_service)
    """
    if "transitions" not in config:
        logger.warning("No 'transitions' key found in configuration")
        return []  # Not an error - config may have no transitions

    transitions = config["transitions"]
    if not isinstance(transitions, list):
        logger.error("Configuration 'transitions' must be a list")
        return ["Configuration 'transitions' must be a list"]

    logger.info(f"Loading {len(transitions)} transitions from configuration")

    errors: list[str] = []
    failed_count = 0
    seen_ids: set[str] = set()
    # Each load allocates its own integer ids, one per transition
    numeric_ids = itertools.count(1)

    # Inline workflows are all registered before any reference is checked, so a
    # transition may name one that a later transition defines
    inline = [
        _register_inline_workflows(transition_def, index)
        for index, transition_def in enumerate(transitions)
    ]

    for index, transition_def in enumerate(transitions):
        inline_ids, inline_problems = inline[index]
        problems: list[str]
        try:
            transition_id = _transition_id(transition_def, index)
            if transition_id in seen_ids:
                problems = [
                    f"Transition #{index}: duplicate transition id '{transition_id}'"
                ]
            else:
                seen_ids.add(transition_id)
                problems = _load_single_transition(
                    transition_def,
                    transition_id,
                    next(numeric_ids),
                    inline_ids,
                    state_service,
                )
        except Exception as e:
            logger.error(f"Unexpected error loading transition: {e}", exc_info=True)
            problems = [f"Transition #{index}: {type(e).__name__}: {e}"]
        problems = inline_problems + problems
        if problems:
            failed_count += 1
            for problem in problems:
                logger.error(problem)
            errors += problems

    logger.info(
        f"Transition loading complete: {len(transitions) - failed_count} succeeded, "
        f"{failed_count} failed"
    )

    return errors


def _transition_id(transition_def: dict[str, Any], index: int) -> str:
    """The transition's string ID, or a unique label if it has none."""
    transition_id = transition_def.get("id")
    return f"<unnamed #{index}>" if transition_id is None else transition_id


def _register_inline_workflows(
    transition_def: Any, index: int
) -> tuple[list[str], list[str]]:
    """Register the workflows a transition defines inline.

    Args:
        transition_def: Transition definition from config
        index: Position of the definition in the config's "transitions" list

    Returns:
        The IDs that were registered, and a message for each definition that
        could not be
    """
    if not isinstance(transition_def, dict):
        return [], []  # Reported when the transition itself is loaded

    transition_id = _transition_id(transition_def, index)
    registered: list[str] = []
    errors: list[str] = []
    definitions = _reference_list(
        transition_def, "inlineWorkflows", transition_id, errors
    )

    for number, definition in enumerate(definitions):
        label = f"Transition '{transition_id}': inline workflow #{number}"
        if not isinstance(definition, dict):
            errors.append(f"{label} is not an object")
            continue

        workflow_id = definition.get("id")
        if workflow_id is None:  # null reads as absent, as elsewhere
            workflow_id = f"{transition_id}_inline_{number}"
        if not isinstance(workflow_id, str) or not workflow_id:
            errors.append(f"{label}: 'id' must be a non-empty string")
            continue

        actions = definition.get("actions")
        if not isinstance(actions, list) or not actions:
            errors.append(f"{label} ('{workflow_id}') has no actions")
            continue

        try:
            name = definition.get("name") or workflow_id
            # Transform sequential IF actions checking multiple images into a
            # single FIND action
            actions = _optimize_helper_workflow(actions, name)
            registry.register_workflow(workflow_id, actions, name)
            # Its connections and expectations are only in the full definition
            if (
                definition.get("format") == "graph"
                or definition.get("connections")
                or definition.get("expectations")
            ):
                registry.register_workflow_definition(workflow_id, definition)
        except Exception as e:
            errors.append(f"{label} ('{workflow_id}'): {type(e).__name__}: {e}")
            continue

        registered.append(workflow_id)
        logger.debug(f"{label}: registered '{workflow_id}'")

    return registered, errors


def _load_single_transition(
    transition_def: dict[str, Any],
    transition_id: str,
    numeric_id: int,
    inline_ids: list[str],
    state_service: StateService,
) -> list[str]:
    """Load a single transition from its definition.

    Args:
        transition_def: Transition definition from config
        transition_id: The transition's string ID
        numeric_id: Integer ID allocated to this transition
        inline_ids: Workflows this transition defines inline, already registered
        state_service: StateService for looking up states

    Returns:
        Why the transition could not be loaded; empty if it loaded
    """
    transition_type = transition_def.get("type", "OutgoingTransition")

    # Validate required fields
    error = _validate_transition_definition(
        transition_def, transition_id, transition_type
    )
    if error is not None:
        return [error]

    errors: list[str] = []

    # IncomingTransition types don't require a fromState - they represent
    # verification workflows that execute when entering a state
    if transition_type == "IncomingTransition":
        # Look up toState - by string ID, then by name
        to_state_id = transition_def["toState"]
        to_state = state_service.get_state_by_identifier(to_state_id)
        if to_state is None:
            return [f"Transition '{transition_id}': toState '{to_state_id}' not found"]

        # Create the transition object (no fromState for incoming)
        transition = _create_transition_object(
            transition_def,
            transition_id,
            numeric_id,
            None,
            to_state.id,
            state_service,
            errors,
        )

        # Link workflows to the transition
        if not _link_workflows_to_transition(
            transition_def, transition, transition_id, inline_ids, errors
        ):
            logger.warning(
                f"Transition '{transition_id}': No workflows linked (this may be intentional)"
            )
        if errors:
            return errors

        # Add to target state's incoming_transitions
        to_state.incoming_transitions.append(transition)  # type: ignore[arg-type]
        logger.info(
            f"Loaded IncomingTransition '{transition_id}' to state '{to_state.name}' "
            f"with {len(transition.workflow_ids)} workflows"
        )
        return []

    # OutgoingTransition - requires both fromState and toState
    # Look up states by identifier (string ID first, then name)
    from_state_id = transition_def["fromState"]
    from_state = state_service.get_state_by_identifier(from_state_id)
    if from_state is None:
        return [
            f"Transition '{transition_id}': fromState '{from_state_id}' not found"
        ]

    # Look up toState - by string ID, then by name
    to_state_id = transition_def["toState"]
    to_state = state_service.get_state_by_identifier(to_state_id)
    if to_state is None:
        return [f"Transition '{transition_id}': toState '{to_state_id}' not found"]

    # Create the transition object
    transition = _create_transition_object(
        transition_def,
        transition_id,
        numeric_id,
        from_state.id,
        to_state.id,
        state_service,
        errors,
    )

    # Link workflows to the transition
    if not _link_workflows_to_transition(
        transition_def, transition, transition_id, inline_ids, errors
    ):
        # Log warning but don't fail - transition may not need workflows
        logger.warning(
            f"Transition '{transition_id}': No workflows linked (this may be intentional)"
        )
    if errors:
        return errors

    # Add transition to the source state
    from_state.add_transition(transition)  # type: ignore[arg-type]

    logger.debug(
        f"ADDED transition '{transition_id}' to state '{from_state.name}' - state now has {len(from_state.transitions)} transitions"
    )

    return []


def _validate_transition_definition(
    transition_def: dict[str, Any], transition_id: str, transition_type: str
) -> str | None:
    """Validate that a transition definition has all required fields.

    Args:
        transition_def: Transition definition to validate
        transition_id: ID of transition (for error messages)
        transition_type: Type of transition (OutgoingTransition or IncomingTransition)

    Returns:
        None if valid, otherwise what is wrong with the definition
    """
    # All transitions require a toState
    if "toState" not in transition_def:
        return f"Transition '{transition_id}': missing required field 'toState'"

    # OutgoingTransitions require a fromState
    # IncomingTransitions do not (they represent arrival from any source)
    if transition_type == "OutgoingTransition" and "fromState" not in transition_def:
        return (
            f"Transition '{transition_id}': OutgoingTransition missing required "
            "field 'fromState'"
        )

    return None


def _create_transition_object(
    transition_def: dict[str, Any],
    transition_id: str,
    numeric_id: int,
    from_state_int_id: int | None,
    to_state_int_id: int | None,
    state_service: StateService,
    errors: list[str],
) -> TaskSequenceStateTransition:
    """Create a TaskSequenceStateTransition object from config.

    Args:
        transition_def: Transition definition from config
        transition_id: The transition's string ID
        numeric_id: Integer ID allocated to this transition
        from_state_int_id: Integer ID of source state
        to_state_int_id: Integer ID of target state
        state_service: StateService for looking up additional states
        errors: Receives a message for each state reference that cannot be honoured

    Returns:
        TaskSequenceStateTransition object
    """
    # Create the transition with basic properties including the ID
    transition = TaskSequenceStateTransition(
        id=numeric_id,
        name=transition_def.get("type", "Transition"),
        description=f"Transition {transition_id}",
        path_cost=1,  # Default cost
    )

    # Set source states
    if from_state_int_id is not None:
        transition.from_states.add(from_state_int_id)

    # Set target states (activate)
    if to_state_int_id is not None:
        transition.activate.add(to_state_int_id)

    # Parse stays_visible
    stays_visible_value = transition_def.get("staysVisible", False)
    if isinstance(stays_visible_value, bool):
        transition.stays_visible = (
            StaysVisible.TRUE if stays_visible_value else StaysVisible.FALSE
        )
    elif isinstance(stays_visible_value, str):
        try:
            transition.stays_visible = StaysVisible[stays_visible_value.upper()]
        except KeyError:
            logger.warning(
                f"Transition '{transition_id}': invalid staysVisible value "
                f"'{stays_visible_value}', using FALSE"
            )
            transition.stays_visible = StaysVisible.FALSE

    # activateStates adds states to activate, deactivateStates states to exit
    for key, target in (
        ("activateStates", transition.activate),
        ("deactivateStates", transition.exit),
    ):
        for identifier in _reference_list(transition_def, key, transition_id, errors):
            state = state_service.get_state_by_identifier(identifier)
            if state and state.id is not None:
                target.add(state.id)
            else:
                errors.append(
                    f"Transition '{transition_id}': {key} entry '{identifier}' "
                    "names no state"
                )

    # Optional: parse timeout and retryCount (not currently used by TaskSequenceStateTransition)
    # These could be stored in metadata or used by execution layer
    timeout = transition_def.get("timeout")
    retry_count = transition_def.get("retryCount")
    if timeout is not None or retry_count is not None:
        logger.debug(
            f"Transition '{transition_id}': timeout={timeout}, retryCount={retry_count} "
            "(not currently stored in transition object)"
        )

    return transition


def _reference_list(
    transition_def: dict[str, Any], key: str, transition_id: str, errors: list[str]
) -> list[Any]:
    """Read an optional list of references; absent and null both mean none."""
    value = transition_def.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        errors.append(
            f"Transition '{transition_id}': '{key}' must be a list, "
            f"got {type(value).__name__}"
        )
        return []
    return value


def _link_workflows_to_transition(
    transition_def: dict[str, Any],
    transition: TaskSequenceStateTransition,
    transition_id: str,
    inline_ids: list[str],
    errors: list[str],
) -> bool:
    """Link workflows/processes to a transition.

    Args:
        transition_def: Transition definition from config
        transition: Transition object to link workflows to
        transition_id: ID of transition (for error messages)
        inline_ids: Workflows this transition defines inline, already registered
        errors: Receives a message for each workflow reference that cannot be
            honoured

    Returns:
        True if at least one workflow was linked, False otherwise
    """
    for workflow_id in _reference_list(
        transition_def, "workflows", transition_id, errors
    ):
        if registry.get_workflow(workflow_id) is None:
            errors.append(
                f"Transition '{transition_id}': workflow '{workflow_id}' "
                "is not registered"
            )
            continue

        # Store workflow ID in transition for later execution
        transition.workflow_ids.append(workflow_id)

    # An inline workflow also listed in "workflows" is already linked
    for workflow_id in inline_ids:
        if workflow_id not in transition.workflow_ids:
            transition.workflow_ids.append(workflow_id)

    return bool(transition.workflow_ids)


# Additional helper functions for future expansion


def get_transition_statistics(state_service: StateService) -> dict[str, Any]:
    """Get statistics about loaded transitions.

    Args:
        state_service: StateService to analyze

    Returns:
        Dictionary with transition statistics
    """
    total_transitions = 0
    states_with_transitions = 0
    max_transitions_per_state = 0

    for state in state_service.get_all_states():
        transition_count = len(state.transitions)
        total_transitions += transition_count

        if transition_count > 0:
            states_with_transitions += 1
            max_transitions_per_state = max(max_transitions_per_state, transition_count)

    return {
        "total_transitions": total_transitions,
        "total_states": len(state_service.get_all_states()),
        "states_with_transitions": states_with_transitions,
        "states_without_transitions": len(state_service.get_all_states())
        - states_with_transitions,
        "max_transitions_per_state": max_transitions_per_state,
        "avg_transitions_per_state": (
            total_transitions / len(state_service.get_all_states())
            if len(state_service.get_all_states()) > 0
            else 0
        ),
    }


def _optimize_helper_workflow(
    actions: list[dict[str, Any]], workflow_name: str
) -> list[dict[str, Any]]:
    """Optimize helper workflows by converting sequential IF checks into a single FIND action.

    Helper workflows like "Find Any Image: StateName" typically have multiple IF actions
    that check if individual images exist. This is inefficient because it goes on after a find.

    This function transforms such workflows into a single FIND action with multiple images
    and FIRST strategy, which succeeds at the first image that is found. A workflow that does
    anything besides these checks is left as it is.

    Args:
        actions: List of actions from the inline workflow
        workflow_name: Name of the workflow (for detection)

    Returns:
        Optimized list of actions
    """
    # Only optimize "Find Any Image" helper workflows
    if not workflow_name.startswith("Find Any Image"):
        return actions

    # Extract all image IDs from IF actions
    image_ids = []
    for action in actions:
        config = action.get("config") or {}
        condition = config.get("condition") or {}
        image_id = condition.get("imageId")
        if (
            action.get("type") != "IF"
            or condition.get("type") != "image_exists"
            or not image_id
            or config.get("thenActions")
            or config.get("elseActions")
        ):
            return actions  # The FIND would leave this out
        image_ids.append(image_id)

    # If we found multiple image checks, create an optimized FIND action
    if len(image_ids) > 1:
        logger.info(
            f"Optimizing helper workflow '{workflow_name}': "
            f"replacing {len(image_ids)} sequential IF checks with single FIND action"
        )

        # Create a single FIND action with all images
        optimized_action = {
            "id": f"optimized-find-{actions[0].get('id', 'unknown')}",
            "type": "FIND",
            "config": {
                "target": {
                    "type": "image",
                    "imageIds": image_ids,
                    # Stop at the first image that is found
                    "searchOptions": {"searchStrategy": "FIRST"},
                },
            },
        }

        return [optimized_action]

    # If only one image or no optimization needed, return original actions
    return actions


def validate_transition_graph(state_service: StateService) -> list[str]:
    """Validate the loaded transition graph for common issues.

    Args:
        state_service: StateService to validate

    Returns:
        List of warning/error messages (empty if no issues found)
    """
    issues = []

    # Check for states with no outgoing transitions (except intended final states)
    states_without_outgoing = []
    for state in state_service.get_all_states():
        if len(state.transitions) == 0:
            states_without_outgoing.append(state.name)

    if states_without_outgoing:
        issues.append(
            f"States with no outgoing transitions: {', '.join(states_without_outgoing)}"
        )

    # Check for unreachable states (states with no incoming transitions)
    all_target_states = set()
    for state in state_service.get_all_states():
        for transition in state.transitions:
            all_target_states.update(transition.activate)  # type: ignore[attr-defined]

    unreachable_states = []
    for state in state_service.get_all_states():
        if state.id is not None and state.id not in all_target_states:
            # This state is not the target of any transition
            unreachable_states.append(state.name)

    if unreachable_states:
        issues.append(
            f"Potentially unreachable states: {', '.join(unreachable_states)} "
            "(no incoming transitions)"
        )

    return issues
