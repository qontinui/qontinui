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
        ...             "processes": ["process-demo-1"],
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

    for index, transition_def in enumerate(transitions):
        problems: list[str]
        try:
            transition_id = transition_def.get("id")
            if transition_id is None:
                transition_id = f"<unnamed #{index}>"
            if transition_id in seen_ids:
                problems = [
                    f"Transition #{index}: duplicate transition id '{transition_id}'"
                ]
            else:
                seen_ids.add(transition_id)
                problems = _load_single_transition(
                    transition_def, transition_id, next(numeric_ids), state_service
                )
        except Exception as e:
            logger.error(f"Unexpected error loading transition: {e}", exc_info=True)
            problems = [f"Transition #{index}: {type(e).__name__}: {e}"]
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


def _load_single_transition(
    transition_def: dict[str, Any],
    transition_id: str,
    numeric_id: int,
    state_service: StateService,
) -> list[str]:
    """Load a single transition from its definition.

    Args:
        transition_def: Transition definition from config
        transition_id: The transition's string ID
        numeric_id: Integer ID allocated to this transition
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
        # Look up toState - try by name first, then by string ID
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
            transition_def, transition, transition_id, errors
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
    # Look up states by identifier (tries name first, then string ID)
    from_state_id = transition_def["fromState"]
    from_state = state_service.get_state_by_identifier(from_state_id)
    if from_state is None:
        return [
            f"Transition '{transition_id}': fromState '{from_state_id}' not found"
        ]

    # Look up toState - try by name first, then by string ID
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
        transition_def, transition, transition_id, errors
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
    errors: list[str],
) -> bool:
    """Link workflows/processes to a transition.

    Args:
        transition_def: Transition definition from config
        transition: Transition object to link workflows to
        transition_id: ID of transition (for error messages)
        errors: Receives a message for each workflow reference that cannot be
            honoured

    Returns:
        True if at least one workflow was linked, False otherwise
    """
    # Check for regular workflow references
    workflows = _reference_list(transition_def, "workflows", transition_id, errors)

    # Check for inline workflows (workflows defined inline in the transition)
    inline_workflows = transition_def.get("inlineWorkflows", [])
    if not isinstance(inline_workflows, list):
        logger.warning(
            f"Transition '{transition_id}': 'inlineWorkflows' field is not a list"
        )
        inline_workflows = []

    if len(workflows) == 0 and len(inline_workflows) == 0:
        # No workflows specified - this may be intentional (e.g., state just appears)
        return False

    linked_count = 0

    # An id this transition also defines inline is registered and linked below
    inline_ids = [w.get("id") for w in inline_workflows if isinstance(w, dict)]

    # Link regular workflows by ID
    for workflow_id in workflows:
        if registry.get_workflow(workflow_id) is None:
            if workflow_id not in inline_ids:
                errors.append(
                    f"Transition '{transition_id}': workflow '{workflow_id}' "
                    "is not registered"
                )
            continue

        # Store workflow ID in transition for later execution
        transition.workflow_ids.append(workflow_id)
        logger.debug(
            f"Transition '{transition_id}': linked to workflow '{workflow_id}'"
        )
        linked_count += 1

    # Register and link inline workflows
    for idx, inline_workflow_def in enumerate(inline_workflows):
        if not isinstance(inline_workflow_def, dict):
            logger.warning(
                f"Transition '{transition_id}': inlineWorkflow at index {idx} is not a dict"
            )
            continue

        # Get or generate an ID for the inline workflow
        inline_workflow_id = inline_workflow_def.get(
            "id", f"{transition_id}_inline_{idx}"
        )
        inline_workflow_name = inline_workflow_def.get("name", inline_workflow_id)

        # Register the inline workflow directly in the registry
        try:
            # Extract actions from the inline workflow definition
            actions = inline_workflow_def.get("actions", [])
            if not actions:
                logger.warning(
                    f"Transition '{transition_id}': inline workflow at index {idx} has no actions"
                )
                continue

            # Optimize helper workflows before registration
            # Transform sequential IF actions checking multiple images into a single FIND action
            actions = _optimize_helper_workflow(actions, inline_workflow_name)  # type: ignore[arg-type]

            # Register the workflow in the registry with name
            # The registry signature is: register_workflow(id, actions, name)
            registry.register_workflow(
                inline_workflow_id, actions, inline_workflow_name
            )

            # Also store the full workflow definition in the registry for graph execution
            # Check if this is a graph workflow
            if inline_workflow_def.get("format") == "graph":
                # Store the full workflow definition for graph-based execution
                registry.register_workflow_definition(
                    inline_workflow_id, inline_workflow_def
                )
                logger.debug(
                    f"Transition '{transition_id}': registered graph workflow '{inline_workflow_name}' with {len(actions)} actions and connections"
                )
            else:
                logger.debug(
                    f"Transition '{transition_id}': registered sequential workflow '{inline_workflow_name}' with {len(actions)} actions"
                )

            # Store workflow ID in transition for later execution
            transition.workflow_ids.append(inline_workflow_id)
            linked_count += 1
        except Exception as e:
            logger.error(
                f"Transition '{transition_id}': failed to register inline workflow at index {idx}: {e}",
                exc_info=True,
            )

    return linked_count > 0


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
    that check if individual images exist. This is inefficient because it searches sequentially.

    This function transforms such workflows into a single FIND action with multiple images
    and FIRST strategy, which allows parallel/asynchronous searching.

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
        if action.get("type") == "IF":
            config = action.get("config", {})
            condition = config.get("condition", {})
            if condition.get("type") == "image_exists":
                image_id = condition.get("imageId")
                if image_id:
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
                "imageIds": image_ids,
                "findStrategy": "FIRST",  # Search all images asynchronously, stop at first match
                "saveToState": False,  # Don't save results
                "optional": False,  # Verification should fail if no images found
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
