"""State Loader - loads states from configuration into StateService.

This module implements Phase 2 of the State/Transition Loading Implementation Plan.
It parses state definitions from JSON configuration and creates State objects that
are populated into the StateService.

The loader handles:
- Creating State objects from config definitions
- Looking up Image objects from the registry
- Creating StateImage objects and linking them to states
- Setting state properties (name, description, isInitial)
- Managing ID mapping between string IDs (from config) and integer IDs (library)
- Error handling for missing images or malformed config
"""

import logging
from typing import Any

from pydantic import TypeAdapter

from qontinui import registry
from qontinui.configured_search import configured_search_regions, state_image_monitors
from qontinui.model.element import Image, Pattern
from qontinui.model.search_regions import SearchRegions
from qontinui.model.state.state import StateBuilder
from qontinui.model.state.state_image import StateImage
from qontinui.model.state.state_service import StateService

logger = logging.getLogger(__name__)


def load_states_from_config(
    config: dict[str, Any], state_service: StateService
) -> list[str]:
    """Load all states from configuration and populate StateService.

    This function is the main entry point for Phase 2 of the state loading process.
    It extracts state definitions from the config JSON, creates State objects with
    their identifying images, and adds them to the StateService.

    The function uses the registry to look up Image objects that were previously
    loaded by the runner. For each state, it:
    1. Generates an integer ID from the string ID
    2. Creates a State object using StateBuilder
    3. Creates StateImage objects for each identifying image
    4. Sets state properties (isInitial flag)
    5. Adds the state to the StateService

    Args:
        config: Full configuration dictionary containing "states" array
        state_service: StateService to populate with loaded states

    Returns:
        One message per state that could not be loaded; empty if all loaded

    Example:
        >>> config = {
        ...     "states": [
        ...         {
        ...             "id": "state-start",
        ...             "name": "Start State",
        ...             "description": "Initial state",
        ...             "identifyingImages": ["image-id-1", "image-id-2"],
        ...             "position": {"x": 100, "y": 100},
        ...             "isInitial": true
        ...         }
        ...     ]
        ... }
        >>> state_service = StateService()
        >>> errors = load_states_from_config(config, state_service)
    """
    if "states" not in config:
        logger.warning("No 'states' key found in configuration")
        return []  # Not an error - config may have no states

    states = config["states"]
    if not isinstance(states, list):
        logger.error("Configuration 'states' must be a list")
        return ["Configuration 'states' must be a list"]

    logger.info(f"Loading {len(states)} states from configuration")

    errors: list[str] = []

    for index, state_def in enumerate(states):
        try:
            error = _load_single_state(state_def, index, state_service)
        except Exception as e:
            logger.error(f"Unexpected error loading state: {e}", exc_info=True)
            error = f"State #{index}: {type(e).__name__}: {e}"
        if error is not None:
            logger.error(error)
            errors.append(error)

    registry.register_state_images(state_images_by_id(state_service))

    logger.info(
        f"State loading complete: {len(states) - len(errors)} succeeded, {len(errors)} failed"
    )

    return errors


def state_images_by_id(state_service: StateService) -> dict[str, StateImage]:
    """Get the StateImages that have an ID. Of two with the same ID the first counts."""
    by_id: dict[str, StateImage] = {}
    for state in state_service.get_all_states():
        for state_image in state.state_images:
            if state_image.config_id:
                by_id.setdefault(state_image.config_id, state_image)
    return by_id


def _search_regions(
    state_image: dict[str, Any],
    patterns: list[dict[str, Any]],
    owners: list[int | None],
) -> list[SearchRegions]:
    """Find the regions to search each image of a StateImage in.

    Args:
        state_image: StateImage definition from config
        patterns: Its pattern definitions
        owners: For each image the index of its pattern, or None if it has none

    Returns:
        For each image its regions, empty for the whole screen

    Raises:
        ValueError: A region is not valid; the message names the StateImage
    """
    from ..json_executor.config_parser import StateImage as ConfigStateImage

    if not any(level.get("searchRegions") for level in (state_image, *patterns)):
        return [SearchRegions() for _ in owners]

    name = state_image.get("id") or state_image.get("name")

    def regions_of(level: dict[str, Any]) -> list[dict[str, Any]]:
        regions = level.get("searchRegions") or []
        # The editor gives every region an ID. Those without one are page boxes of
        # the runner's fallback extraction, which are no limit.
        with_id = [r for r in regions if r.get("id")]
        if len(with_id) < len(regions):
            logger.warning(f"Ignoring the search regions of '{name}' that have no id")
        return [
            {**r, "id": str(r["id"]), "name": str(r.get("name") or "")} for r in with_id
        ]

    settings = {
        "id": str(name or ""),
        "source": state_image.get("source") or "",
        "monitors": state_image.get("monitors") or [],
        "searchRegions": regions_of(state_image),
        "patterns": [{"searchRegions": regions_of(p)} for p in patterns],
    }
    try:
        configured = ConfigStateImage.model_validate(settings)
    except ValueError as e:
        raise ValueError(f"The search regions of '{name}' are not valid: {e}") from e
    return [
        configured_search_regions(
            configured, None if owner is None else configured.patterns[owner]
        )
        for owner in owners
    ]


def _monitors(state_image: dict[str, Any]) -> list[int]:
    """The monitors a StateImage is configured to be on."""
    try:
        return TypeAdapter(list[int]).validate_python(state_image.get("monitors") or [])
    except ValueError as e:
        name = state_image.get("id") or state_image.get("name")
        raise ValueError(f"The monitors of '{name}' are not valid: {e}") from e


def _with_search_settings(
    image: Image, similarity: float | None, search_regions: SearchRegions
) -> Image | Pattern:
    """The image to search for, at its own similarity and in its own regions if it
    has any.

    An image without pixels, or a registered value that is no Image, is returned
    as it is: searching for it reports the error, and the rest of the
    configuration still loads.
    """
    if not isinstance(image, Image) or image.is_empty():
        return image
    if similarity is None and search_regions.is_empty():
        return image
    pattern = Pattern.from_image(image)
    pattern.similarity = similarity
    pattern.search_regions = search_regions
    return pattern


def _load_single_state(
    state_def: dict[str, Any], index: int, state_service: StateService
) -> str | None:
    """Load a single state from its definition.

    This helper function handles the loading of one state from the config.
    It performs validation, creates the State object, and populates it with
    StateImage objects.

    Args:
        state_def: State definition from config
        index: Position of the definition in the config's "states" list
        state_service: StateService for ID generation and storage

    Returns:
        None if the state loaded, otherwise why it could not be loaded
    """
    state_id = state_def.get("id", "<unknown>")

    # Validate required fields
    error = _validate_state_definition(state_def, index)
    if error is not None:
        return error

    # Ids and names are both public handles, so neither may repeat
    if state_service.get_int_id(state_id) is not None:
        return f"State #{index}: duplicate state id '{state_id}'"
    name = state_def.get("name", state_id)
    if state_service.get_state_by_name(name) is not None:
        return f"State '{state_id}': duplicate state name '{name}'"

    # Generate integer ID for this state
    int_id = state_service.generate_id_for_string_id(state_id)

    description = state_def.get("description", "")

    # Create State using StateBuilder
    builder = StateBuilder(name).with_description(description)

    # Process images - support both legacy "identifyingImages" and new "stateImages" format
    image_count = 0
    unregistered: list[str] = []
    unregistered_shared: list[str] = []

    # Try new stateImages format first (v2.x)
    state_images_list = state_def.get("stateImages", [])
    if state_images_list:
        logger.debug(
            f"State '{state_id}': processing {len(state_images_list)} stateImages"
        )
        for si in state_images_list:
            if not isinstance(si, dict):
                logger.warning(
                    f"State '{state_id}': skipping non-dict stateImage: {si}"
                )
                continue

            si_id = si.get("id")
            si_name = si.get("name", si_id)
            patterns = si.get("patterns", [])

            shared = bool(si.get("shared", False))
            image_ids = [p.get("imageId") or p.get("image") for p in patterns]
            registered, missing = registry.resolve_state_image(
                None if si_id is None else str(si_id),
                [None if i is None else str(i) for i in image_ids],
            )
            (unregistered_shared if shared else unregistered).extend(
                f"'{image_id}' of '{si_name or '<unnamed>'}'" for image_id in missing
            )
            if not registered:
                if not missing:
                    logger.warning(
                        f"State '{state_id}': stateImage '{si_id}' has no patterns"
                    )
                continue

            owners = registry.resolve_configured_patterns(
                None if si_id is None else str(si_id),
                [image_id for image_id, _ in registered],
                [
                    (None if i is None else str(i), index)
                    for index, i in enumerate(image_ids)
                ],
            )
            search_regions = _search_regions(si, patterns, owners)
            images = [
                _with_search_settings(
                    image,
                    registry.limit_similarity(
                        image_id,
                        None if owner is None else patterns[owner].get("similarity"),
                    ),
                    regions,
                )
                for (image_id, image), owner, regions in zip(
                    registered, owners, search_regions, strict=True
                )
            ]
            state_image = StateImage(
                image=images[0],
                name=si_name or registered[0][0],
                additional_images=images[1:],
                monitors=state_image_monitors(
                    None if si_id is None else str(si_id), _monitors(si)
                ),
                image_ids=[image_id for image_id, _ in registered],
                config_id=None if si_id is None else str(si_id),
            )
            state_image.set_shared(shared)
            threshold = registry.limit_similarity(registered[0][0], si.get("threshold"))
            if threshold is not None:
                state_image.set_similarity(threshold)

            # Apply matchSettings from config if present
            match_settings_dict = si.get("matchSettings")
            if match_settings_dict and isinstance(match_settings_dict, dict):
                try:
                    from ..json_executor.config_parser import MatchSettingsConfig

                    ms_config = MatchSettingsConfig(**match_settings_dict)
                    state_image.set_match_settings(ms_config.to_match_settings())
                except Exception as e:
                    logger.warning(
                        f"State '{state_id}': failed to parse matchSettings: {e}"
                    )

            builder.with_images(state_image)
            image_count += 1
            logger.debug(
                f"State '{state_id}': added stateImage '{si_name}' with {len(images)} pattern(s)"
            )

    # Fall back to legacy identifyingImages format
    else:
        identifying_images = state_def.get("identifyingImages", [])
        if not isinstance(identifying_images, list):
            return (
                f"State '{state_id}': identifyingImages must be a list, "
                f"got {type(identifying_images)}"
            )

        for image_id in identifying_images:
            if not isinstance(image_id, str):
                logger.warning(
                    f"State '{state_id}': skipping non-string image ID: {image_id}"
                )
                continue

            # The ID may name a StateImage with registered pattern images
            registered, missing = registry.resolve_state_image(
                image_id,
                [] if registry.get_state_image_pattern_ids(image_id) else [image_id],
            )
            unregistered += [f"'{missing_id}'" for missing_id in missing]
            if not registered:
                logger.error(
                    f"State '{state_id}': image '{image_id}' not found in registry"
                )
                # Continue loading other images instead of failing completely
                continue
            images = [image for _, image in registered]

            # Create StateImage and add to builder
            state_image = StateImage(
                image=images[0],
                name=image_id,
                additional_images=images[1:],
                monitors=state_image_monitors(image_id, None),
                image_ids=[registered_id for registered_id, _ in registered],
            )
            builder.with_images(state_image)
            image_count += 1

    if image_count == 0:
        state_images_count = len(state_def.get("stateImages", []))
        identifying_images_count = len(state_def.get("identifyingImages", []))
        if state_images_count > 0 or identifying_images_count > 0:
            logger.warning(
                f"State '{state_id}': no valid images found "
                f"(stateImages={state_images_count}, identifyingImages={identifying_images_count})"
            )

    # Build the State object
    state = builder.build()

    # Set the integer ID
    state.id = int_id
    state.unregistered_images = unregistered
    state.unregistered_shared_images = unregistered_shared

    # Store isInitial flag as state property
    # This boolean flag from the config indicates the starting state
    is_initial = state_def.get("isInitial", False)

    if is_initial:
        # Mark as initial state (used by navigation to determine starting points)
        state.is_initial = True
        logger.debug(f"State '{name}' marked as initial state")

    # Optional: parse position (currently not used by State class)
    position = state_def.get("position")
    if position and isinstance(position, dict):
        x = position.get("x")
        y = position.get("y")
        logger.debug(f"State '{name}': position defined at ({x}, {y}) (not stored)")

    # Add state to service
    state_service.add_state(state)

    logger.debug(
        f"Loaded state '{name}': id={int_id}, images={image_count}, initial={is_initial}"
    )

    return None


def _validate_state_definition(state_def: dict[str, Any], index: int) -> str | None:
    """Validate that a state definition has all required fields.

    Checks for the presence of required fields and validates their types.

    Args:
        state_def: State definition to validate
        index: Position of the definition in the config's "states" list

    Returns:
        None if valid, otherwise what is wrong with the definition
    """
    # 'id' is required for mapping
    if "id" not in state_def:
        name = state_def.get("name", "<unnamed>")
        return f"State #{index} ('{name}'): missing required field 'id'"

    state_id = state_def["id"]

    # 'name' is optional but recommended (defaults to id if not present)
    if "name" not in state_def:
        logger.debug(f"State '{state_id}': no 'name' field, using id as name")

    # An unread image key would leave the state with no images and no error
    if "identifying_images" in state_def:
        return (
            f"State '{state_id}': unknown field 'identifying_images', "
            "list the images in 'stateImages'"
        )

    if "stateImages" in state_def and not isinstance(state_def["stateImages"], list):
        return (
            f"State '{state_id}': stateImages must be a list, "
            f"got {type(state_def['stateImages'])}"
        )

    # Validate identifyingImages if present
    if "identifyingImages" in state_def:
        if not isinstance(state_def["identifyingImages"], list):
            return (
                f"State '{state_id}': identifyingImages must be a list, "
                f"got {type(state_def['identifyingImages'])}"
            )

    return None


# Additional helper functions for diagnostics and debugging


def get_state_statistics(state_service: StateService) -> dict[str, Any]:
    """Get statistics about loaded states.

    Provides diagnostic information about the states that have been loaded,
    including counts, image distribution, and initial/final state detection.

    Args:
        state_service: StateService to analyze

    Returns:
        Dictionary with state statistics
    """
    total_states = len(state_service.get_all_states())
    states_with_images = 0
    total_images = 0
    initial_states = []
    max_images_per_state = 0

    for state in state_service.get_all_states():
        image_count = len(state.state_images)
        total_images += image_count

        if image_count > 0:
            states_with_images += 1
            max_images_per_state = max(max_images_per_state, image_count)

        # Detect initial states by probability
        if state.probability_exists == 100:
            initial_states.append(state.name)

    return {
        "total_states": total_states,
        "states_with_images": states_with_images,
        "states_without_images": total_states - states_with_images,
        "total_images": total_images,
        "avg_images_per_state": (
            total_images / total_states if total_states > 0 else 0
        ),
        "max_images_per_state": max_images_per_state,
        "initial_states": initial_states,
    }


def validate_state_images(state_service: StateService) -> list[str]:
    """Validate that all state images are properly configured.

    Checks for common issues with state images such as:
    - States with no identifying images
    - State images with missing or invalid Image objects
    - Duplicate image names within a state

    Args:
        state_service: StateService to validate

    Returns:
        List of warning/error messages (empty if no issues found)
    """
    issues = []

    for state in state_service.get_all_states():
        # Check for states with no images
        if len(state.state_images) == 0:
            issues.append(f"State '{state.name}' has no identifying images")

        # Check for invalid images
        for state_image in state.state_images:
            if state_image.image is None:
                issues.append(
                    f"State '{state.name}': StateImage '{state_image.name}' has null image"
                )
            elif (
                hasattr(state_image.image, "is_empty") and state_image.image.is_empty()
            ):
                issues.append(
                    f"State '{state.name}': StateImage '{state_image.name}' has empty image"
                )

        # Check for duplicate image names
        image_names = [img.name for img in state.state_images if img.name]
        if len(image_names) != len(set(image_names)):
            duplicates = [name for name in image_names if image_names.count(name) > 1]
            issues.append(
                f"State '{state.name}': duplicate image names: {set(duplicates)}"
            )

    return issues


def get_state_summary(state_service: StateService) -> str:
    """Get a human-readable summary of loaded states.

    Creates a formatted summary string showing key information about
    all loaded states, useful for logging and debugging.

    Args:
        state_service: StateService to summarize

    Returns:
        Multi-line string with state summary
    """
    states = state_service.get_all_states()
    if not states:
        return "No states loaded"

    lines = [f"Loaded {len(states)} states:"]

    for state in sorted(states, key=lambda s: s.id or 0):
        string_id = state_service.get_string_id(state.id) if state.id else "N/A"
        image_count = len(state.state_images)
        is_initial = state.probability_exists == 100

        status = []
        if is_initial:
            status.append("INITIAL")

        status_str = f" [{', '.join(status)}]" if status else ""

        lines.append(
            f"  - {state.name} (id={state.id}, string_id={string_id}, "
            f"images={image_count}){status_str}"
        )

    return "\n".join(lines)
