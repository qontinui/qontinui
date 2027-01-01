"""The "Find Any Image" helper workflows of older web apps, as a single FIND.

From 2025-10-26 to 2025-12-31 the web app gave a transition a helper workflow that is to
succeed when any image of the target state is on the screen: an IF per image, each tried
when the one before was false. An IF whose condition is false has not failed, so such a
workflow succeeds whatever is on the screen.
"""

import logging
from typing import Any

from pydantic import BaseModel, ValidationError

from .models.action import Action
from .models.control_flow import IfActionConfig
from .models.find_actions import WaitActionConfig

logger = logging.getLogger(__name__)


def find_any_image_as_find(workflow: Any) -> Any:
    """Turn a "Find Any Image" helper into one FIND, which fails if it finds nothing.

    Apply it to a workflow before the workflow is stored or registered anywhere: all of
    its users have to see the same actions.

    Args:
        workflow: A workflow as it is in the configuration file

    Returns:
        A copy of the workflow whose only action is a FIND for the images, without the
        connections of the former actions, whatever these were. The workflow itself if it
        is not such a helper, or does or expects anything that the FIND would leave out.
    """
    if not isinstance(workflow, dict):
        return workflow
    name, actions = workflow.get("name"), workflow.get("actions")
    if (
        not isinstance(name, str)
        or not name.startswith("Find Any Image")
        or not isinstance(actions, list)
        or not actions
        or workflow.get("expectations")  # They can name its actions
    ):
        return workflow

    # The helper ends with a WAIT for when no image was found, which does nothing else
    checks = actions[:-1] if _is_timed_wait(actions[-1]) else actions
    image_ids = [_checked_image(action) for action in checks]
    if not image_ids or None in image_ids:
        return workflow

    logger.info(f"Running '{name}' as one FIND for {len(image_ids)} image(s)")
    find = {
        "id": f"optimized-find-{checks[0]['id']}",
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
    return {**workflow, "actions": [find], "connections": {}}


def _is_timed_wait(action: Any) -> bool:
    config = _plain_config(action, "WAIT", WaitActionConfig)
    return config is not None and config.wait_for == "time"


def _checked_image(action: Any) -> str | None:
    """The image that an IF without actions looks for; None for any other action."""
    config = _plain_config(action, "IF", IfActionConfig)
    if config is None or config.then_actions or config.else_actions:
        return None
    if config.condition.type != "image_exists":
        return None
    return config.condition.image_id or None


def _plain_config[Config: BaseModel](
    action: Any, action_type: str, config_class: type[Config]
) -> Config | None:
    """The config of an action of this type that has no settings or expectations."""
    if not isinstance(action, dict) or action.get("type") != action_type:
        return None
    try:
        parsed = Action.model_validate(action)
        config = config_class.model_validate(parsed.config)
    except ValidationError:
        return None  # Reported when the workflow is loaded or run
    beside = parsed.model_dump(
        include={"base", "execution", "expectations"}, exclude_defaults=True
    )
    asks_for_something = any(any(settings.values()) for settings in beside.values() if settings)
    return None if asks_for_something else config
