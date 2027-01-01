"""Puts what the actions of a configuration look up where they find it.

Actions and navigation find images, workflows, regions and locations in the shared
registry, and the states in navigation_api, which hands the workflows of a transition
to an executor.
"""

import logging
from typing import TYPE_CHECKING, Any

from .. import navigation_api, registry
from ..action_executors.base import failure_reason
from ..config import Action, Workflow
from ..execution.coroutine_runner import run_coroutine_sync
from ..model.element import Image, Position

if TYPE_CHECKING:
    from ..action_executors import DelegatingActionExecutor
    from .config_parser import QontinuiConfig, StatePlace

logger = logging.getLogger(__name__)


class TransitionWorkflowExecutor:
    """Runs a transition's workflows as RUN_WORKFLOW runs a nested one."""

    def __init__(self, action_executor: "DelegatingActionExecutor") -> None:
        self.action_executor = action_executor

    def execute_workflow(
        self, workflow_id: str, transition_context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        action = Action(
            id=(transition_context or {}).get("transition_id", workflow_id),
            type="RUN_WORKFLOW",
            config={"workflowId": workflow_id},
        )
        outcome = run_coroutine_sync(self.action_executor.run_action(action))
        return {
            "success": outcome.success,
            "error": failure_reason(outcome.error) if outcome.error else None,
            "halted": self.action_executor.context.halt_reason() is not None,
        }


class NavigationSetup:
    """What one configuration put in shared places, so it can be removed."""

    def __init__(self) -> None:
        self._forget()

    def _forget(self) -> None:
        self._images: dict[str, Image] = {}
        self._workflows: dict[str, Any] = {}
        self._regions: dict[str, dict[str, Any]] = {}
        self._locations: dict[str, dict[str, Any]] = {}
        self._navigation: object | None = None

    def load(self, config: "QontinuiConfig", data: dict[str, Any]) -> None:
        """Register what actions look up, then load states and transitions.

        Args:
            config: Parsed configuration, with its images saved to files. Gets the
                workflows that transitions define inline.
            data: The same configuration as read from its file

        Raises:
            NavigationConfigurationError: A state or transition cannot be loaded
        """
        for asset in config.images:
            if not asset.file_path:
                continue  # Saving it failed; navigation reports it as missing
            image = Image.from_file(asset.file_path)
            registry.register_image(asset.id, image, asset.file_path, asset.name)
            self._images[asset.id] = image

        for workflow in config.workflows:
            registry.register_workflow(workflow.id, workflow, workflow.name)
            self._workflows[workflow.id] = workflow

        self._register_places(config)

        before = registry.snapshot_workflows()[0]
        navigation_api.load_configuration(data)
        self._navigation = navigation_api.get_loaded_configuration()

        for workflow_id in registry.get_all_workflow_ids():
            if workflow_id not in config.workflow_map:
                self._add_inline_workflow(config, workflow_id)
                registered = registry.get_workflow(workflow_id)
                if registered is not before.get(workflow_id):
                    self._workflows[workflow_id] = registered
        # Only now: which action an ID means depends on all of the workflows
        config.action_index.refuse_child_cycles()

    def unload(self) -> None:
        """Take out what load() put in, unless something else has replaced it."""
        registry.unregister_images(self._images)
        registry.unregister_workflows(self._workflows)
        registry.unregister_regions(self._regions)
        registry.unregister_locations(self._locations)
        if self._navigation is not None:
            navigation_api.unload_configuration(self._navigation)
        self._forget()

    def _register_places(self, config: "QontinuiConfig") -> None:
        """Register the regions and locations of all states."""
        for state in config.states:
            for region in state.state_regions:
                if not region.id:
                    continue  # No action can name it
                registry.register_region(
                    region.id,
                    x=region.bounds.get("x", 0),
                    y=region.bounds.get("y", 0),
                    width=region.bounds.get("width", 0),
                    height=region.bounds.get("height", 0),
                    monitors=region.monitors,
                    name=region.name,
                    **self._link(region),
                )
                registered = registry.get_region(region.id)
                assert registered is not None
                self._regions[region.id] = registered
            for location in state.state_locations:
                if not location.id:
                    continue
                image_id = location.reference_image_id
                if image_id and not location.fixed and location.position is None:
                    logger.warning(
                        f"Location '{location.id}' is linked to image '{image_id}', but "
                        "the file gives no position in it. Its centre is used"
                    )
                registry.register_location(
                    location.id,
                    location.x,
                    location.y,
                    monitors=location.monitors,
                    name=location.name,
                    **self._link(location),
                )
                registered = registry.get_location(location.id)
                assert registered is not None
                self._locations[location.id] = registered

    @staticmethod
    def _link(place: "StatePlace") -> dict[str, Any]:
        """What the registry keeps about the image that a place is linked to."""
        at = place.position
        return {
            "reference_image_id": place.reference_image_id,
            "position": at and Position(percent_w=at.percent_w, percent_h=at.percent_h),
            "offset_x": place.offset_x,
            "offset_y": place.offset_y,
            "fixed": place.fixed,
        }

    @staticmethod
    def _add_inline_workflow(config: "QontinuiConfig", workflow_id: str) -> None:
        actions = registry.get_workflow(workflow_id)
        definition = registry.get_workflow_definition(workflow_id)
        if not definition and not isinstance(actions, list):
            return  # Registered by something else than this configuration
        workflow = Workflow.model_validate(
            {
                "version": "1.0.0",
                "connections": {},
                "actions": actions,
                **(definition or {}),
                "id": workflow_id,
                "name": registry.get_workflow_name(workflow_id) or workflow_id,
            }
        )
        config.workflow_map[workflow_id] = workflow
        config.action_index.add(workflow)
