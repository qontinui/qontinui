"""Example of a transition set: one class with every transition that leads to a state.

Its outgoing transitions leave the other states; its incoming one verifies the arrival.
"""

import logging

from qontinui.actions import Action
from qontinui.annotations import (
    incoming_transition,
    outgoing_transition,
    state,
    transition_set,
)
from qontinui.model.element import Image
from qontinui.model.state.state_image import StateImage

logger = logging.getLogger(__name__)


def image(name: str) -> StateImage:
    """An image of a state, from its file, such as home_logo.png."""
    return StateImage(image=Image.from_file(f"{name}.png"), name=name)


# Define states with the @state decorator
@state(name="Home", initial=True)
class HomeState:
    """The home/landing state of the application."""

    def __init__(self):
        self.world_button = image("world_button")
        self.search_button = image("search_button")
        self.unique_logo = image("home_logo")


@state(name="World")
class WorldState:
    """The world/map view state."""

    def __init__(self):
        self.back_button = image("back_button")
        self.island_button = image("island_button")
        self.world_map = image("world_map")


@state(name="Island")
class IslandState:
    """The island detail state."""

    def __init__(self):
        self.home_button = image("home_button")
        self.world_button = image("world_nav_button")
        self.island_view = image("island_view")


# Define transitions, grouped by the state they lead to
@transition_set(to_states=HomeState, description="All transitions to Home state")
class HomeTransitions:
    """Contains all transitions that lead TO the Home state."""

    def __init__(self):
        self.home_state = HomeState()
        self.world_state = WorldState()
        self.island_state = IslandState()
        self.action = Action()

    @outgoing_transition(
        from_state=WorldState, priority=1, description="Navigate from World to Home"
    )
    async def from_world(self) -> bool:
        """Navigate from World state back to Home."""
        logger.info("Navigating from World to Home")
        # Click the back button in World state
        return (await self.action.click(self.world_state.back_button)).is_success

    @outgoing_transition(
        from_state=IslandState, priority=1, description="Navigate from Island to Home"
    )
    async def from_island(self) -> bool:
        """Navigate from Island state back to Home."""
        logger.info("Navigating from Island to Home")
        # Click the home button in Island state
        return (await self.action.click(self.island_state.home_button)).is_success

    @incoming_transition(description="Verify arrival at Home state", required=True)
    async def verify_arrival(self) -> bool:
        """Verify that we have successfully arrived at the Home state."""
        logger.info("Verifying arrival at Home state")

        # Check for presence of home-specific elements
        found_world_button = (await self.action.find(self.home_state.world_button)).is_success
        found_search_button = (await self.action.find(self.home_state.search_button)).is_success

        if found_world_button or found_search_button:
            logger.info("Successfully confirmed Home state is active")
            return True
        else:
            logger.error("Failed to confirm Home state - home elements not found")
            return False


@transition_set(to_states=WorldState, description="All transitions to World state")
class WorldTransitions:
    """Contains all transitions that lead TO the World state."""

    def __init__(self):
        self.home_state = HomeState()
        self.world_state = WorldState()
        self.island_state = IslandState()
        self.action = Action()

    @outgoing_transition(
        from_state=HomeState, priority=1, description="Navigate from Home to World"
    )
    async def from_home(self) -> bool:
        """Navigate from Home state to World."""
        logger.info("Navigating from Home to World")
        # Click the world button in Home state
        return (await self.action.click(self.home_state.world_button)).is_success

    @outgoing_transition(
        from_state=IslandState, priority=2, description="Navigate from Island to World"
    )
    async def from_island(self) -> bool:
        """Navigate from Island state to World."""
        logger.info("Navigating from Island to World")
        # Click the world navigation button in Island state
        return (await self.action.click(self.island_state.world_button)).is_success

    @incoming_transition(description="Verify arrival at World state", timeout=10)
    async def verify_arrival(self) -> bool:
        """Verify that we have successfully arrived at the World state."""
        logger.info("Verifying arrival at World state")

        # Check for the world map
        if (await self.action.find(self.world_state.world_map)).is_success:
            logger.info("Successfully confirmed World state is active")
            return True
        else:
            logger.warning("Failed to confirm World state - world map not found")
            return False


@transition_set(to_states=IslandState, description="All transitions to Island state")
class IslandTransitions:
    """Contains all transitions that lead TO the Island state."""

    def __init__(self):
        self.world_state = WorldState()
        self.island_state = IslandState()
        self.action = Action()

    @outgoing_transition(
        from_state=WorldState, priority=1, description="Navigate from World to Island"
    )
    async def from_world(self) -> bool:
        """Navigate from World state to Island."""
        logger.info("Navigating from World to Island")
        # Click on an island in the world map
        return (await self.action.click(self.world_state.island_button)).is_success

    @incoming_transition(description="Verify arrival at Island state", required=True)
    async def verify_arrival(self) -> bool:
        """Verify that we have successfully arrived at the Island state."""
        logger.info("Verifying arrival at Island state")

        # Check for the island view
        if (await self.action.find(self.island_state.island_view)).is_success:
            logger.info("Successfully confirmed Island state is active")
            return True
        else:
            logger.error("Failed to confirm Island state - island view not found")
            return False


if __name__ == "__main__":
    # Register the transitions of this module and list them. To navigate, execute the
    # transition that the joint table finds: its outgoing method runs first and then the
    # incoming method of the same class.
    import sys

    from qontinui.annotations import TransitionSetProcessor
    from qontinui.model.transition.state_transition_service import (
        StateTransitionService,
    )
    from qontinui.model.transition.state_transitions_joint_table import (
        StateTransitionsJointTable,
    )

    joint_table = StateTransitionsJointTable()
    processor = TransitionSetProcessor(joint_table, StateTransitionService())
    processor.process_transition_sets(sys.modules[__name__])

    for source, transitions in joint_table.get_all_transitions().items():
        for transition in transitions:
            print(f"{source} -> {transition.to_state}: {transition.description}")
