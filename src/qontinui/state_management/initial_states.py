"""Initial states management - ported from Qontinui framework.

Manages probabilistic initial state discovery for automation startup and recovery.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Iterable
from typing import TYPE_CHECKING

from ..config.framework_settings import FrameworkSettings
from ..model.state.special.special_state_type import SpecialStateType
from ..model.state.state import State
from .state_detector import StateDetector
from .state_memory import StateMemory

if TYPE_CHECKING:
    from ..model.state.state_service import StateService

logger = logging.getLogger(__name__)


class InitialStates:
    """Manages probabilistic initial state discovery.

    Port of InitialStates from Qontinui framework class.

    InitialStates implements a sophisticated probabilistic approach to establishing the
    starting position in the GUI state space. Rather than assuming a fixed starting point,
    it maintains a weighted set of possible initial state configurations and uses intelligent
    search strategies to determine which states are actually active when automation begins.

    Key features:
    - Probabilistic State Sets: Associates probability weights with potential state combinations
    - Intelligent Search: Searches only for likely states, avoiding costly full scans
    - Mock Support: Simulates initial state selection for testing without GUI interaction
    - Fallback Strategy: Searches all states if no predefined sets are found
    - Recovery Capability: Can re-establish position when automation gets lost

    State selection process:
    1. Define potential initial state sets with probability weights
    2. In mock mode: Randomly select based on probability distribution
    3. In normal mode: Search for states in order of likelihood
    4. If no states found: Fall back to searching all known states
    5. Update StateMemory with discovered active states

    Probability management:
    - Each state set has an integer probability weight (not percentage)
    - Weights of a state set that is added again are summed
    - Higher weights indicate more likely initial configurations
    - Sum can exceed 100 as these are relative weights, not percentages

    Use cases:
    - Starting automation from unknown GUI position
    - Handling multiple possible application entry points
    - Recovering from navigation failures or unexpected states
    - Testing automation logic with simulated state configurations
    - Supporting applications with variable startup sequences

    Example usage:
        # Define possible initial states with probabilities
        initial_states.add_state_set(70, "LoginPage")  # 70% chance
        initial_states.add_state_set(20, "Dashboard")  # 20% chance
        initial_states.add_state_set(10, "MainMenu")   # 10% chance

        # Find which states are actually active
        await initial_states.find_initial_states()

    In the model-based approach, InitialStates embodies the framework's adaptability to
    uncertain starting conditions. Unlike rigid scripts that assume fixed entry points,
    this component enables automation that can begin from various GUI positions and
    intelligently determine its location before proceeding with tasks.

    This probabilistic approach is essential for:
    - Web applications with session-based navigation
    - Desktop applications with persistent state
    - Mobile apps with deep linking or notifications
    - Any GUI where the starting position varies
    """

    def __init__(
        self,
        state_finder: StateDetector | None = None,
        state_memory: StateMemory | None = None,
        all_states_in_project_service: StateService | None = None,
    ) -> None:
        """Initialize InitialStates.

        Args:
            state_finder: Detector for finding states
            state_memory: Current state memory
            all_states_in_project_service: Service for accessing state definitions
        """
        self.state_finder = state_finder
        self.state_memory = state_memory
        self.all_states_in_project_service = all_states_in_project_service

        self.potential_active_states: dict[frozenset[int], int] = {}
        """Maps each potential set of state IDs to its probability weight."""

    def add_state_set_from_states(self, probability: int, *states: State) -> None:
        """Add a potential initial state set with its probability weight.

        Registers a combination of states that might be active when automation
        begins, along with a weight indicating how likely this combination is.
        Higher weights make the state set more likely to be selected in mock
        mode or searched first in normal mode.

        Args:
            probability: Weight for this state set (must be positive)
            states: Variable number of State objects forming the set
        """
        if probability <= 0:
            return

        self._add_state_ids(probability, (state.id for state in states))

    def add_state_set(self, probability: int, *state_names: str) -> None:
        """Add a potential initial state set using state names.

        Convenience method that accepts state names instead of State objects.
        Names are resolved to states through StateService. Invalid names are
        silently ignored, allowing flexible configuration.

        Args:
            probability: Weight for this state set (must be positive)
            state_names: Variable number of state names forming the set
        """
        if probability <= 0:
            return

        if not self.all_states_in_project_service:
            return

        states = map(self.all_states_in_project_service.get_state_by_name, state_names)
        self._add_state_ids(probability, (state.id for state in states if state))

    def _add_state_ids(self, probability: int, state_ids: Iterable[int | None]) -> None:
        ids = frozenset(id for id in state_ids if id is not None)
        if ids:
            weight = self.potential_active_states.get(ids, 0)
            self.potential_active_states[ids] = weight + probability

    async def find_initial_states(self) -> None:
        """Discover and activate the initial states for automation.

        Main entry point that determines which states are currently active.
        Behavior depends on FrameworkSettings.core.mock:
        - Mock mode: Randomly selects from defined state sets
        - Normal mode: Searches screen for actual states

        Side effects:
        - Updates StateMemory with discovered active states
        - Resets state probabilities to base values
        - Prints results to Report for debugging
        """
        logger.info("Finding initial states")

        if FrameworkSettings.get_instance().core.mock:
            self._mock_initial_states()
        else:
            await self._search_for_initial_states()

    def _mock_initial_states(self) -> None:
        """Simulate initial state selection for testing without GUI interaction.

        Uses weighted random selection to choose a state set from the defined
        potential states. Selected states are activated in StateMemory without
        actual screen verification, enabling unit testing and development.

        The probabilities of the selected states are reset to their base values.
        """
        if not self.potential_active_states:
            logger.warning("No potential active states defined")
            return

        if not self.state_memory or not self.all_states_in_project_service:
            return

        [state_ids] = random.choices(
            list(self.potential_active_states),
            weights=list(self.potential_active_states.values()),
        )
        logger.info(f"Selected {len(state_ids)} initial states")

        for state_id in state_ids:
            self.state_memory.add_active_state(state_id)
            state = self.all_states_in_project_service.get_state(state_id)
            if state:
                state.set_probability_to_base_probability()
                logger.debug(f"Activated state: {state.name} (ID: {state_id})")

        active_names = self.state_memory.get_active_state_names()
        logger.info(f"Initial states are: {', '.join(active_names)}")

    async def _search_for_initial_states(self) -> None:
        """Search for initial states on the actual screen.

        Attempts to find active states by searching for predefined potential
        state sets. If no states are found, falls back to searching for all
        known states individually. This two-phase approach balances efficiency
        with completeness.
        """
        likely_first = sorted(
            self.potential_active_states,
            key=lambda state_ids: self.potential_active_states[state_ids],
            reverse=True,
        )
        found = await self._search_for_states(
            state_id for state_ids in likely_first for state_id in sorted(state_ids)
        )

        if not found and self.all_states_in_project_service:
            await self._search_for_states(
                state.id
                for state in self.all_states_in_project_service.get_all_states()
                if state.id is not None and state.name != str(SpecialStateType.UNKNOWN)
            )

    async def _search_for_states(self, state_ids: Iterable[int]) -> bool:
        """Search the screen for each of the states, once and in the given order.

        Found states are added to StateMemory by the StateDetector.

        Args:
            state_ids: States to search for

        Returns:
            True if any of them was found
        """
        if not self.state_finder:
            return False

        found = False
        for state_id in dict.fromkeys(state_ids):
            found |= await self.state_finder.find_state(state_id)
        return found
