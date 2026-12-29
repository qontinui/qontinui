"""Initial states and action executor of a JSON automation run."""

import logging
from typing import Any

from ..action_executors import DelegatingActionExecutor
from .config_parser import QontinuiConfig

logger = logging.getLogger(__name__)


class StateExecutor:
    """Holds the states a run starts in and the executor of its actions.

    It runs nothing itself: JSONRunner runs a workflow's actions through
    ``action_executor``, and GO_TO_STATE navigates through navigation_api, which
    knows the states that are active later in the run.

    Attributes:
        config: Automation configuration with states, transitions, workflows, images.
        active_states: IDs of the states the run starts in.
        current_state: ID of the first of them.
        action_executor: Executor for running individual actions.

    Example:
        >>> config = ConfigParser().parse_file("automation.json")
        >>> executor = StateExecutor(config)
        >>> executor.initialize()
        >>> success = await executor.action_executor.execute_action(action)
    """

    def __init__(self, config: QontinuiConfig) -> None:
        self.config = config
        self.active_states: set[str] = set()
        self.current_state: str | None = None
        self.action_executor = DelegatingActionExecutor(config, state_executor=self)
        self._monitor_manager = None

    def close(self) -> None:
        """Release what the action executor holds open."""
        self.action_executor.close()

    def set_monitor_manager(self, monitor_manager: Any) -> None:
        """Set the monitor manager for multi-monitor support.

        Args:
            monitor_manager: MonitorManager instance
        """
        self._monitor_manager = monitor_manager

    def set_monitor(self, monitor_index: int) -> None:
        """Set the target monitor for automation.

        Args:
            monitor_index: Monitor index (0-based)
        """
        self.action_executor.context.monitor_index = monitor_index
        logger.info(f"Set monitor {monitor_index}")

    def initialize(self, initial_state_ids: list[str] | None = None):
        """Initialize the state machine.

        Args:
            initial_state_ids: Optional list of state IDs to set as initially active.
                If provided, these override any states marked with is_initial=True.
                This is used when running workflows from the Main category that
                specify their own initial states.
        """
        # Reset active states
        self.active_states.clear()
        self.current_state = None

        initial_states = []

        # Priority 1: Use provided initial_state_ids (from workflow)
        if initial_state_ids:
            for state_id in initial_state_ids:
                if state_id in self.config.state_map:
                    state = self.config.state_map[state_id]
                    if not self.current_state:
                        self.current_state = state.id
                    self.active_states.add(state.id)
                    initial_states.append(state.name)
                else:
                    logger.warning(
                        f"Initial state ID '{state_id}' not found in configuration"
                    )

            if initial_states:
                logger.info(
                    f"Initialized with workflow initial states: {', '.join(initial_states)}"
                )
                return

        # Priority 2: Use states marked with is_initial=True
        for state in self.config.states:
            if state.is_initial:
                if not self.current_state:
                    self.current_state = state.id  # Set first as current
                self.active_states.add(state.id)
                initial_states.append(state.name)

        if initial_states:
            if len(initial_states) == 1:
                logger.info(f"Initial state: {initial_states[0]}")
            else:
                logger.info(f"Initial states: {', '.join(initial_states)}")
        elif self.config.states:
            # Priority 3: Use first state as initial if none marked
            self.current_state = self.config.states[0].id
            self.active_states.add(self.current_state)
            logger.info(f"Using first state as initial: {self.config.states[0].name}")

    def get_active_states(self) -> list[str]:
        """Names of the states the run starts in."""
        return [
            self.config.state_map[sid].name
            for sid in self.active_states
            if sid in self.config.state_map
        ]
