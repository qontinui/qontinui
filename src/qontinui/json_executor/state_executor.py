"""Initial states and action executor of a JSON automation run."""

import logging
from typing import Any

from ..action_executors import DelegatingActionExecutor
from ..coordinates import CoordinateService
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

        When automation targets a specific monitor, found coordinates from FIND actions
        are relative to the virtual desktop origin (min x,y across all monitors).
        This method uses CoordinateService to calculate the virtual desktop origin
        and stores it for coordinate conversion in mouse operations.

        IMPORTANT: FIND captures the entire virtual desktop (all monitors combined).
        Match coordinates are relative to the virtual desktop origin, NOT the selected
        monitor's position. To convert to absolute screen coordinates, we add the
        virtual desktop origin (min_x, min_y).

        Args:
            monitor_index: Monitor index (0-based)
        """
        context = self.action_executor.context
        context.monitor_index = monitor_index

        # Use CoordinateService to get virtual desktop origin
        try:
            service = CoordinateService.get_instance()
            desktop = service.get_virtual_desktop()

            # Store virtual desktop origin for backward compatibility
            # (context.monitor_offset_x/y are still used by mouse.py)
            context.monitor_offset_x = desktop.origin_x
            context.monitor_offset_y = desktop.origin_y

            logger.info(
                f"Set monitor {monitor_index}: "
                f"virtual desktop origin=({desktop.origin_x}, {desktop.origin_y}), "
                f"size={desktop.width}x{desktop.height}"
            )
        except Exception as e:
            # Fallback to (0, 0) if service fails
            context.monitor_offset_x = 0
            context.monitor_offset_y = 0
            logger.warning(
                f"Failed to get virtual desktop info: {e}, using offset (0, 0)"
            )

    def set_monitor_offset(
        self, monitor_index: int, offset_x: int, offset_y: int
    ) -> None:
        """Set monitor offset for coordinate conversion (legacy method).

        DEPRECATED: Use set_monitor(monitor_index) instead, which automatically
        calculates the correct virtual desktop origin using CoordinateService.

        This method is kept for backward compatibility with external callers.

        IMPORTANT: The offset_x and offset_y parameters should be the virtual desktop
        origin (min x,y across all monitors), NOT the selected monitor's position.
        FIND captures the entire virtual desktop, so coordinates are relative to the
        virtual desktop origin, not the monitor's position.

        Args:
            monitor_index: Monitor index (0-based)
            offset_x: Virtual desktop origin X (min x across all monitors)
            offset_y: Virtual desktop origin Y (min y across all monitors)
        """
        import warnings

        warnings.warn(
            "set_monitor_offset() is deprecated. Use set_monitor() instead, which "
            "automatically calculates the correct virtual desktop origin using CoordinateService.",
            DeprecationWarning,
            stacklevel=2,
        )

        context = self.action_executor.context
        context.monitor_index = monitor_index
        context.monitor_offset_x = offset_x
        context.monitor_offset_y = offset_y

        logger.warning(
            f"Set monitor offset (DEPRECATED - use set_monitor instead): "
            f"index={monitor_index}, offset=({offset_x}, {offset_y}). "
            f"Note: offset should be virtual desktop origin, not monitor position!"
        )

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
