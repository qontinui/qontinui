"""HybridPathFinder - Combines Qontinui's efficiency with Brobot's completeness.

This module implements a hybrid pathfinding approach that:
- Supports multiple start and target states (Brobot feature)
- Uses efficient algorithms (Qontinui advantage)
- Finds paths that activate ALL target states
- Supports multiple pathfinding strategies

Thread Safety:
    HybridPathFinder is thread-safe. All cache and mutable state access is protected by RLock.
"""

import heapq
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, cast

from qontinui.model.transition.enhanced_joint_table import StateTransitionsJointTable
from qontinui.model.transition.enhanced_state_transition import StateTransition, times_failed

logger = logging.getLogger(__name__)


class PathStrategy(Enum):
    """Pathfinding strategy selection."""

    SHORTEST = "bfs"  # Qontinui's BFS for shortest path
    OPTIMAL = "astar"  # The path with the lowest cost
    ALL_PATHS = "recursive"  # Brobot's recursive all-paths
    MOST_RELIABLE = "success"  # Based on success rates


@dataclass
class Path:
    """Represents a path through states with transitions."""

    states: list[int] = field(default_factory=list)
    transitions: list[StateTransition] = field(default_factory=list)
    total_cost: float = 0.0
    total_probability: float = 1.0

    def add_state(
        self, state_id: int, transition: StateTransition | None = None
    ) -> None:
        """Add a state and optional transition to the path."""
        self.states.append(state_id)
        if transition:
            self.transitions.append(transition)

    def copy(self) -> "Path":
        """Create a deep copy of the path."""
        new_path = Path()
        new_path.states = self.states.copy()
        new_path.transitions = self.transitions.copy()
        new_path.total_cost = self.total_cost
        new_path.total_probability = self.total_probability
        return new_path

    def reverse(self) -> None:
        """Reverse the path in place."""
        self.states.reverse()
        self.transitions.reverse()

    def reaches_all(self, target_states: set[int]) -> bool:
        """Check if path reaches all target states.

        This is crucial for multi-state activation - the path must
        enable reaching ALL required states.

        Args:
            target_states: States that must all be reachable

        Returns:
            True if all states are reachable via this path
        """
        # Check if final transition activates all targets
        if self.transitions:
            final_transition = self.transitions[-1]
            return cast(bool, final_transition.activates_all(target_states))

        # If no transitions, check if we're already at all targets
        return target_states.issubset(set(self.states))

    def __len__(self) -> int:
        """Get path length."""
        return len(self.states)


@dataclass
class HybridPathFinder:
    """Hybrid pathfinder combining Qontinui efficiency with Brobot completeness.

    Key features:
    - Multiple start states (current active states)
    - Multiple target states (all states to activate)
    - Configurable strategy selection
    - Path must enable reaching ALL target states

    Thread Safety:
        All methods are thread-safe. Cache access and weight modifications are protected by RLock.
    """

    joint_table: StateTransitionsJointTable
    state_service: Optional["StateService"] = None  # For state metadata

    # Configuration
    max_depth: int = 20
    enable_caching: bool = True
    strategy: PathStrategy = PathStrategy.OPTIMAL

    # Scoring weights (configurable)
    state_cost_weight: float = 0.3
    transition_cost_weight: float = 0.3
    probability_weight: float = 0.2
    reliability_weight: float = 0.2

    # Cache: paths found while no transition had failed
    _path_cache: dict[tuple[frozenset[int], frozenset[int], PathStrategy], Path] = (
        field(default_factory=dict)
    )

    # Thread safety
    _lock: threading.RLock = field(
        default_factory=threading.RLock, repr=False, compare=False
    )
    """Lock for thread-safe access to cache and weights."""

    def find_path_to_states(
        self,
        start_states: set[int],
        target_states: set[int],
        strategy: PathStrategy | None = None,
    ) -> Path | None:
        """Find path considering multiple active states and targets.

        This is the main entry point that ensures ALL target states
        can be activated from the current active states.

        Args:
            start_states: Current active state IDs
            target_states: ALL states that must be activated
            strategy: Override default strategy

        Returns:
            Path that reaches all targets or None

        Thread Safety:
            Protected by lock for cache access and concurrent pathfinding.
        """
        if not start_states or not target_states:
            logger.warning("Empty start or target states")
            return None

        # Check cache with lock
        strategy = strategy or self.strategy
        cache_key = (frozenset(start_states), frozenset(target_states), strategy)
        with self._lock:
            if self.enable_caching and cache_key in self._path_cache:
                cached_path = self._path_cache[cache_key]
                if not times_failed(cached_path.transitions):
                    logger.debug("Returning cached path")
                    return cached_path
                del self._path_cache[cache_key]

        logger.info(
            f"Finding path from {len(start_states)} states to "
            f"{len(target_states)} targets using {strategy.value}"
        )

        # Execute appropriate strategy (outside lock to allow concurrent pathfinding)
        path = None
        if strategy == PathStrategy.SHORTEST:
            path = self._find_shortest_path(start_states, target_states)
        elif strategy == PathStrategy.OPTIMAL:
            path = self._find_optimal_path(start_states, target_states)
        elif strategy == PathStrategy.ALL_PATHS:
            paths = self._find_all_paths_recursive(start_states, target_states)
            if paths:
                path = self._select_best_path(paths)
        elif strategy == PathStrategy.MOST_RELIABLE:
            path = self._find_most_reliable_path(start_states, target_states)

        # Cache result with lock. Once a transition has failed, its cost changes with
        # time. A path found before stays the best one if its own transitions have not.
        if (
            self.enable_caching
            and path
            and not times_failed(self.joint_table.get_all_transitions())
        ):
            with self._lock:
                self._path_cache[cache_key] = path

        if path:
            logger.info(
                f"Found path with {len(path)} states, cost={path.total_cost:.2f}"
            )
        else:
            logger.warning("No path found")

        return path

    def find_all_paths(
        self, start_states: set[int], target_states: set[int], max_paths: int = 10
    ) -> list[Path]:
        """Find all paths to activate target states (Brobot style).

        Args:
            start_states: Current active state IDs
            target_states: ALL states that must be activated
            max_paths: Maximum number of paths to return

        Returns:
            List of valid paths
        """
        return self._find_all_paths_recursive(start_states, target_states, max_paths)

    def _find_shortest_path(
        self, start_states: set[int], target_states: set[int]
    ) -> Path | None:
        """Find shortest path using BFS (Qontinui's efficient approach).

        Args:
            start_states: Starting state IDs
            target_states: Target state IDs

        Returns:
            Shortest path or None
        """
        now = time.monotonic()

        # BFS to find shortest path
        queue: deque[tuple[int, Path]] = deque()

        # Initialize with all start states
        for state_id in start_states:
            path = Path()
            path.add_state(state_id)
            queue.append((state_id, path))

        visited = set(start_states)

        while queue:
            current_state, current_path = queue.popleft()

            # Check depth limit
            if len(current_path) > self.max_depth:
                continue

            # Get transitions from current state
            transitions = self.joint_table.get_transitions_from(current_state)

            for transition in transitions:
                # Check if this transition activates ALL target states
                if transition.activates_all(target_states):
                    # Found a valid path
                    final_path = current_path.copy()
                    final_path.add_state(-1, transition)  # -1 placeholder for targets
                    self._calculate_path_score(final_path, now)
                    return final_path

                # Otherwise, explore states this transition activates
                for next_state in transition.activate:
                    if next_state not in visited:
                        visited.add(next_state)
                        new_path = current_path.copy()
                        new_path.add_state(next_state, transition)
                        queue.append((next_state, new_path))

        return None

    def _find_optimal_path(
        self, start_states: set[int], target_states: set[int]
    ) -> Path | None:
        """Find the path with the lowest cost, by Dijkstra's algorithm.

        Args:
            start_states: Starting state IDs
            target_states: Target state IDs

        Returns:
            Optimal path or None
        """
        now = time.monotonic()

        # Priority queue: (cost, counter, state_id, path), -1 for the targets
        heap: list[tuple[float, int, int, Path]] = []
        counter = 0

        # Initialize with all start states
        for state_id in start_states:
            path = Path()
            path.add_state(state_id)
            heapq.heappush(heap, (0.0, counter, state_id, path))
            counter += 1

        visited: set[int] = set()

        while heap:
            _, _, current_state, current_path = heapq.heappop(heap)

            if current_state == -1:
                self._calculate_path_score(current_path, now)
                return current_path

            # The first path to a state is the cheapest
            if current_state in visited:
                continue
            visited.add(current_state)

            # Check depth limit
            if len(current_path) > self.max_depth:
                continue

            # Get transitions from current state
            transitions = self.joint_table.get_transitions_from(current_state)

            for transition in transitions:
                # A path that reaches ALL target states waits for the cheaper ones
                if transition.activates_all(target_states):
                    final_path = current_path.copy()
                    final_path.add_state(-1, transition)
                    counter += 1
                    cost = self._calculate_path_cost(final_path, now)
                    heapq.heappush(heap, (cost, counter, -1, final_path))
                    continue

                # Explore states this transition activates
                for next_state in transition.activate:
                    new_path = current_path.copy()
                    new_path.add_state(next_state, transition)

                    counter += 1
                    cost = self._calculate_path_cost(new_path, now)
                    heapq.heappush(heap, (cost, counter, next_state, new_path))

        return None

    def _find_all_paths_recursive(
        self, start_states: set[int], target_states: set[int], max_paths: int = 10
    ) -> list[Path]:
        """Find all paths using recursive DFS (Brobot's approach).

        Args:
            start_states: Starting state IDs
            target_states: Target state IDs
            max_paths: Maximum paths to find

        Returns:
            List of all valid paths
        """
        now = time.monotonic()
        all_paths: list[Path] = []

        def recurse(current_state: int, current_path: Path, visited: set[int]):
            if len(all_paths) >= max_paths:
                return

            if len(current_path) > self.max_depth:
                return

            # Get transitions from current state
            transitions = self.joint_table.get_transitions_from(current_state)

            for transition in transitions:
                # Check if this transition activates ALL target states
                if transition.activates_all(target_states):
                    # Found a valid path
                    final_path = current_path.copy()
                    final_path.add_state(-1, transition)
                    self._calculate_path_score(final_path, now)
                    all_paths.append(final_path)

                    if len(all_paths) >= max_paths:
                        return

                # Explore further
                for next_state in transition.activate:
                    if next_state not in visited:
                        new_visited = visited.copy()
                        new_visited.add(next_state)
                        new_path = current_path.copy()
                        new_path.add_state(next_state, transition)
                        recurse(next_state, new_path, new_visited)

        # Start recursion from all start states
        for start_state in start_states:
            initial_path = Path()
            initial_path.add_state(start_state)
            recurse(start_state, initial_path, {start_state})

        return all_paths

    def _find_most_reliable_path(
        self, start_states: set[int], target_states: set[int]
    ) -> Path | None:
        """Find path with highest success rate.

        Args:
            start_states: Starting state IDs
            target_states: Target state IDs

        Returns:
            Most reliable path or None

        Thread Safety:
            Protected by lock for weight modifications.
        """
        # Held for the whole search, so that no other one uses these weights
        with self._lock:
            old_reliability = self.reliability_weight
            old_state_cost = self.state_cost_weight
            old_transition_cost = self.transition_cost_weight
            old_probability = self.probability_weight

            self.reliability_weight = 0.7
            self.state_cost_weight = 0.1
            self.transition_cost_weight = 0.1
            self.probability_weight = 0.1

            try:
                return self._find_optimal_path(start_states, target_states)
            finally:
                self.reliability_weight = old_reliability
                self.state_cost_weight = old_state_cost
                self.transition_cost_weight = old_transition_cost
                self.probability_weight = old_probability

    def _calculate_path_score(self, path: Path, now: float) -> None:
        """Calculate comprehensive path score.

        Combines:
        - State costs (from Brobot)
        - Transition costs (from Brobot)
        - Probability weights (from Qontinui)
        - Success rates (hybrid)

        Args:
            path: Path to score
            now: What time.monotonic() gave, the same for the whole search

        Thread Safety:
            Protected by lock for consistent weight access.
        """
        state_cost = 0.0
        transition_cost = 0.0
        total_probability = 1.0
        total_reliability = 1.0

        # Sum state costs
        if self.state_service:
            for state_id in path.states:
                if state_id != -1:  # Skip placeholder
                    state = self.state_service.get_state(state_id)
                    if state:
                        state_cost += state.path_cost

        # Sum transition costs and calculate probabilities
        for transition in path.transitions:
            transition_cost += transition.path_cost
            total_reliability *= transition.get_success_rate(now)

        # Calculate weighted score with lock
        with self._lock:
            path.total_cost = (
                state_cost * self.state_cost_weight
                + transition_cost * self.transition_cost_weight
                + (1.0 - total_probability) * self.probability_weight * 10
                + (1.0 - total_reliability) * self.reliability_weight * 10
            )
        path.total_probability = total_probability

    def _calculate_path_cost(self, path: Path, now: float) -> float:
        """Calculate the cost that the search for the optimal path compares.

        It weighs states, transitions and failures as the score of a finished path
        does, but adds up over the steps, so that no step makes a path cheaper.

        Args:
            path: Path to evaluate
            now: What time.monotonic() gave, the same for the whole search

        Returns:
            Path cost
        """
        state_cost = 0.0
        if self.state_service:
            for state_id in path.states:
                if state_id != -1:  # Skip placeholder
                    state = self.state_service.get_state(state_id)
                    if state:
                        state_cost += state.path_score

        transition_cost = sum(t.path_cost for t in path.transitions)
        unreliability = sum(1.0 - t.get_success_rate(now) for t in path.transitions)
        with self._lock:
            return (
                state_cost * self.state_cost_weight
                + transition_cost * self.transition_cost_weight
                + unreliability * self.reliability_weight * 10
            )

    def _select_best_path(self, paths: list[Path]) -> Path | None:
        """Select best path from a list.

        Args:
            paths: List of paths to choose from

        Returns:
            Best path or None
        """
        if not paths:
            return None

        # Sort by total cost (lower is better)
        paths.sort(key=lambda p: p.total_cost)
        return paths[0]

    def clear_cache(self) -> None:
        """Clear the path cache.

        Thread Safety:
            Protected by lock for concurrent access.
        """
        with self._lock:
            self._path_cache.clear()

    def __str__(self) -> str:
        """String representation.

        Thread Safety:
            Protected by lock for concurrent access.
        """
        with self._lock:
            return (
                f"HybridPathFinder(strategy={self.strategy.value}, "
                f"max_depth={self.max_depth}, "
                f"cache_size={len(self._path_cache)})"
            )


# Placeholder for StateService
class StateService:
    """Placeholder for state service."""

    def get_state(self, state_id: int):
        """Get state by ID."""
        return None
