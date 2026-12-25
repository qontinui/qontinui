"""Adapter to integrate MultiState framework with Qontinui.

This adapter bridges MultiState's theoretical framework with Qontinui's practical
GUI automation implementation.
"""

import logging
import os
import sys
from dataclasses import dataclass
from typing import Any, cast

# Add multistate to path
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../../multistate/src")
)

from multistate.core.state import State as MultiState  # noqa: E402
from multistate.dynamics.hidden_states import HiddenStateManager  # noqa: E402
from multistate.manager import StateManager, StateManagerConfig  # noqa: E402
from multistate.pathfinding.multi_target import (  # noqa: E402
    MultiTargetPathFinder,
    SearchStrategy,
)
from multistate.transitions.transition import Transition as MultiTransition  # noqa: E402

from qontinui.model.state.state import State as QontinuiState  # noqa: E402
from qontinui.model.transition.enhanced_state_transition import (
    StaysVisible,
    TaskSequenceStateTransition,
)
from qontinui.model.transition.enhanced_state_transition import (
    TaskSequenceStateTransition as StateTransition,
)
from qontinui.state_management.state_memory import StateMemory  # noqa: E402

logger = logging.getLogger(__name__)


def states_left_by(transition: StateTransition) -> set[int]:
    """IDs of the states a successful transition deactivates.

    The explicit exit states, plus, when the source does not stay visible, every
    from-state. A state the transition also activates is never left: MultiState's
    planner and the JSON state executor both apply activation after
    deactivation. Planning and execution both use this, so they agree.
    """
    left = set(transition.exit)
    if transition.stays_visible == StaysVisible.FALSE:
        left |= transition.from_states
    return left - transition.activate


@dataclass
class StateMapping:
    """Maps between Qontinui and MultiState representations."""

    qontinui_id: int
    multistate_id: str
    qontinui_state: QontinuiState
    multistate_state: MultiState


class MultiStateAdapter:
    """Adapts MultiState framework for use in Qontinui.

    This adapter provides:
    1. State mapping between Qontinui and MultiState
    2. Transition conversion and enhancement
    3. Dynamic transition generation
    4. Occlusion detection for GUI states
    5. Multi-target pathfinding
    """

    def __init__(self, state_memory: StateMemory | None = None) -> None:
        """Initialize the MultiState adapter.

        Args:
            state_memory: Qontinui's state memory to integrate with
        """
        # Initialize MultiState components
        config = StateManagerConfig(
            default_search_strategy=SearchStrategy.DIJKSTRA, log_transitions=True
        )
        self.manager = StateManager(config)
        self.hidden_manager = HiddenStateManager()

        # State mapping
        self.state_mappings: dict[int, StateMapping] = {}
        self.reverse_mappings: dict[str, StateMapping] = {}

        # Transition mapping: MultiState transition ID -> Qontinui transition
        self.transition_mappings: dict[str, StateTransition] = {}

        # Qontinui integration
        self.state_memory = state_memory

        # Track dynamic transitions
        self.dynamic_transitions: dict[str, MultiTransition] = {}

    def register_qontinui_state(self, qontinui_state: QontinuiState) -> MultiState:
        """Register a Qontinui state in MultiState framework.

        Args:
            qontinui_state: Qontinui state to register

        Returns:
            Corresponding MultiState object
        """
        # Keyed on the integer id: names may differ only in case or spacing
        multistate_id = f"state_{qontinui_state.id}"

        logger.debug(
            f"register_qontinui_state: name='{qontinui_state.name}', qontinui_id={qontinui_state.id}, multistate_id='{multistate_id}'"
        )

        # Check if already registered
        if qontinui_state.id is not None and qontinui_state.id in self.state_mappings:
            logger.debug("  -> Already registered, returning existing")
            return self.state_mappings[qontinui_state.id].multistate_state

        # Determine if state is blocking (modal dialogs, etc.)
        blocking = self._is_blocking_state(qontinui_state)

        # Create MultiState representation
        multistate = self.manager.add_state(
            id=multistate_id,
            name=qontinui_state.name,
            blocking=blocking,
            group=self._get_state_group(qontinui_state),
        )

        # Create mapping (only if qontinui_state has a valid ID)
        if qontinui_state.id is None:
            raise ValueError(
                f"Cannot register state '{qontinui_state.name}' without an ID"
            )

        mapping = StateMapping(
            qontinui_id=qontinui_state.id,
            multistate_id=multistate_id,
            qontinui_state=qontinui_state,
            multistate_state=multistate,
        )

        self.state_mappings[qontinui_state.id] = mapping
        self.reverse_mappings[multistate_id] = mapping

        logger.info(
            f"Registered Qontinui state '{qontinui_state.name}' as MultiState '{multistate_id}'"
        )

        return multistate

    def register_qontinui_transition(
        self, transition: StateTransition
    ) -> MultiTransition:
        """Register a Qontinui transition in MultiState framework.

        Args:
            transition: Qontinui transition to register

        Returns:
            Corresponding MultiTransition object
        """
        logger.debug(
            f"register_qontinui_transition: id={transition.id}, name='{transition.name}', from_states={transition.from_states}, activate={transition.activate}"
        )

        # Ensure all states are registered
        from_states = set()
        activate_states = set()
        exit_states = set()

        # Convert from states
        if transition.from_states:
            for state_id in transition.from_states:
                if state_id in self.state_mappings:
                    from_states.add(self.state_mappings[state_id].multistate_id)
                    logger.debug(
                        f"  from_state {state_id} -> '{self.state_mappings[state_id].multistate_id}'"
                    )
                else:
                    logger.debug(
                        f"  ERROR: from_state {state_id} NOT in state_mappings!"
                    )
                    logger.error(
                        f"Transition {transition.id}: from_state ID {state_id} not found in state_mappings. "
                        f"Available mappings: {list(self.state_mappings.keys())}"
                    )

        # Convert activate states (ALL will be activated together)
        for state_id in transition.activate:
            if state_id in self.state_mappings:
                activate_states.add(self.state_mappings[state_id].multistate_id)
                logger.debug(
                    f"  activate {state_id} -> '{self.state_mappings[state_id].multistate_id}'"
                )
            else:
                logger.debug(
                    f"  ERROR: activate state {state_id} NOT in state_mappings!"
                )
                logger.error(
                    f"Transition {transition.id}: activate state ID {state_id} not found in state_mappings. "
                    f"Available mappings: {list(self.state_mappings.keys())}"
                )

        # Convert exit states
        for state_id in states_left_by(transition):
            if state_id in self.state_mappings:
                exit_states.add(self.state_mappings[state_id].multistate_id)

        # Create MultiState transition
        multi_transition_id = f"trans_{transition.id}"
        multi_transition = self.manager.add_transition(
            id=multi_transition_id,
            name=transition.name or f"Transition {transition.id}",
            from_states=list(from_states),
            activate_states=list(activate_states),
            exit_states=list(exit_states),
            path_cost=transition.score,  # Use Brobot's score as path cost
        )

        # Store mapping for reverse lookup during pathfinding
        # Use the actual transition ID from the returned MultiState transition object
        # in case the manager modified it
        actual_multi_id = multi_transition.id
        self.transition_mappings[actual_multi_id] = transition

        logger.info(
            f"Registered transition mapping: Qontinui '{transition.id}' -> MultiState '{actual_multi_id}'"
        )

        return multi_transition

    def detect_occlusions(self, active_state_ids: set[int]) -> list[tuple[int, int]]:
        """Detect which Qontinui states are occluded by others.

        Args:
            active_state_ids: Currently active Qontinui state IDs

        Returns:
            List of (occluding_id, occluded_id) tuples
        """
        # Convert to MultiState representations
        active_multistates = set()
        for state_id in active_state_ids:
            if state_id in self.state_mappings:
                active_multistates.add(self.state_mappings[state_id].multistate_state)

        # Detect occlusions
        occlusions = self.hidden_manager.detect_occlusion(active_multistates)

        # Convert back to Qontinui IDs
        qontinui_occlusions = []
        for occ_relation in occlusions:
            covering_mapping = self.reverse_mappings.get(occ_relation.covering_state.id)
            hidden_mapping = self.reverse_mappings.get(occ_relation.hidden_state.id)

            if covering_mapping and hidden_mapping:
                qontinui_occlusions.append(
                    (covering_mapping.qontinui_id, hidden_mapping.qontinui_id)
                )

        return qontinui_occlusions

    def find_path_to_states(
        self,
        target_state_ids: list[int],
        current_state_ids: set[int] | None = None,
        excluded_transition_ids: set[int] | None = None,
    ) -> list[StateTransition] | None:
        """Find optimal path to reach ALL target states.

        This uses MultiState's multi-target pathfinding to find the optimal
        sequence of transitions to reach all specified states.

        Args:
            target_state_ids: ALL states that must be reached
            current_state_ids: Starting states (uses state_memory if not provided)
            excluded_transition_ids: Transitions the path must not use

        Returns:
            Sequence of Qontinui transitions to execute, or None if impossible
        """
        logger.debug(
            f"find_path_to_states called: target_state_ids={target_state_ids}, current_state_ids={current_state_ids}"
        )

        # Get current states
        if current_state_ids is None and self.state_memory:
            current_state_ids = self.state_memory.active_states
            logger.debug(f"Using state_memory.active_states: {current_state_ids}")

        if not current_state_ids:
            logger.debug("ERROR: No current states for pathfinding")
            logger.warning("No current states for pathfinding")
            return None

        logger.debug(f"State mappings available: {list(self.state_mappings.keys())}")
        logger.debug(f"Transition mappings count: {len(self.transition_mappings)}")

        # Convert to MultiState
        current_multi = set()
        for state_id in current_state_ids:
            if state_id in self.state_mappings:
                mapping = self.state_mappings[state_id]
                current_multi.add(mapping.multistate_state)
                logger.debug(
                    f"Current state {state_id} -> multistate '{mapping.multistate_id}'"
                )
            else:
                logger.debug(
                    f"ERROR: Current state ID {state_id} NOT in state_mappings!"
                )
                logger.error(
                    f"Current state ID {state_id} not found in state_mappings! "
                    f"Available mappings: {list(self.state_mappings.keys())}"
                )

        if not current_multi:
            logger.debug("ERROR: No valid current states found!")
            logger.error(
                f"No valid current states found! Input IDs: {current_state_ids}, "
                f"Available mappings: {list(self.state_mappings.keys())}"
            )
            return None

        target_multi = set()
        for state_id in target_state_ids:
            if state_id in self.state_mappings:
                mapping = self.state_mappings[state_id]
                target_multi.add(mapping.multistate_state)
                logger.debug(
                    f"Target state {state_id} -> multistate '{mapping.multistate_id}'"
                )
            else:
                logger.debug(
                    f"ERROR: Target state ID {state_id} NOT in state_mappings!"
                )
                logger.error(
                    f"Target state ID {state_id} not found in state_mappings! "
                    f"Available mappings: {list(self.state_mappings.keys())}"
                )

        if not target_multi:
            logger.debug("ERROR: No valid target states for pathfinding")
            logger.warning("No valid target states for pathfinding")
            return None

        # Find path using MultiState
        target_ids = [ms.id for ms in target_multi]
        from_ids = {ms.id for ms in current_multi}

        logger.debug(
            f"Calling manager.find_path_to: from_ids={from_ids}, target_ids={target_ids}"
        )

        logger.info(
            f"Finding path: from={from_ids} to={target_ids}, "
            f"registered transitions={len(self.transition_mappings)}"
        )

        # Log available transitions for debugging
        logger.debug(f"Available transitions ({len(self.transition_mappings)}):")
        for trans_id, trans in self.transition_mappings.items():
            logger.debug(
                f"  {trans_id}: from_states={trans.from_states}, activate={trans.activate}"
            )
            logger.debug(
                f"  Available transition: {trans_id} - from_states={trans.from_states}, "
                f"activate={trans.activate}"
            )

        if excluded_transition_ids:
            usable = [
                multi
                for multi_id, multi in self.manager.transitions.items()
                if self.transition_mappings[multi_id].id not in excluded_transition_ids
            ]
            path = MultiTargetPathFinder(
                usable, self.manager.config.default_search_strategy
            ).find_path_to_all(current_multi, target_multi)
        else:
            path = self.manager.find_path_to(target_ids, from_states=from_ids)

        logger.debug(f"manager.find_path_to returned: {path}")

        if not path:
            logger.debug(f"ERROR: No path found from {from_ids} to {target_ids}")
            logger.info(
                f"No path found to states: {target_state_ids}. "
                f"Current multistate IDs: {from_ids}, Target multistate IDs: {target_ids}"
            )
            return None

        # Convert path to Qontinui transitions
        # MultiState returns transition objects - we need to extract IDs and look up Qontinui transitions
        logger.debug(f"Found path with {len(path.transitions_sequence)} transitions")

        # Check if target is already reached (path with 0 transitions)
        if len(path.transitions_sequence) == 0:
            logger.info(
                f"GO_TO_STATE: Target states {target_state_ids} already active - "
                f"transition skipped (no actions needed)"
            )
            logger.debug(
                "Target states already reached - returning empty transition list"
            )
            return []

        logger.info(f"Found path with {len(path.transitions_sequence)} transitions")

        qontinui_transitions = []
        for multi_transition in path.transitions_sequence:
            # Extract the ID from the MultiState Transition object
            multi_transition_id = (
                multi_transition.id
                if hasattr(multi_transition, "id")
                else str(multi_transition)
            )
            logger.debug(f"Processing transition: id={multi_transition_id}")

            if multi_transition_id in self.transition_mappings:
                logger.debug(
                    f"  Found in transition_mappings: {self.transition_mappings[multi_transition_id]}"
                )
                qontinui_transitions.append(
                    self.transition_mappings[multi_transition_id]
                )
            else:
                logger.debug(
                    f"  ERROR: Transition '{multi_transition_id}' NOT in mappings! Available: {list(self.transition_mappings.keys())}"
                )
                logger.warning(
                    f"Transition '{multi_transition_id}' not found in mappings. Available: {list(self.transition_mappings.keys())}"
                )

        logger.debug(f"Converted to {len(qontinui_transitions)} Qontinui transitions")
        logger.info(f"Converted to {len(qontinui_transitions)} Qontinui transitions")
        return qontinui_transitions

    def generate_reveal_transition(
        self, covering_state_id: int, hidden_state_ids: set[int]
    ) -> TaskSequenceStateTransition | None:
        """Generate a reveal transition for hidden states.

        When a covering state (like a modal dialog) closes, this generates
        a transition to reveal the previously hidden states.

        Args:
            covering_state_id: State that is covering others
            hidden_state_ids: States that are hidden

        Returns:
            Dynamic StateTransition to reveal hidden states
        """
        if covering_state_id not in self.state_mappings:
            return None

        covering_multi = self.state_mappings[covering_state_id].multistate_state
        hidden_multi = set()

        for state_id in hidden_state_ids:
            if state_id in self.state_mappings:
                hidden_multi.add(self.state_mappings[state_id].multistate_state)

        if not hidden_multi:
            return None

        # Generate reveal transition in MultiState
        reveal_trans = self.hidden_manager.generate_reveal_transition(
            covering_state=covering_multi, hidden_states=hidden_multi
        )

        # Convert to Qontinui TaskSequenceStateTransition
        qontinui_trans = TaskSequenceStateTransition(
            name=f"Reveal hidden states under {covering_multi.name}",
            activate=hidden_state_ids,
            exit={covering_state_id},
            path_cost=1,  # Reveal transitions are low-cost
        )

        # Track dynamic transition
        self.dynamic_transitions[reveal_trans.id] = reveal_trans

        logger.info(f"Generated reveal transition: {qontinui_trans.name}")
        return qontinui_trans

    def _is_blocking_state(self, state: QontinuiState) -> bool:
        """Determine if a Qontinui state is blocking (modal).

        Args:
            state: Qontinui state to check

        Returns:
            True if state blocks others (like modal dialogs)
        """
        # Check for modal dialog indicators
        modal_indicators = ["modal", "dialog", "popup", "alert", "confirm"]
        state_name_lower = state.name.lower()

        for indicator in modal_indicators:
            if indicator in state_name_lower:
                return True

        # Check if state has blocking property set
        if hasattr(state, "blocking"):
            return cast(bool, state.blocking)

        return False

    def _get_state_group(self, state: QontinuiState) -> str | None:
        """Get the group for a Qontinui state.

        States in the same group activate/deactivate together.

        Args:
            state: Qontinui state

        Returns:
            Group name or None
        """
        # Check for UI component groups
        if "toolbar" in state.name.lower():
            return "workspace_ui"
        elif "sidebar" in state.name.lower():
            return "workspace_ui"
        elif "menu" in state.name.lower() and "main" not in state.name.lower():
            return "menus"
        elif "panel" in state.name.lower():
            return "panels"

        return None

    def sync_with_state_memory(self):
        """Replace MultiState's active states with those in Qontinui's StateMemory."""
        if not self.state_memory:
            return

        # Get Qontinui's active states
        qontinui_active = self.state_memory.active_states

        # Convert to MultiState IDs
        multistate_active = set()
        for state_id in qontinui_active:
            if state_id in self.state_mappings:
                multistate_active.add(self.state_mappings[state_id].multistate_state)

        # Assigned directly: activate_states() only adds, and clears by group
        self.manager.active_states = multistate_active

        logger.debug(f"Synced {len(multistate_active)} active states with MultiState")

    def get_statistics(self) -> dict[str, Any]:
        """Get statistics about the integrated system.

        Returns:
            Dictionary with system statistics
        """
        complexity = self.manager.analyze_complexity()

        return {
            "total_states": len(self.state_mappings),
            "multistate_states": complexity["num_states"],
            "multistate_transitions": complexity["num_transitions"],
            "dynamic_transitions": len(self.dynamic_transitions),
            "active_states": complexity["active_states"],
            "reachable_states": complexity["reachable_states"],
            "groups": complexity["num_groups"],
        }

    # ==================== Trigger Introspection ====================

    def _resolve_multistate_active_set(
        self, active_state_ids: list[str] | None
    ) -> set[Any] | None:
        """Resolve caller-provided state IDs to MultiState ``State`` objects.

        Accepts either MultiState IDs (e.g. ``"state_1"``) or the string
        form of Qontinui integer IDs. Unknown IDs are logged and skipped.

        Returns:
            Set of MultiState ``State`` objects, or ``None`` when the caller
            did not specify any IDs (signalling "use current active set").
        """
        if not active_state_ids:
            return None

        resolved: set[Any] = set()
        for sid in active_state_ids:
            # Direct MultiState ID hit
            if sid in self.reverse_mappings:
                resolved.add(self.reverse_mappings[sid].multistate_state)
                continue
            # Qontinui integer ID (possibly passed as string)
            try:
                qid = int(sid)
            except (TypeError, ValueError):
                logger.warning(
                    "Introspection: unknown state id '%s' (not a MultiState id or Qontinui int)",
                    sid,
                )
                continue
            if qid in self.state_mappings:
                resolved.add(self.state_mappings[qid].multistate_state)
            else:
                logger.warning(
                    "Introspection: Qontinui state id %s has no MultiState mapping", qid
                )
        return resolved

    def _with_temporary_active_states(
        self, active_state_ids: list[str] | None
    ) -> tuple[set[Any] | None, set[Any] | None]:
        """Temporarily swap ``manager.active_states`` for read-only introspection.

        Directly mutates ``self.manager.active_states`` (a ``set``) instead of
        calling :meth:`StateManager.activate_states` / ``deactivate_states``
        because those methods record metrics and history — which we must not
        pollute for a read-only query. Callers MUST pair this with
        :meth:`_restore_active_states`.

        Returns:
            Tuple ``(saved_active_states, temp_active_states)``:
            - ``saved_active_states`` is the previous snapshot to restore, or
              ``None`` when no swap was performed.
            - ``temp_active_states`` is the temporary set that was installed,
              or ``None`` when no swap was performed.
        """
        resolved = self._resolve_multistate_active_set(active_state_ids)
        if resolved is None:
            return None, None
        saved = self.manager.active_states.copy()
        self.manager.active_states = resolved
        return saved, resolved

    def _restore_active_states(self, saved: set[Any] | None) -> None:
        """Restore a previously saved ``active_states`` snapshot, if any."""
        if saved is not None:
            self.manager.active_states = saved

    def get_permitted_triggers(
        self, active_state_ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Return transitions currently permitted, as JSON-friendly dicts.

        Args:
            active_state_ids: Optional list of state IDs describing the
                hypothetical active set for the query. Each entry may be a
                MultiState ID (e.g. ``"state_1"``) or a Qontinui integer
                state ID (stringified). When ``None`` / empty, the manager's
                current active state set is used.

                The manager's active states are temporarily replaced for the
                duration of this call and restored before returning, via
                direct mutation of ``StateManager.active_states`` (bypasses
                metrics/history side effects). This is thread-unsafe — do not
                call concurrently with transition execution on the same
                manager.

        Returns:
            List of dictionaries matching :class:`PermittedTrigger.to_dict()`.
        """
        saved, _ = self._with_temporary_active_states(active_state_ids)
        try:
            triggers = self.manager.permitted_triggers()
            return [t.to_dict() for t in triggers]
        finally:
            self._restore_active_states(saved)

    def get_blocked_triggers(
        self, active_state_ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Return transitions currently blocked with reasons, as JSON-friendly dicts.

        See :meth:`get_permitted_triggers` for argument semantics and the
        thread-safety caveat regarding temporarily swapping active states.

        Returns:
            List of dictionaries matching :class:`BlockedTrigger.to_dict()`.
            Each entry carries a structured ``reason`` string.
        """
        saved, _ = self._with_temporary_active_states(active_state_ids)
        try:
            triggers = self.manager.blocked_triggers()
            return [t.to_dict() for t in triggers]
        finally:
            self._restore_active_states(saved)

    def get_mermaid_diagram(self, active_state_ids: list[str] | None = None) -> str:
        """Generate a Mermaid ``stateDiagram-v2`` for the registered state machine.

        Uses ``PathVisualizer.generate_mermaid`` with the manager's registered
        transitions and active states. When ``active_state_ids`` is provided,
        temporarily swaps the manager's ``active_states`` (same pattern as
        :meth:`get_permitted_triggers`) so the diagram highlights a
        hypothetical active set without polluting metrics/history.

        Args:
            active_state_ids: Optional list of state IDs (MultiState ID or
                Qontinui integer stringified) describing the hypothetical
                active set to highlight. When ``None`` or empty, the manager's
                current active state set is used.

        Returns:
            Mermaid diagram source as a string (empty when no transitions are
            registered).
        """
        # Local import so the qontinui package can still import even if
        # multistate's visualizer is unavailable at import time.
        from multistate.pathfinding.visualizer import PathVisualizer

        saved, _ = self._with_temporary_active_states(active_state_ids)
        try:
            transitions = list(self.manager.transitions.values())
            active = set(self.manager.active_states)
            return cast(
                str,
                PathVisualizer.generate_mermaid(
                    transitions=transitions,
                    active_states=active if active else None,
                ),
            )
        finally:
            self._restore_active_states(saved)
