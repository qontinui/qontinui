"""StateRegistry - Automatic state and transition discovery and management.

This module provides a registry that:
- Automatically discovers decorated states and transitions
- Manages profile-based state filtering
- Handles state and transition registration
- Provides lookup functionality with clear lifecycle (mutable → frozen)
"""

import importlib
import inspect
import logging
import pkgutil
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from qontinui.model.transition.enhanced_joint_table import StateTransitionsJointTable
from qontinui.model.transition.enhanced_state_transition import CodeStateTransition
from qontinui.state_exceptions import StateAlreadyExistsException, StateNotFoundException

from .enhanced_state import get_state_metadata, is_state
from .transition_set import (
    TransitionSetMetadata,
    TransitionType,
    get_transition_metadata,
    get_transitions_from_state,
    get_transitions_to_state,
    is_transition_set,
)

logger = logging.getLogger(__name__)


class RegistryFrozenError(Exception):
    """Raised when attempting to modify a frozen registry."""

    def __init__(self, message: str = "Cannot modify frozen registry") -> None:
        """Initialize with message.

        Args:
            message: Error message
        """
        super().__init__(message)


@dataclass
class StateRegistry:
    """Automatic state and transition discovery and management.

    This is the Python equivalent of Spring's component scanning,
    providing automatic discovery and registration of decorated
    states and transitions.

    Lifecycle:
        1. Construction phase - states/transitions can be registered
        2. Call freeze() to lock the registry
        3. Frozen phase - no more registrations, only queries allowed

    Thread Safety:
        All operations are protected by an internal RLock (reentrant lock).
        Safe to use from multiple threads concurrently.

    Design Philosophy:
        - Clear lifecycle: mutable (construction) → frozen (runtime)
        - Raise exceptions instead of returning None for missing items
        - No Optional returns - explicit error handling
        - Immutable after freeze() - prevents runtime corruption
    """

    # Registered states by name
    states: dict[str, type] = field(default_factory=dict)

    # Registered transitions by name
    transitions: dict[str, type] = field(default_factory=dict)

    # State groups for collective management
    groups: dict[str, set[str]] = field(default_factory=dict)

    # States by profile
    profiles: dict[str, set[str]] = field(default_factory=dict)

    # State ID mapping (for runtime)
    state_ids: dict[str, int] = field(default_factory=dict)
    next_state_id: int = 1

    # Joint table for transitions
    joint_table: StateTransitionsJointTable = field(default_factory=StateTransitionsJointTable)

    # Current active profile
    active_profile: str = "default"

    # Frozen status
    _frozen: bool = field(default=False, init=False, repr=False)

    # Thread safety lock
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def freeze(self) -> None:
        """Freeze registry. No more registrations allowed.

        After calling this method, attempting to register states or transitions
        will raise RegistryFrozenError. This provides a clear lifecycle boundary
        between construction and runtime phases.

        Thread-safe: Can be called from any thread.
        """
        with self._lock:
            self._frozen = True
            logger.info("Registry frozen - no more registrations allowed")

    def is_frozen(self) -> bool:
        """Check if registry is frozen.

        Returns:
            True if frozen, False if still mutable
        """
        with self._lock:
            return self._frozen

    def auto_discover(self, modules: list[str]) -> None:
        """Scan modules and their submodules for @state and @transition_set classes.

        All states are registered before the first transition, so a transition may be
        defined in a module that is scanned before those of its states.

        Args:
            modules: List of module names to scan (e.g., ["myapp.states"])

        Raises:
            RegistryFrozenError: If registry is frozen
            ExceptionGroup: If modules could not be imported or classes could not be
                registered. It holds every error; all other classes are registered.
        """
        with self._lock:
            if self._frozen:
                raise RegistryFrozenError("Cannot auto-discover on frozen registry")

        logger.info(f"Auto-discovering states and transitions in modules: {modules}")

        errors: list[Exception] = []
        # Dictionaries, because a class appears in each module that imports it
        state_classes: dict[type, None] = {}
        transition_classes: dict[type, None] = {}

        for module in self._import_with_submodules(modules, errors):
            for _name, item in inspect.getmembers(module, inspect.isclass):
                if is_state(item):
                    state_classes[item] = None
                if is_transition_set(item):
                    transition_classes[item] = None

        def register_all(classes: Iterable[type], register: Callable[[type], Any]) -> int:
            registered = 0
            for item in classes:
                try:
                    register(item)
                    registered += 1
                except Exception as e:
                    e.add_note(f"While registering {item.__module__}.{item.__qualname__}")
                    errors.append(e)
            return registered

        discovered_states = register_all(state_classes, self.register_state)
        discovered_transitions = register_all(transition_classes, self.register_transition)

        logger.info(
            f"Auto-discovery complete: "
            f"{discovered_states} states, {discovered_transitions} transitions"
        )
        if errors:
            raise ExceptionGroup(
                f"Auto-discovery of states and transitions in {modules} failed", errors
            )

    @staticmethod
    def _import_with_submodules(
        module_names: list[str], errors: list[Exception]
    ) -> list[ModuleType]:
        """Import modules and everything below those that are packages.

        Args:
            module_names: Names of the modules
            errors: Receives the error of each module that cannot be imported

        Returns:
            The imported modules
        """
        imported = []

        def import_one(name: str) -> ModuleType | None:
            try:
                module = importlib.import_module(name)
            except Exception as e:
                e.add_note(f"While importing {name}")
                errors.append(e)
                return None
            imported.append(module)
            return module

        for module_name in module_names:
            module = import_one(module_name)
            # walk_packages imports a package to look into it. import_one has reported
            # the error of one that fails.
            for _finder, name, _ispkg in pkgutil.walk_packages(
                getattr(module, "__path__", []),
                prefix=module_name + ".",
                onerror=lambda _name: None,
            ):
                import_one(name)

        return imported

    def register_state(self, state_class: type) -> int:
        """Register a state class with the registry.

        Args:
            state_class: The state class to register

        Returns:
            Assigned state ID

        Raises:
            RegistryFrozenError: If registry is frozen
            StateAlreadyExistsException: If state name already registered
            ValueError: If state_class is not decorated with @state
        """
        metadata = get_state_metadata(state_class)
        if not metadata:
            raise ValueError(f"{state_class} is not decorated with @state")

        state_name = metadata.name

        # Entire check-then-act sequence is atomic
        with self._lock:
            if self._frozen:
                raise RegistryFrozenError(
                    f"Cannot register state '{state_name}' - registry is frozen"
                )

            # Check if already registered
            if state_name in self.states:
                # For idempotency, return existing ID if same class
                if self.states[state_name] is state_class:
                    logger.debug(f"State {state_name} already registered (same class)")
                    return self.state_ids[state_name]
                # Different class with same name - error
                raise StateAlreadyExistsException(
                    state_name,
                    existing_class=self.states[state_name],
                    new_class=state_class,
                )

            # Register the state
            self.states[state_name] = state_class

            # Assign ID
            state_id = self.next_state_id
            self.state_ids[state_name] = state_id
            self.next_state_id += 1

            # Register in group if specified
            if metadata.group:
                if metadata.group not in self.groups:
                    self.groups[metadata.group] = set()
                self.groups[metadata.group].add(state_name)

            # Register in profiles if initial state
            if metadata.initial:
                if metadata.profiles:
                    for profile in metadata.profiles:
                        if profile not in self.profiles:
                            self.profiles[profile] = set()
                        self.profiles[profile].add(state_name)
                else:
                    # Initial in all profiles
                    if "default" not in self.profiles:
                        self.profiles["default"] = set()
                    self.profiles["default"].add(state_name)

                # Add to joint table as initial state
                self.joint_table.add_initial_state(
                    state_id,
                    profile=metadata.profiles[0] if metadata.profiles else "default",
                )

            logger.info(
                f"Registered state: {state_name} (ID={state_id}, "
                f"group={metadata.group}, initial={metadata.initial})"
            )

            return state_id

    def register_transition(self, transition_class: type) -> None:
        """Register a transition class with the registry.

        Args:
            transition_class: The transition class to register

        Raises:
            RegistryFrozenError: If registry is frozen
            ValueError: If transition_class is not decorated with @transition_set,
                has no execute method, names a state that is not registered or
                has the name of another registered transition
        """
        metadata = get_transition_metadata(transition_class)
        if not metadata:
            raise ValueError(f"{transition_class} is not decorated with @transition_set")
        if not callable(getattr(transition_class, "execute", None)):
            raise ValueError(
                f"{transition_class} has no execute method, so the transition "
                "has nothing to perform"
            )

        transition_name = metadata.name

        # Entire check-then-act sequence is atomic
        with self._lock:
            if self._frozen:
                raise RegistryFrozenError(
                    f"Cannot register transition '{transition_name}' - registry is frozen"
                )

            # Check if already registered (idempotent)
            if transition_name in self.transitions:
                if self.transitions[transition_name] is transition_class:
                    logger.debug(f"Transition {transition_name} already registered")
                    return
                existing = self.transitions[transition_name]
                raise ValueError(
                    f"Transition '{transition_name}' is already registered by "
                    f"{existing.__module__}.{existing.__qualname__}, so "
                    f"{transition_class.__module__}.{transition_class.__qualname__} "
                    "needs another name"
                )

            # Create StateTransition instances and add to joint table
            self._create_transition_instances(transition_class, metadata)
            self.transitions[transition_name] = transition_class

            logger.info(
                f"Registered transition: {transition_name} "
                f"({len(metadata.from_states)} -> {len(metadata.to_states)} states)"
            )

    def _create_transition_instances(
        self, transition_class: type, metadata: TransitionSetMetadata
    ) -> None:
        """Create StateTransition instances from decorated class.

        Args:
            transition_class: The transition class
            metadata: Transition metadata

        Raises:
            ValueError: If the transition names a state that is not registered
        """
        # Get state IDs
        from_ids = self._registered_ids(metadata.name, metadata.from_states)
        to_ids = self._registered_ids(metadata.name, metadata.to_states)

        # Create transition instance
        transition = CodeStateTransition(
            activate=to_ids if metadata.activate_all else set(),
            exit=from_ids if metadata.exit_all else set(),
            from_states=from_ids,
            path_cost=metadata.path_cost,
            stays_visible=metadata.stays_visible,
            name=metadata.name,
            description=metadata.description,
            action=transition_class().execute,
        )

        # Only an outgoing transition is a way to navigate; an incoming one runs on
        # arrival at its target states
        if metadata.transition_type is not TransitionType.INCOMING:
            for from_id in from_ids:
                self.joint_table.add_transition(transition, from_id)
        if metadata.transition_type is not TransitionType.OUTGOING:
            for to_id in to_ids:
                self.joint_table.add_incoming_transition(transition, to_id)

    def _registered_ids(self, transition: str, state_classes: list[type]) -> set[int]:
        """Get the IDs of the states that a transition names.

        Args:
            transition: Name of the transition
            state_classes: State classes from its decorator

        Returns:
            Set of state IDs

        Raises:
            ValueError: If a class is not a registered state
        """
        ids = set()
        for state_class in state_classes:
            metadata = get_state_metadata(state_class)
            if metadata is None or self.states.get(metadata.name) is not state_class:
                raise ValueError(
                    f"Transition '{transition}' names {state_class.__name__}, "
                    "which is not a registered state"
                )
            ids.add(self.state_ids[metadata.name])
        return ids

    def get_state(self, name: str) -> type:
        """Get a state class by name.

        Args:
            name: State name

        Returns:
            State class

        Raises:
            StateNotFoundException: If state doesn't exist
        """
        with self._lock:
            if name not in self.states:
                raise StateNotFoundException(name)
            return self.states[name]

    def get_state_id(self, name: str) -> int:
        """Get a state's ID by name.

        Args:
            name: State name

        Returns:
            State ID

        Raises:
            StateNotFoundException: If state doesn't exist
        """
        with self._lock:
            if name not in self.state_ids:
                raise StateNotFoundException(name)
            return self.state_ids[name]

    def get_state_by_id(self, state_id: int) -> type:
        """Get a state class by ID.

        Args:
            state_id: State ID

        Returns:
            State class

        Raises:
            StateNotFoundException: If state ID doesn't exist
        """
        with self._lock:
            for name, sid in self.state_ids.items():
                if sid == state_id:
                    return self.states[name]
            raise StateNotFoundException(f"state with ID {state_id}")

    def get_transition(self, name: str) -> type:
        """Get a transition class by name.

        Args:
            name: Transition name

        Returns:
            Transition class

        Raises:
            StateNotFoundException: If transition doesn't exist (using same exception for consistency)
        """
        with self._lock:
            if name not in self.transitions:
                raise StateNotFoundException(f"transition '{name}'")
            return self.transitions[name]

    def has_state(self, name: str) -> bool:
        """Check if a state exists.

        Args:
            name: State name

        Returns:
            True if state exists, False otherwise
        """
        with self._lock:
            return name in self.states

    def has_transition(self, name: str) -> bool:
        """Check if a transition exists.

        Args:
            name: Transition name

        Returns:
            True if transition exists, False otherwise
        """
        with self._lock:
            return name in self.transitions

    def get_initial_states(self, profile: str | None = None) -> list[type]:
        """Get initial states for a profile.

        Args:
            profile: Profile name (uses active_profile if None)

        Returns:
            List of initial state classes (empty list if none)
        """
        with self._lock:
            profile = profile or self.active_profile

            initial_names = self.profiles.get(profile, set())
            initial_states = []

            for name in initial_names:
                if name in self.states:
                    initial_states.append(self.states[name])

            # Sort by priority
            def get_priority(s):
                metadata = get_state_metadata(s)
                return metadata.priority if metadata is not None else 0

            initial_states.sort(key=get_priority, reverse=True)

            return initial_states

    def get_group_states(self, group_name: str) -> list[type]:
        """Get all states in a group.

        Args:
            group_name: Group name

        Returns:
            List of state classes in the group (empty list if group doesn't exist)
        """
        with self._lock:
            state_names = self.groups.get(group_name, set())
            states = []

            for name in state_names:
                if name in self.states:
                    states.append(self.states[name])

            return states

    def set_active_profile(self, profile: str) -> None:
        """Set the active profile for state filtering.

        Args:
            profile: Profile name
        """
        with self._lock:
            self.active_profile = profile
            logger.info(f"Active profile set to: {profile}")

    def get_transitions_for_state(self, state_class: type) -> tuple[list[type], list[type]]:
        """Get all transitions for a state.

        Args:
            state_class: The state class

        Returns:
            Tuple of (outgoing_transitions, incoming_transitions)
        """
        with self._lock:
            all_transitions = list(self.transitions.values())

            outgoing = get_transitions_from_state(all_transitions, state_class)
            incoming = get_transitions_to_state(all_transitions, state_class)

            return outgoing, incoming

    def get_statistics(self) -> dict[str, Any]:
        """Get registry statistics.

        Returns:
            Dictionary with statistics
        """
        with self._lock:
            return {
                "total_states": len(self.states),
                "total_transitions": len(self.transitions),
                "total_groups": len(self.groups),
                "total_profiles": len(self.profiles),
                "active_profile": self.active_profile,
                "frozen": self._frozen,
                "joint_table_stats": self.joint_table.get_statistics(),
            }

    def clear(self) -> None:
        """Clear all registered states and transitions.

        Raises:
            RegistryFrozenError: If registry is frozen
        """
        with self._lock:
            if self._frozen:
                raise RegistryFrozenError("Cannot clear frozen registry")

            self.states.clear()
            self.transitions.clear()
            self.groups.clear()
            self.profiles.clear()
            self.state_ids.clear()
            self.next_state_id = 1
            self.joint_table.clear()
            logger.info("Registry cleared")

    def __str__(self) -> str:
        """String representation."""
        stats = self.get_statistics()
        frozen_str = " [FROZEN]" if stats["frozen"] else ""
        return (
            f"StateRegistry("
            f"states={stats['total_states']}, "
            f"transitions={stats['total_transitions']}, "
            f"groups={stats['total_groups']}, "
            f"profile={self.active_profile}{frozen_str})"
        )
