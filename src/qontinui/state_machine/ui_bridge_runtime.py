"""UI Bridge Runtime for MultiState Integration.

This module implements the multistate StateSpaceRuntime protocol for UI Bridge,
enabling model-based GUI automation with pathfinding support.

The runtime:
- Queries UI Bridge for current visible elements
- Maps elements to states via co-occurrence analysis
- Executes transitions via UI Bridge actions
- Integrates with multistate pathfinding

Example:
    from qontinui.state_machine import UIBridgeRuntime
    from ui_bridge import UIBridgeClient

    client = UIBridgeClient("http://localhost:9876")
    runtime = UIBridgeRuntime(client)

    # Get active states based on visible elements
    active = runtime.get_active_states()

    # Navigate to target states
    result = runtime.navigate_to(["checkout_page", "cart_visible"])

    # Execute a specific transition
    result = runtime.execute_transition("open_settings")

Transition actions use the spelling the web API stores (qontinui-web
``UIBridgeTransitionActionCreate``): a ``type``, a string ``target`` (the
element id) and snake_case per-type fields. The runtime runs all nineteen
stored types: the seventeen element types through the client's
``execute_action``, ``navigate`` through its ``page_navigate``, and ``wait`` by
sleeping itself.

:meth:`UIBridgeRuntime.from_dict` checks every action at load and refuses the
machine, naming each transition, for an action with no ``type`` or an unknown
one, a ``target`` that is not a string, a missing field its type requires, a
``button`` that is not left, right or middle or that contradicts its type, a
named ``drag_target_position`` other than ``center``, or a client without the
verb the action needs. Nothing else is checked at load: the values of the other
fields (``position``, ``scroll_direction``, ``scroll_amount``, ``drag_steps``
...) and the signatures of the client's verbs are first met when an action runs.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

# Import multistate components
try:
    from multistate import State, StateManager, StateManagerConfig, Transition
    from multistate.manager import StateManagerError
    from multistate.pathfinding.multi_target import Path, SearchStrategy
    from multistate.transitions.reliability import ReliabilityTracker

    MULTISTATE_AVAILABLE = True
except ImportError:
    # Multistate not available - provide stub types
    MULTISTATE_AVAILABLE = False

    class StateManagerError(Exception):  # type: ignore[no-redef]
        """Stub of multistate's manager error when multistate is not available."""

    class State:  # type: ignore[no-redef]
        """Stub State class when multistate is not available."""

        def __init__(self, **kwargs: Any) -> None:
            self.id = kwargs.get("id", "")
            self.name = kwargs.get("name", "")

    class Transition:  # type: ignore[no-redef]
        """Stub Transition class when multistate is not available."""

        def __init__(self, **kwargs: Any) -> None:
            self.id = kwargs.get("id", "")

    class StateManager:  # type: ignore[no-redef]
        """Stub StateManager when multistate is not available."""

        def __init__(self, config: Any = None) -> None:
            self._states: dict[str, Any] = {}
            self._transitions: dict[str, Any] = {}
            self._active: set[str] = set()

        def add_state(self, **kwargs: Any) -> State:
            state = State(**kwargs)
            self._states[kwargs.get("id", "")] = state
            return state

        def add_transition(self, **kwargs: Any) -> Transition:
            trans = Transition(**kwargs)
            self._transitions[kwargs.get("id", "")] = trans
            return trans

        def find_path_to(self, targets: list[str], **kwargs: Any) -> Any:
            return None

        def can_execute(self, transition_id: str) -> bool:
            return transition_id in self._transitions

        def execute_transition(self, transition_id: str) -> None:
            pass

        def activate_states(self, state_ids: set[str]) -> None:
            self._active = state_ids

        def get_available_transitions(self) -> list[Any]:
            return list(self._transitions.keys())

        def analyze_complexity(self) -> dict[str, Any]:
            return {
                "num_states": len(self._states),
                "num_transitions": len(self._transitions),
                "active_states": len(self._active),
                "reachable_states": len(self._states),
                "num_groups": 0,
            }

    class StateManagerConfig:  # type: ignore[no-redef]
        """Stub StateManagerConfig when multistate is not available."""

        def __init__(self, **kwargs: Any) -> None:
            pass

    class Path:  # type: ignore[no-redef]
        """Stub Path when multistate is not available."""

        def __init__(self) -> None:
            self.transitions_sequence: list[Any] = []
            self.targets: set[Any] = set()

    class SearchStrategy:  # type: ignore[no-redef]
        """Stub SearchStrategy enum."""

        DIJKSTRA = "dijkstra"
        BFS = "bfs"
        A_STAR = "astar"

    class ReliabilityTracker:  # type: ignore[no-redef]
        """Stub ReliabilityTracker when multistate is not available."""

        def __init__(self, **kwargs: Any) -> None:
            self._stats: dict[str, Any] = {}

        def record_success(self, transition_id: str, duration: float = 0.0) -> None:
            pass

        def record_failure(self, transition_id: str, duration: float = 0.0) -> None:
            pass

        def get_stats(self, transition_id: str) -> Any:
            return type("Stats", (), {"success_rate": 1.0})()

        def get_dynamic_cost(self, transition_id: str, base_cost: float) -> float:
            return base_cost

        def get_summary(self) -> dict[str, Any]:
            return {}


logger = logging.getLogger(__name__)


class UIBridgeClientProtocol(Protocol):
    """Protocol for UI Bridge client to allow dependency injection.

    The two action verbs carry the names and signatures of ui-bridge's own
    Python ``UIBridgeClient``, so that client satisfies the protocol unchanged.

    ``execute_action``'s keywords ``wait_visible`` and ``wait_enabled`` ask the
    UI Bridge to wait, before it acts, until the element is visible and until
    it is enabled (the request's ``waitOptions``); ``False`` asks for no wait.
    The runtime passes both on every call: ``True`` for the verbs ui-bridge's
    own per-verb methods wait on by default (``click``, ``doubleClick``,
    ``rightClick``, ``middleClick``, ``type``, ``clear``, ``select``), and
    ``False`` for every other verb.

    Result contract for ``execute_action`` and ``page_navigate``: a verb RAISES
    on failure. A return fails the action when it is ``False``, when it carries
    a ``success`` that is explicitly ``False``, or when it carries a truthy
    ``error`` while its ``success`` is not ``True`` (``success`` and ``error``
    are read as attributes or as mapping keys). Any other return is a success,
    so a client may return the envelope's ``data`` dict, a response model, or
    ``None``.
    """

    def find(
        self,
        *,
        interactive_only: bool = False,
        include_hidden: bool = False,
    ) -> Any:
        """Find elements in the UI."""
        ...

    def get_active_states(self) -> list[str]:
        """Get currently active state IDs from UI Bridge."""
        ...

    def execute_transition(self, transition_id: str) -> Any:
        """Execute a transition by ID."""
        ...

    def navigate_to(self, target_states: list[str]) -> Any:
        """Navigate to target states."""
        ...

    def execute_action(
        self,
        element_id: str,
        action: str,
        params: dict[str, Any],
        *,
        wait_visible: bool = False,
        wait_enabled: bool = False,
    ) -> Any:
        """Run one UI Bridge element verb on an element.

        Posts ``{action, params}`` to the element's ``/element/{id}/action``
        route. ``action`` is a UI Bridge verb (``click``, ``rightClick``,
        ``type``, ``drag``, ...) and ``params`` its UI Bridge params.
        ``wait_visible`` and ``wait_enabled`` ask for the waits the class
        docstring describes.
        """
        ...

    def page_navigate(self, url: str) -> Any:
        """Navigate the driven page to ``url`` (``POST .../page/navigate``)."""
        ...


# =============================================================================
# Stored transition actions: the API's spelling, translated once
# =============================================================================

# The seventeen element action types the web API stores. Each is a UI Bridge
# element verb, run through the client's ``execute_action``.
_ELEMENT_ACTION_TYPES = frozenset(
    {
        "click",
        "doubleClick",
        "rightClick",
        "type",
        "clear",
        "select",
        "focus",
        "blur",
        "hover",
        "scroll",
        "check",
        "uncheck",
        "toggle",
        "setValue",
        "drag",
        "submit",
        "reset",
    }
)

# The two workflow types: ``navigate`` is the client's ``page_navigate``, and
# ``wait`` is slept by the runtime itself.
_NAVIGATE_ACTION_TYPE = "navigate"
_WAIT_ACTION_TYPE = "wait"

# All nineteen types the API stores, and so all the runtime runs.
_STORED_ACTION_TYPES = _ELEMENT_ACTION_TYPES | {_NAVIGATE_ACTION_TYPE, _WAIT_ACTION_TYPE}

# Stored field -> UI Bridge param, per element type (ui-bridge
# ``packages/ui-bridge/src/control/types.ts``). A field is sent whenever it is
# stored, ``False`` included, and never when it is absent or ``None`` (the API
# stores ``model_dump(exclude_none=True)``). A type not listed sends no params.
# ``drag``'s ``drag_target`` / ``drag_target_position`` are translated by
# :func:`_drag_params`, and ``button`` by :func:`_verb_for_button`.
_STORED_FIELD_PARAMS: dict[str, tuple[tuple[str, str], ...]] = {
    "click": (("position", "position"),),
    "doubleClick": (("position", "position"),),
    "rightClick": (("position", "position"),),
    "hover": (("position", "position"),),
    "type": (("text", "text"), ("clear_first", "clear"), ("type_delay", "delay")),
    "select": (("value", "value"), ("select_by_label", "byLabel")),
    "setValue": (("value", "value"),),
    "scroll": (("scroll_direction", "direction"), ("scroll_amount", "amount")),
    "drag": (
        ("drag_steps", "steps"),
        ("drag_hold_delay", "holdDelay"),
        ("drag_html5", "html5"),
    ),
}

# The UI Bridge has no ``button`` param, only a verb per button. On ``click`` a
# stored ``button`` picks the verb; on every other type it must name the type's
# own button (:func:`_verb_for_button`).
_CLICK_VERB_BY_BUTTON = {"left": "click", "right": "rightClick", "middle": "middleClick"}

# The element verbs whose ui-bridge per-verb methods (``UIBridgeClient.click``,
# ``double_click``, ``right_click``, ``middle_click``, ``type``, ``clear`` and
# ``select``) wait for a visible, enabled element by default. Its
# ``execute_action`` waits for nothing unless asked, so the runtime asks for both
# waits on these verbs and for neither on the rest, always passing both keywords
# so that a client's own defaults never decide.
_WAITING_VERBS = frozenset(
    {"click", "doubleClick", "rightClick", "middleClick", "type", "clear", "select"}
)

# The one named ``drag_target_position`` that runs: it sends no position, and
# the UI Bridge drops on the target's centre.
_DRAG_CENTER = "center"

# Keys of the web export's ``config`` block (qontinui-web
# ``build_export_response``, and qontinui-workflow-utils ``buildExportConfig``'s
# ``include_html_ids``) that describe the machine rather than configure the
# runtime. ``from_dict`` ignores them; any other undeclared key is refused.
_EXPORT_DISPLAY_CONFIG_KEYS = frozenset(
    {"name", "description", "render_count", "element_count", "include_html_ids"}
)


class _UnrunnableActionError(ValueError):
    """A stored transition action the runtime cannot run; the message says why."""


@dataclass(frozen=True)
class _ActionCall:
    """The single effect one stored action has when it runs."""

    client_verb: str | None
    """``"execute_action"`` or ``"page_navigate"``; ``None`` for a ``wait``."""

    args: tuple[Any, ...] = ()
    """The positional arguments ``client_verb`` is called with."""

    kwargs: Mapping[str, Any] = field(default_factory=dict)
    """The keyword arguments ``client_verb`` is called with."""

    sleep_ms: float = 0.0
    """A ``wait``'s ``delay_ms``, slept by the runtime itself."""

    def record(self) -> dict[str, Any]:
        """The call as ``action_results`` records it and the debug log prints it.

        A client call is ``{"client_verb", "args", "kwargs"}``; a ``wait`` is
        ``{"sleep_ms"}``, the sleep the runtime makes itself. The args and
        kwargs are deep copies, so a client that mutates the params it is
        handed cannot rewrite the record of what was sent.
        """
        if self.client_verb is None:
            return {"sleep_ms": self.sleep_ms}
        return {
            "client_verb": self.client_verb,
            "args": copy.deepcopy(list(self.args)),
            "kwargs": copy.deepcopy(dict(self.kwargs)),
        }


def _is_number(value: Any) -> bool:
    """True for an int or a finite float (a bool is not a number here)."""
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def _is_string_value(value: Any) -> bool:
    """True for the stored ``value`` shape: a string or a list of strings."""
    return isinstance(value, str) or (
        isinstance(value, list) and all(isinstance(v, str) for v in value)
    )


def _drag_point(raw: Any) -> dict[str, Any] | None:
    """Read a stored ``drag_target_position`` as a point.

    Returns ``None`` when it is absent or ``"center"``, which send no position,
    and the ``{x, y}`` it encodes when it is a JSON object of two numbers.
    Raises for anything else: a named position (``top``, ``left`` ...) would need
    the target's size, which load cannot know.
    """
    if raw is None or raw == _DRAG_CENTER:
        return None
    point: Any = None
    if isinstance(raw, str):
        try:
            point = json.loads(raw)
        except ValueError:
            point = None
    if (
        isinstance(point, dict)
        and set(point) == {"x", "y"}
        and _is_number(point["x"])
        and _is_number(point["y"])
    ):
        return {"x": point["x"], "y": point["y"]}
    raise _UnrunnableActionError(
        f"'drag' has drag_target_position {raw!r}: only {_DRAG_CENTER!r} or a JSON "
        '{"x": <number>, "y": <number>} runs (a named position needs the '
        "target's size, which load cannot know)"
    )


def _translate_action(action: Any) -> _ActionCall:
    """Translate one stored action into the call it makes, once.

    The stored spelling is the snake_case field set of qontinui-web's
    ``UIBridgeTransitionActionCreate``; the params are the UI Bridge's own. This
    checks what every type shares (an object, a known ``type``, a string
    ``target``, a ``button`` that agrees with the type) and hands the rest to
    the type's own translator.

    Raises:
        _UnrunnableActionError: the action cannot run, with the reason.
    """
    if not isinstance(action, Mapping):
        raise _UnrunnableActionError(f"not an object (got {type(action).__name__})")
    action_type = _stored_type(action)
    target = action.get("target")
    if target is not None and not isinstance(target, str):
        raise _UnrunnableActionError(
            f"{action_type!r} has a {type(target).__name__} target; a target is an "
            "element id string (an element query is not run here)"
        )
    verb = _verb_for_button(action_type, action.get("button"))
    if action_type == _WAIT_ACTION_TYPE:
        return _translate_wait(action)
    if action_type == _NAVIGATE_ACTION_TYPE:
        return _translate_navigate(action)
    return _translate_element_action(action, action_type, verb, target)


def _stored_type(action: Mapping[str, Any]) -> str:
    """The action's ``type``, one of the nineteen the runtime runs."""
    action_type = action.get("type")
    if action_type is None:
        raise _UnrunnableActionError("no type")
    if not isinstance(action_type, str) or action_type not in _STORED_ACTION_TYPES:
        raise _UnrunnableActionError(
            f"unknown type {action_type!r}; the runtime runs "
            f"{', '.join(sorted(_STORED_ACTION_TYPES))}"
        )
    return action_type


def _verb_for_button(action_type: str, button: Any) -> str:
    """The UI Bridge verb ``action_type`` runs, given its stored ``button``.

    On ``click`` the button picks the verb (left, right or middle click).
    ``wait`` and ``navigate`` press no button, so they accept only ``left``
    (the stored default) or none. Every other type has a button of its own,
    ``right`` for ``rightClick`` and ``left`` for the rest, and a stored
    ``button`` must agree with it.

    Raises:
        _UnrunnableActionError: ``button`` is not left, right or middle, is
            other than ``left`` on a type that presses no button, or
            contradicts the type's own button.
    """
    if button is None:
        return action_type
    if not isinstance(button, str) or button not in _CLICK_VERB_BY_BUTTON:
        raise _UnrunnableActionError(
            f"{action_type!r} has button {button!r}; a button is left, right or middle"
        )
    if action_type == "click":
        return _CLICK_VERB_BY_BUTTON[button]
    if action_type in (_WAIT_ACTION_TYPE, _NAVIGATE_ACTION_TYPE):
        if button != "left":
            raise _UnrunnableActionError(
                f"{action_type!r} presses no button, so its button may only be 'left' "
                f"or absent (got {button!r})"
            )
        return action_type
    own_button = "right" if action_type == "rightClick" else "left"
    if button != own_button:
        raise _UnrunnableActionError(
            f"{action_type!r} has button {button!r}, which contradicts its own button "
            f"{own_button!r} (only 'click' picks its verb by button)"
        )
    return action_type


def _translate_wait(action: Mapping[str, Any]) -> _ActionCall:
    """A ``wait``: the runtime sleeps ``delay_ms`` itself, with no client call."""
    delay_ms: Any = action.get("delay_ms")
    if not _is_number(delay_ms) or delay_ms < 0:
        raise _UnrunnableActionError(
            f"'wait' needs delay_ms, a number of milliseconds >= 0 (got {delay_ms!r})"
        )
    return _ActionCall(None, sleep_ms=delay_ms)


def _translate_navigate(action: Mapping[str, Any]) -> _ActionCall:
    """A ``navigate``: the client's ``page_navigate(url)``."""
    url = action.get("url")
    if not isinstance(url, str) or not url:
        raise _UnrunnableActionError(f"'navigate' needs url, a non-empty string (got {url!r})")
    return _ActionCall("page_navigate", (url,))


def _translate_element_action(
    action: Mapping[str, Any], action_type: str, verb: str, target: str | None
) -> _ActionCall:
    """An element type: the client's ``execute_action(target, verb, params)``.

    Both wait keywords are ``True`` exactly when ``verb`` is in
    ``_WAITING_VERBS``, and are always passed.
    """
    if not target:
        raise _UnrunnableActionError(
            f"{action_type!r} needs a target, the id of the element it acts on"
        )
    if action_type == "type" and not isinstance(action.get("text"), str):
        raise _UnrunnableActionError(f"'type' needs text, a string (got {action.get('text')!r})")
    if action_type in ("select", "setValue") and not _is_string_value(action.get("value")):
        raise _UnrunnableActionError(
            f"{action_type!r} needs value, a string or a list of strings "
            f"(got {action.get('value')!r})"
        )

    params: dict[str, Any] = {}
    for stored_field, param in _STORED_FIELD_PARAMS.get(action_type, ()):
        stored = action.get(stored_field)
        if stored is not None:
            params[param] = stored
    if action_type == "drag":
        params.update(_drag_params(action))

    waits = verb in _WAITING_VERBS
    return _ActionCall(
        "execute_action",
        (target, verb, params),
        {"wait_visible": waits, "wait_enabled": waits},
    )


def _drag_params(action: Mapping[str, Any]) -> dict[str, Any]:
    """Where a ``drag`` drops: its ``drag_target`` and ``drag_target_position``."""
    drag_target = action.get("drag_target")
    if drag_target is not None and (not isinstance(drag_target, str) or not drag_target):
        raise _UnrunnableActionError(
            f"'drag' has drag_target {drag_target!r}; it is the id string of the element dropped on"
        )
    point = _drag_point(action.get("drag_target_position"))
    if drag_target is None:
        if point is None:
            raise _UnrunnableActionError(
                "'drag' needs drag_target or a JSON {x, y} drag_target_position"
            )
        # No element to measure from: an absolute client position.
        return {"targetPosition": point}
    params: dict[str, Any] = {"target": {"elementId": drag_target}}
    if point is not None:
        # Measured from the drop target's top-left.
        params["targetOffset"] = point
    return params


def _client_verb(client: Any, call: _ActionCall, action_type: str) -> Any:
    """The client method ``call`` needs.

    Raises:
        _UnrunnableActionError: the client does not have it. A missing verb is
            a failure, never a pass.
    """
    verb = getattr(client, call.client_verb, None) if call.client_verb else None
    if not callable(verb):
        raise _UnrunnableActionError(
            f"{action_type!r} needs the client verb {call.client_verb}, which this "
            "client does not have"
        )
    return verb


def _result_field(result: Any, name: str) -> Any:
    """``name`` read from a client verb's return, as a mapping key or an attribute."""
    if isinstance(result, Mapping):
        return result.get(name)
    return getattr(result, name, None)


def _result_failure(result: Any) -> str | None:
    """How a client verb's return fails its action, or ``None`` when it passes.

    The result contract of :class:`UIBridgeClientProtocol`: a return fails when
    it is ``False``, when its ``success`` is explicitly ``False``, or when it
    carries a truthy ``error`` while its ``success`` is not ``True``.
    """
    if result is False:
        return "returned False"
    success = _result_field(result, "success")
    error = _result_field(result, "error")
    if success is False:
        return "answered success: false" + (f": {error}" if error else "")
    if error and success is not True:
        return f"answered error: {error}"
    return None


def _describe(error: BaseException) -> str:
    """An exception's message, or its type's name when it has none."""
    return str(error) or type(error).__name__


def _field_faults(record_type: type[Any], data: Any) -> str:
    """Every unexpected and every missing field of ``data`` for ``record_type``.

    ``""`` when ``data`` is not a mapping or its keys are not at fault.
    """
    if not isinstance(data, Mapping):
        return ""
    fields = dataclasses.fields(record_type)
    required = {
        f.name
        for f in fields
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    unexpected = sorted(str(key) for key in data if key not in {f.name for f in fields})
    missing = sorted(required - set(data))
    faults = []
    if unexpected:
        faults.append("unexpected field(s) " + ", ".join(map(repr, unexpected)))
    if missing:
        faults.append("missing field(s) " + ", ".join(map(repr, missing)))
    return " and ".join(faults)


def _record_from_dict[R](record_type: type[R], data: Any) -> R:
    """Build a state or transition record from its stored dict.

    Raises:
        ValueError: the dict does not build one. The message names every
            unexpected and every missing field, or else carries the
            constructor's own TypeError.
    """
    try:
        return record_type(**data)
    except TypeError as e:
        raise ValueError(_field_faults(record_type, data) or _describe(e)) from e


def _wrong_typed_fields(record: UIBridgeState | UIBridgeTransition) -> str:
    """The fields registration reads that hold the wrong type; ``""`` when none do.

    Registration hashes ``id`` and iterates the state-list fields, so a stored
    ``null`` or a non-list there would otherwise escape as a bare TypeError.
    """
    list_fields = (
        ("element_ids", "blocks")
        if isinstance(record, UIBridgeState)
        else ("from_states", "activate_states", "exit_states", "activate_groups", "exit_groups")
    )
    faults = []
    if not isinstance(record.id, str):
        faults.append(f"'id' is {_type_phrase(record.id)}, not a string")
    for name in list_fields:
        value = getattr(record, name)
        if not isinstance(value, list):
            faults.append(f"{name!r} is {_type_phrase(value)}, not a list")
    return ", ".join(faults)


def _type_phrase(value: Any) -> str:
    """``null`` for None, else ``a <type name>``."""
    return "null" if value is None else f"a {type(value).__name__}"


def _stored_records(data: Mapping[str, Any], name: str, refusals: list[str]) -> Mapping[str, Any]:
    """``data[name]``, the stored states or transitions keyed by id.

    Missing or ``null`` reads as empty. Any other non-object is added to
    ``refusals`` and read as empty, so the rest of the load is still checked.
    """
    records = data.get(name)
    if records is None:
        return {}
    if not isinstance(records, Mapping):
        refusals.append(f"{name} must be an object keyed by id, got {type(records).__name__}")
        return {}
    return records


def _refusal_message(load_refusals: list[str], action_refusals: list[str]) -> str:
    """The one load error: the counts, then every refusal."""
    counts = []
    if load_refusals:
        counts.append(f"{len(load_refusals)} part(s) cannot load")
    if action_refusals:
        counts.append(f"{len(action_refusals)} action(s) cannot run")
    return f"state machine refused at load: {', '.join(counts)}: " + "; ".join(
        load_refusals + action_refusals
    )


@dataclass
class UIBridgeState:
    """Represents a UI state in the UI Bridge context.

    States are defined by collections of elements that appear together.
    """

    id: str
    name: str
    element_ids: list[str]
    blocking: bool = False
    blocks: list[str] = field(default_factory=list)
    group: str | None = None
    path_cost: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_multistate(self) -> dict[str, Any]:
        """Convert to multistate State parameters."""
        return {
            "id": self.id,
            "name": self.name,
            "elements": set(self.element_ids),
            "blocking": self.blocking,
            "blocks": set(self.blocks),
            "group": self.group,
        }


@dataclass
class UIBridgeTransition:
    """Represents a transition between UI states.

    Transitions define how to move from one state configuration to another,
    including the actions to execute.
    """

    id: str
    name: str
    from_states: list[str]
    activate_states: list[str]
    exit_states: list[str]
    actions: list[dict[str, Any]] = field(default_factory=list)
    activate_groups: list[str] = field(default_factory=list)
    exit_groups: list[str] = field(default_factory=list)
    path_cost: float = 1.0
    stays_visible: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TransitionExecutionResult:
    """Result of executing a transition."""

    success: bool
    transition_id: str
    activated_states: list[str]
    deactivated_states: list[str]
    error: str | None = None
    duration_ms: float = 0.0
    action_results: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class UIBridgeRuntimeConfig:
    """Configuration for UI Bridge Runtime."""

    # State detection settings
    element_visibility_threshold: float = 0.5
    state_activation_delay_ms: int = 100

    # Pathfinding settings
    search_strategy: SearchStrategy = SearchStrategy.DIJKSTRA
    max_path_depth: int = 50

    # Reliability tracking
    enable_reliability_tracking: bool = True
    reliability_cost_multiplier: float = 2.0

    # Logging
    log_level: str = "INFO"
    log_transitions: bool = True


class UIBridgeRuntime:
    """Runtime implementation for UI Bridge + multistate integration.

    This class bridges UI Bridge's element-based API with multistate's
    state machine framework, enabling:

    1. **State Detection**: Query UI Bridge for visible elements and map
       to application states
    2. **Transition Execution**: Execute transitions via UI Bridge actions
    3. **Pathfinding**: Use multistate's multi-target pathfinding to navigate
    4. **Reliability Tracking**: Track transition success/failure for path cost

    The runtime follows the StateSpaceRuntime protocol from multistate,
    making it compatible with all multistate pathfinding algorithms.
    """

    def __init__(
        self,
        client: UIBridgeClientProtocol,
        config: UIBridgeRuntimeConfig | None = None,
    ) -> None:
        """Initialize UI Bridge Runtime.

        Args:
            client: UI Bridge client for element/action access
            config: Runtime configuration
        """
        self.client = client
        self.config = config or UIBridgeRuntimeConfig()

        # Initialize multistate manager
        manager_config = StateManagerConfig(
            default_search_strategy=self.config.search_strategy,
            max_path_depth=self.config.max_path_depth,
            log_transitions=self.config.log_transitions,
            enable_metrics=True,
        )
        self.manager = StateManager(manager_config)

        # State and transition registries
        self._ui_states: dict[str, UIBridgeState] = {}
        self._ui_transitions: dict[str, UIBridgeTransition] = {}

        # Element to state mapping for fast lookup
        self._element_to_states: dict[str, set[str]] = {}

        # Reliability tracking
        self._reliability: ReliabilityTracker | None = None
        if self.config.enable_reliability_tracking:
            self._reliability = ReliabilityTracker(
                cost_multiplier_on_failure=self.config.reliability_cost_multiplier
            )

        # Setup logging
        self._setup_logging()

    def _setup_logging(self) -> None:
        """Configure logging."""
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.logger.setLevel(getattr(logging, self.config.log_level))

    # =========================================================================
    # State Registration
    # =========================================================================

    def register_state(self, state: UIBridgeState) -> State:
        """Register a UI state with the runtime.

        Args:
            state: UI Bridge state definition

        Returns:
            multistate State object
        """
        if state.id in self._ui_states:
            raise ValueError(f"State '{state.id}' already registered")
        # Everything that can raise runs before anything is stored, in the
        # runtime or in the multistate manager: add_state stores the state
        # before it reads ``group``, so a group it cannot hash is refused here.
        if state.group is not None and not isinstance(state.group, str):
            raise TypeError(f"group is {_type_phrase(state.group)}, not a string")
        elements = set(state.element_ids)
        blocks = set(state.blocks)
        ms_state = self.manager.add_state(
            id=state.id,
            name=state.name,
            elements=elements,
            blocking=state.blocking,
            blocks=blocks,
            group=state.group,
        )

        self._ui_states[state.id] = state
        for elem_id in elements:
            self._element_to_states.setdefault(elem_id, set()).add(state.id)

        self.logger.info(
            f"Registered state: {state.id} with {len(state.element_ids)} elements"
        )
        return ms_state

    def register_states(self, states: list[UIBridgeState]) -> list[State]:
        """Register multiple states.

        Args:
            states: List of UI Bridge state definitions

        Returns:
            List of multistate State objects
        """
        return [self.register_state(s) for s in states]

    def register_transition(self, transition: UIBridgeTransition) -> Transition:
        """Register a transition with the runtime.

        The transition's actions are NOT checked here: a caller that only
        pathfinds (the runner's pathfind handler) registers stored actions it
        never runs. :meth:`from_dict` checks them at load; an action that
        cannot run fails when :meth:`execute_transition` reaches it.

        Args:
            transition: UI Bridge transition definition

        Returns:
            multistate Transition object
        """
        if transition.id in self._ui_transitions:
            raise ValueError(f"Transition '{transition.id}' already registered")

        # Validate states exist
        for state_id in (
            transition.from_states + transition.activate_states + transition.exit_states
        ):
            if state_id not in self._ui_states:
                raise ValueError(f"State '{state_id}' not registered")

        # Registered with the multistate manager before the runtime stores
        # it, so a transition the manager refuses is not stored here.
        ms_transition = self.manager.add_transition(
            id=transition.id,
            name=transition.name,
            from_states=transition.from_states,
            activate_states=transition.activate_states,
            exit_states=transition.exit_states,
            activate_groups=transition.activate_groups,
            exit_groups=transition.exit_groups,
            path_cost=transition.path_cost,
        )
        self._ui_transitions[transition.id] = transition

        self.logger.info(
            f"Registered transition: {transition.id} "
            f"({transition.from_states} -> {transition.activate_states})"
        )
        return ms_transition

    def register_transitions(
        self, transitions: list[UIBridgeTransition]
    ) -> list[Transition]:
        """Register multiple transitions.

        Args:
            transitions: List of UI Bridge transition definitions

        Returns:
            List of multistate Transition objects
        """
        return [self.register_transition(t) for t in transitions]

    def get_available_transitions(self) -> list[UIBridgeTransition]:
        """Get transitions available from the current active states.

        When no states are active (e.g., no UI connected yet), returns all
        registered transitions so callers can see the full transition graph.

        Returns:
            List of UIBridgeTransition objects that can execute.
        """
        available_ids = self.manager.get_available_transitions()
        if available_ids:
            return [
                self._ui_transitions[tid]
                for tid in available_ids
                if tid in self._ui_transitions
            ]
        # No active states — return all transitions for discoverability
        return list(self._ui_transitions.values())

    def _with_hypothetical_active_states(
        self, active_state_ids: list[str] | None
    ) -> set[Any] | None:
        """Swap ``manager.active_states`` for a hypothetical query set.

        Directly mutates ``manager.active_states`` (bypassing
        ``activate_states``) so metrics/history aren't polluted for
        read-only introspection. Returns the previous set so the caller
        can restore it.

        Args:
            active_state_ids: When ``None``/empty, returns ``None`` and does
                not mutate. Otherwise, resolves IDs to registered MultiState
                ``State`` objects (unknown IDs skipped with a warning).

        Returns:
            The previous active-state set, or ``None`` when no swap was made.
        """
        if not active_state_ids:
            return None
        resolved: set[Any] = set()
        for sid in active_state_ids:
            state = self.manager.states.get(sid)
            if state is None:
                self.logger.warning(
                    "Introspection: unknown state id '%s' (not registered)", sid
                )
                continue
            resolved.add(state)
        saved = cast(set[Any], self.manager.active_states.copy())
        self.manager.active_states = resolved
        return saved

    def _restore_active_states(self, saved: set[Any] | None) -> None:
        """Restore a saved ``active_states`` snapshot, if any."""
        if saved is not None:
            self.manager.active_states = saved

    def get_permitted_triggers(
        self, active_state_ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Return transitions currently permitted, as JSON-friendly dicts.

        Args:
            active_state_ids: Optional hypothetical active-state set for the
                query. Unknown IDs are skipped with a warning. When empty,
                the manager's current active set is used.

        Returns:
            List of :class:`PermittedTrigger.to_dict()` outputs.
        """
        saved = self._with_hypothetical_active_states(active_state_ids)
        try:
            return [t.to_dict() for t in self.manager.permitted_triggers()]
        finally:
            self._restore_active_states(saved)

    def get_blocked_triggers(
        self, active_state_ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Return transitions currently blocked (with reasons), as dicts.

        Args:
            active_state_ids: See :meth:`get_permitted_triggers`.

        Returns:
            List of :class:`BlockedTrigger.to_dict()` outputs.
        """
        saved = self._with_hypothetical_active_states(active_state_ids)
        try:
            return [t.to_dict() for t in self.manager.blocked_triggers()]
        finally:
            self._restore_active_states(saved)

    def get_mermaid_diagram(self, active_state_ids: list[str] | None = None) -> str:
        """Generate a Mermaid ``stateDiagram-v2`` for the registered machine.

        Uses ``PathVisualizer.generate_mermaid`` with the manager's registered
        transitions and active states. When ``active_state_ids`` is provided,
        temporarily swaps the manager's active-state set to highlight a
        hypothetical configuration without polluting metrics/history.

        Args:
            active_state_ids: Optional hypothetical active-state set. Unknown
                IDs are skipped with a warning. When empty, the manager's
                current active set is used for highlighting.

        Returns:
            Mermaid diagram source as a string (empty when no transitions are
            registered).
        """
        # Local import so this module stays importable when multistate is
        # stubbed out (see top-of-file fallback block).
        try:
            from multistate.pathfinding.visualizer import PathVisualizer
        except ImportError:
            self.logger.warning(
                "multistate.pathfinding.visualizer unavailable; returning empty diagram"
            )
            return ""

        saved = self._with_hypothetical_active_states(active_state_ids)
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

    # =========================================================================
    # State Detection (StateSpaceRuntime protocol)
    # =========================================================================

    def get_active_states(self) -> set[str]:
        """Get currently active states based on visible UI elements.

        This queries UI Bridge for visible elements and maps them to states.

        Returns:
            Set of active state IDs
        """
        try:
            # Try to get states directly from UI Bridge first
            ui_bridge_states = self.client.get_active_states()
            if ui_bridge_states:
                return set(ui_bridge_states)
        except Exception:
            # Fall back to element-based detection
            pass

        return self._detect_states_from_elements()

    def _detect_states_from_elements(self) -> set[str]:
        """Detect active states by checking visible elements.

        Returns:
            Set of active state IDs
        """
        try:
            # Get all visible elements
            response = self.client.find(interactive_only=False, include_hidden=False)
            visible_elements = {elem.id for elem in response.elements}
        except Exception as e:
            self.logger.warning(f"Failed to find elements: {e}")
            return set()

        # Check which states have all their elements visible
        active_states: set[str] = set()

        for state_id, state in self._ui_states.items():
            state_elements = set(state.element_ids)

            # A state is active if all its elements are visible
            if state_elements and state_elements.issubset(visible_elements):
                active_states.add(state_id)

        return active_states

    def is_state_active(self, state_id: str) -> bool:
        """Check if a specific state is currently active.

        Args:
            state_id: State ID to check

        Returns:
            True if state is active
        """
        if state_id not in self._ui_states:
            raise ValueError(f"State '{state_id}' not registered")

        active = self.get_active_states()
        return state_id in active

    def sync_active_states(self) -> set[str]:
        """Sync runtime's active states with actual UI state.

        Returns:
            Current active state IDs
        """
        active = self.get_active_states()

        # Update multistate manager
        self.manager.activate_states(active)

        self.logger.debug(f"Synced {len(active)} active states")
        return active

    # =========================================================================
    # Transition Execution
    # =========================================================================

    def can_execute_transition(self, transition_id: str) -> bool:
        """Check if a transition can be executed from current state.

        Args:
            transition_id: Transition to check

        Returns:
            True if transition can execute
        """
        if transition_id not in self._ui_transitions:
            return False

        # Sync active states first
        self.sync_active_states()

        return bool(self.manager.can_execute(transition_id))

    def execute_transition(self, transition_id: str) -> TransitionExecutionResult:
        """Execute a transition via UI Bridge actions.

        Runs the transition's actions in order and stops at the first that
        fails: one the runtime cannot run, a client verb the client lacks, a
        verb that raises, or a verb whose return fails under the result
        contract of :class:`UIBridgeClientProtocol`. Each action run adds
        ``{"action", "call", "success"}`` to ``action_results``, and a failed
        one also its ``"error"`` message. ``call`` is the call the action made
        (:meth:`_ActionCall.record`), or ``None`` when the action could not be
        translated into one.

        Args:
            transition_id: Transition to execute

        Returns:
            TransitionExecutionResult with execution details
        """
        if transition_id not in self._ui_transitions:
            return TransitionExecutionResult(
                success=False,
                transition_id=transition_id,
                activated_states=[],
                deactivated_states=[],
                error=f"Transition '{transition_id}' not registered",
            )

        transition = self._ui_transitions[transition_id]
        start_time = time.time()
        action_results: list[dict[str, Any]] = []

        try:
            self._run_actions(transition, action_results)

            # Small delay for UI to settle
            if self.config.state_activation_delay_ms > 0:
                time.sleep(self.config.state_activation_delay_ms / 1000)

            # Update multistate manager. The runtime is *driving* the UI: the
            # transition's actions have already executed and mutated the real
            # UI, so the manager must record the transition rather than reject
            # it on a stale precondition. Ensure the transition's from_states
            # are active before delegating so the manager bookkeeping stays
            # consistent with the UI we just acted on.
            if transition.from_states:
                current = set(self.manager.active_states)
                if not set(transition.from_states).issubset(current):
                    self.manager.activate_states(set(transition.from_states))
            self.manager.execute_transition(transition_id)

            duration_ms = (time.time() - start_time) * 1000

            # Record reliability
            if self._reliability:
                self._reliability.record_success(transition_id, duration_ms / 1000)

            self.logger.info(f"Executed transition '{transition_id}' successfully")

            return TransitionExecutionResult(
                success=True,
                transition_id=transition_id,
                activated_states=transition.activate_states,
                deactivated_states=transition.exit_states,
                duration_ms=duration_ms,
                action_results=action_results,
            )

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000

            # Record reliability
            if self._reliability:
                self._reliability.record_failure(transition_id, duration_ms / 1000)

            self.logger.error(f"Transition '{transition_id}' failed: {e}")

            return TransitionExecutionResult(
                success=False,
                transition_id=transition_id,
                activated_states=[],
                deactivated_states=[],
                error=str(e),
                duration_ms=duration_ms,
                action_results=action_results,
            )

    # =========================================================================
    # Pathfinding & Navigation
    # =========================================================================

    def find_path(
        self,
        target_states: list[str],
        from_states: set[str] | None = None,
    ) -> Path | None:
        """Find path to reach ALL target states.

        Args:
            target_states: States that must ALL be reached
            from_states: Starting states (uses current if None)

        Returns:
            Path to reach all targets, or None if impossible
        """
        # Sync current states
        if from_states is None:
            from_states = self.sync_active_states()

        return self.manager.find_path_to(target_states, from_states=from_states)

    def navigate_to(
        self,
        target_states: list[str],
        strategy: SearchStrategy | None = None,
    ) -> TransitionExecutionResult:
        """Navigate to target states using pathfinding.

        This finds the optimal path and executes all transitions.

        Args:
            target_states: States to reach
            strategy: Search strategy (uses config default if None)

        Returns:
            Aggregated execution result
        """
        # Try UI Bridge's navigate_to first
        try:
            result = self.client.navigate_to(target_states)
            if result.success:
                return TransitionExecutionResult(
                    success=True,
                    transition_id="ui_bridge_navigate",
                    activated_states=result.final_active_states,
                    deactivated_states=[],
                    duration_ms=result.duration_ms,
                )
        except Exception:
            pass

        # Fall back to multistate pathfinding
        path = self.find_path(target_states)

        if not path:
            return TransitionExecutionResult(
                success=False,
                transition_id="navigate",
                activated_states=[],
                deactivated_states=[],
                error=f"No path found to states: {target_states}",
            )

        # Execute path
        return self._execute_path(path)

    def _execute_path(self, path: Path) -> TransitionExecutionResult:
        """Execute a navigation path.

        Args:
            path: Path to execute

        Returns:
            Aggregated execution result
        """
        all_activated: list[str] = []
        all_deactivated: list[str] = []
        all_action_results: list[dict[str, Any]] = []
        total_duration = 0.0

        for transition in path.transitions_sequence:
            result = self.execute_transition(transition.id)

            total_duration += result.duration_ms
            all_action_results.extend(result.action_results)

            if result.success:
                all_activated.extend(result.activated_states)
                all_deactivated.extend(result.deactivated_states)
            else:
                # Path execution failed
                return TransitionExecutionResult(
                    success=False,
                    transition_id=f"path_to_{path.targets}",
                    activated_states=all_activated,
                    deactivated_states=all_deactivated,
                    error=f"Failed at transition '{transition.id}': {result.error}",
                    duration_ms=total_duration,
                    action_results=all_action_results,
                )

        return TransitionExecutionResult(
            success=True,
            transition_id=f"path_to_{[s.id for s in path.targets]}",
            activated_states=all_activated,
            deactivated_states=all_deactivated,
            duration_ms=total_duration,
            action_results=all_action_results,
        )

    # =========================================================================
    # Action Execution
    # =========================================================================

    def _run_actions(self, transition: UIBridgeTransition, results: list[dict[str, Any]]) -> None:
        """Run a transition's actions in order, adding one entry per action to ``results``.

        Each translated call is logged at debug level and recorded in its
        entry before it is made, so a failed action shows what was sent.

        Raises:
            RuntimeError: an action failed; its entry is the last in ``results``.
        """
        count = len(transition.actions)
        for position, action in enumerate(transition.actions, start=1):
            entry: dict[str, Any] = {"action": action, "call": None}
            results.append(entry)
            try:
                call = _translate_action(action)
                entry["call"] = call.record()
                self.logger.debug(
                    "Transition %r, action %d of %d: %s",
                    transition.id,
                    position,
                    count,
                    entry["call"],
                )
                self._make_call(call, action["type"])
            except Exception as e:
                entry.update(success=False, error=_describe(e))
                raise RuntimeError(f"action {position} of {count} failed: {_describe(e)}") from e
            entry["success"] = True

    def _make_call(self, call: _ActionCall, action_type: str) -> None:
        """Make one translated call; return on success, raise on any failure.

        A ``wait`` sleeps here. Every other call goes to the client verb it
        names, and its return is read under the result contract of
        :class:`UIBridgeClientProtocol`. A client without the verb fails the
        action: a missing verb is never a pass.
        """
        if call.client_verb is None:
            time.sleep(call.sleep_ms / 1000)
            return
        result = _client_verb(self.client, call, action_type)(*call.args, **call.kwargs)
        failure = _result_failure(result)
        if failure is not None:
            raise RuntimeError(f"{call.client_verb} {failure}")

    @staticmethod
    def _load_refusals(transition: UIBridgeTransition, client: Any) -> list[str]:
        """Why each of a transition's actions cannot run on ``client``.

        Empty when every action can run. Each reason names the transition and
        the action's position in it.
        """
        where = f"transition {transition.id!r}"
        if not isinstance(transition.actions, list):
            return [f"{where}: actions is not a list (got {type(transition.actions).__name__})"]

        refusals: list[str] = []
        count = len(transition.actions)
        for position, action in enumerate(transition.actions, start=1):
            try:
                call = _translate_action(action)
                if call.client_verb is not None:
                    _client_verb(client, call, action["type"])
            except _UnrunnableActionError as e:
                refusals.append(f"{where}, action {position} of {count}: {e}")
        return refusals

    # =========================================================================
    # Reliability & Statistics
    # =========================================================================

    def get_transition_reliability(self, transition_id: str) -> float:
        """Get reliability score for a transition.

        Args:
            transition_id: Transition to check

        Returns:
            Reliability score (0.0 to 1.0)
        """
        if not self._reliability:
            return 1.0

        stats = self._reliability.get_stats(transition_id)
        return float(stats.success_rate)

    def get_dynamic_path_cost(self, transition_id: str) -> float:
        """Get dynamic path cost adjusted for reliability.

        Args:
            transition_id: Transition to check

        Returns:
            Adjusted path cost
        """
        if transition_id not in self._ui_transitions:
            return float("inf")

        base_cost = self._ui_transitions[transition_id].path_cost

        if self._reliability:
            return float(self._reliability.get_dynamic_cost(transition_id, base_cost))

        return base_cost

    def get_statistics(self) -> dict[str, Any]:
        """Get runtime statistics.

        Returns:
            Dictionary with runtime statistics
        """
        complexity = self.manager.analyze_complexity()

        stats: dict[str, Any] = {
            "states": {
                "registered": len(self._ui_states),
                "active": len(self.get_active_states()),
                "multistate_states": complexity["num_states"],
                "reachable": complexity["reachable_states"],
            },
            "transitions": {
                "registered": len(self._ui_transitions),
                "available": len(self.manager.get_available_transitions()),
                "multistate_transitions": complexity["num_transitions"],
            },
            "groups": complexity["num_groups"],
            "complexity": complexity,
        }

        if self._reliability:
            stats["reliability"] = self._reliability.get_summary()

        return stats

    # =========================================================================
    # Serialization
    # =========================================================================

    def to_dict(self) -> dict[str, Any]:
        """Serialize runtime state to dictionary.

        Returns:
            Dictionary representation
        """
        return {
            "states": {sid: vars(s) for sid, s in self._ui_states.items()},
            "transitions": {tid: vars(t) for tid, t in self._ui_transitions.items()},
            "active_states": list(self.get_active_states()),
            "config": vars(self.config),
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        client: UIBridgeClientProtocol,
    ) -> UIBridgeRuntime:
        """Create runtime from dictionary.

        Loads the :meth:`to_dict` shape and the web export
        (qontinui-web ``build_export_response``). ``config`` is read by the
        keys :class:`UIBridgeRuntimeConfig` declares; the export's display keys
        (``name``, ``description``, ``render_count``, ``element_count``,
        ``include_html_ids``) are ignored and any other key is refused. Only a
        missing or ``null`` ``config`` reads as empty; any other non-object is
        refused.

        Every state and transition is checked before the runtime is returned,
        and one ValueError names every fault, each with what it is in: a
        ``config`` it cannot read (the rest is then checked under the default
        config); ``states`` or ``transitions`` that are not an object (missing
        or ``null`` reads as empty); a state or transition whose dict has an
        unexpected field or lacks a required one, whose ``id`` is not a string
        or whose state-list field is not a list, or that cannot be registered
        (a duplicate id, a transition naming an unregistered state); and an
        action with no
        ``type`` or an unknown one, a ``target`` that is not a string, a field
        its type requires missing (a ``target`` for an element type, ``text``
        for ``type``, ``value`` for ``select`` and ``setValue``, ``url`` for
        ``navigate``, ``delay_ms`` for ``wait``, a ``drag_target`` or a JSON
        ``{x, y}`` ``drag_target_position`` for ``drag``), a ``button`` that is
        not left, right or middle or that contradicts its type (only ``click``
        picks its verb by button; ``rightClick`` takes ``right``, every other
        type ``left`` or none), a named ``drag_target_position`` other than ``center``,
        or a client without the verb the action needs (``execute_action``, or
        ``page_navigate`` for ``navigate``).

        Raises:
            ValueError: any fault above.
        """
        load_refusals: list[str] = []
        raw_config = data.get("config")
        try:
            config = cls._config_from_dict({} if raw_config is None else raw_config)
        except ValueError as e:
            load_refusals.append(str(e))
            config = UIBridgeRuntimeConfig()
        runtime = cls(client, config)

        states = _stored_records(data, "states", load_refusals)
        transitions = _stored_records(data, "transitions", load_refusals)
        load_refusals.extend(runtime._load_states(states))
        transition_refusals, action_refusals = runtime._load_transitions(transitions)
        load_refusals.extend(transition_refusals)
        if load_refusals or action_refusals:
            raise ValueError(_refusal_message(load_refusals, action_refusals))
        return runtime

    def _load_states(self, states: Mapping[str, Any]) -> list[str]:
        """Build and register each stored state; why each that could not be is refused."""
        refusals: list[str] = []
        for key, state_data in states.items():
            try:
                state = _record_from_dict(UIBridgeState, state_data)
                self._register_loaded(state)
            except ValueError as e:
                refusals.append(f"state {key!r}: {e}")
        return refusals

    def _load_transitions(self, transitions: Mapping[str, Any]) -> tuple[list[str], list[str]]:
        """Build, check and register each stored transition.

        Returns the refusals of transitions that cannot be built or registered,
        and of actions that cannot run. A transition whose actions are refused
        is still registered so its other faults are named in the same load;
        ``from_dict`` then refuses the whole machine.
        """
        load_refusals: list[str] = []
        action_refusals: list[str] = []
        for key, trans_data in transitions.items():
            try:
                trans = _record_from_dict(UIBridgeTransition, trans_data)
            except ValueError as e:
                load_refusals.append(f"transition {key!r}: {e}")
                continue
            action_refusals.extend(self._load_refusals(trans, self.client))
            try:
                self._register_loaded(trans)
            except ValueError as e:
                load_refusals.append(f"transition {key!r}: {e}")
        return load_refusals, action_refusals

    def _register_loaded(self, record: UIBridgeState | UIBridgeTransition) -> None:
        """Register a state or transition built from its stored dict.

        Raises:
            ValueError: a field registration reads has the wrong type, or the
                registration itself refuses it. A TypeError (an unhashable
                element id, a group that is not a string) or a multistate
                manager error from registering is raised as a ValueError too,
                so the load names it with its record.
        """
        faults = _wrong_typed_fields(record)
        if faults:
            raise ValueError(faults)
        try:
            if isinstance(record, UIBridgeState):
                self.register_state(record)
            else:
                self.register_transition(record)
        except (TypeError, StateManagerError) as e:
            raise ValueError(f"cannot register: {_describe(e)}") from e

    @staticmethod
    def _config_from_dict(config_data: Any) -> UIBridgeRuntimeConfig:
        """Build the runtime config from the keys it declares.

        Raises:
            ValueError: ``config_data`` is not an object, or holds a key that is
                neither declared nor one of the export's display keys.
        """
        if not isinstance(config_data, Mapping):
            raise ValueError(f"config must be an object, got {type(config_data).__name__}")
        declared = {f.name for f in dataclasses.fields(UIBridgeRuntimeConfig)}
        unknown = sorted(
            str(key)
            for key in config_data
            if key not in declared and key not in _EXPORT_DISPLAY_CONFIG_KEYS
        )
        if unknown:
            raise ValueError(
                f"config has unknown key(s) {', '.join(map(repr, unknown))}; the runtime "
                f"reads {', '.join(sorted(declared))}"
            )
        return UIBridgeRuntimeConfig(
            **{key: value for key, value in config_data.items() if key in declared}
        )


def generate_state_id(element_ids: list[str]) -> str:
    """Generate a deterministic state ID from element IDs.

    This creates a stable ID based on the sorted element combination.

    Args:
        element_ids: Elements that define the state

    Returns:
        Deterministic state ID
    """
    sorted_ids = sorted(element_ids)
    hash_input = "|".join(sorted_ids)
    hash_value = hashlib.sha256(hash_input.encode()).hexdigest()[:12]
    return f"state_{hash_value}"
