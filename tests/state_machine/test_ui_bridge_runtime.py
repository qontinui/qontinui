"""Tests for UI Bridge Runtime state machine integration.

These tests verify the state machine integration works correctly
with mock UI Bridge client.
"""

import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from multistate.manager import StateManagerError

# Import the runtime components
from qontinui.state_machine import (
    StateDiscoveryConfig,
    TransitionDetector,
    TransitionDetectorConfig,
    UIBridgeRuntime,
    UIBridgeRuntimeConfig,
    UIBridgeState,
    UIBridgeStateDiscovery,
    UIBridgeTransition,
    generate_state_id,
    ui_bridge_runtime,
)
from qontinui.state_machine.ui_bridge_runtime import _STORED_ACTION_TYPES

# The wait keywords the runtime passes with every element verb: a verb whose
# ui-bridge per-verb method waits by default (click, type, select, ...) asks for
# a visible, enabled element, and every other verb asks for no wait.
WAIT = {"wait_visible": True, "wait_enabled": True}
NO_WAIT = {"wait_visible": False, "wait_enabled": False}


class MockUIBridgeClient:
    """Mock UI Bridge client for testing.

    Its two action verbs record every call and answer ``result``: by default a
    plain dict, the shape the runner's HTTP client returns (an envelope's
    ``data``), not an object with a ``success`` attribute. ``execute_action``
    records the keywords exactly as they were passed.
    """

    def __init__(self) -> None:
        self._visible_elements: set[str] = set()
        self.calls: list[tuple[Any, ...]] = []
        self.result: Any = {"success": True}

    def set_visible_elements(self, elements: list[str]) -> None:
        """Set which elements are visible."""
        self._visible_elements = set(elements)

    def find(
        self,
        *,
        interactive_only: bool = False,
        include_hidden: bool = False,
    ) -> Any:
        """Mock find method."""

        class Element:
            def __init__(self, elem_id: str):
                self.id = elem_id

        class Response:
            def __init__(self, elements: set[str]):
                self.elements = [Element(e) for e in elements]

        return Response(self._visible_elements)

    def get_active_states(self) -> list[str]:
        """Mock get_active_states - returns empty to force element detection."""
        return []

    def execute_transition(self, transition_id: str) -> Any:
        """Mock execute_transition."""
        return MagicMock(success=True)

    def navigate_to(self, target_states: list[str]) -> Any:
        """Mock navigate_to - raises to fall back to pathfinding."""
        raise NotImplementedError("Use pathfinding")

    def execute_action(
        self, element_id: str, action: str, params: dict[str, Any], **kwargs: Any
    ) -> Any:
        """Record an element action, with the keywords it was passed."""
        self.calls.append(("execute_action", element_id, action, params, kwargs))
        return self.result

    def page_navigate(self, url: str) -> Any:
        """Record a page navigation."""
        self.calls.append(("page_navigate", url))
        return self.result


class ClickAndTypeOnlyClient:
    """The runner bridge's client before it gained the two action verbs.

    It has ``click`` and ``type``, and neither ``execute_action`` nor
    ``page_navigate``: the published executor can pair this runtime with it.
    """

    def find(self, *, interactive_only: bool = False, include_hidden: bool = False) -> Any:
        return SimpleNamespace(elements=[])

    def get_active_states(self) -> list[str]:
        return []

    def execute_transition(self, transition_id: str) -> Any:
        raise NotImplementedError

    def navigate_to(self, target_states: list[str]) -> Any:
        raise NotImplementedError

    def click(self, element_id: str, **kwargs: Any) -> Any:
        return {"success": True}

    def type(self, element_id: str, text: str, **kwargs: Any) -> Any:
        return {"success": True}


def _machine(
    *actions: Any,
    transition_id: str = "open_settings",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A stored machine of one transition holding ``actions``, as from_dict reads it."""
    return {
        "states": {
            "dashboard": {"id": "dashboard", "name": "Dashboard", "element_ids": ["nav"]},
            "settings": {"id": "settings", "name": "Settings", "element_ids": ["panel"]},
        },
        "transitions": {
            transition_id: {
                "id": transition_id,
                "name": "Open settings",
                "from_states": ["dashboard"],
                "activate_states": ["settings"],
                "exit_states": [],
                "actions": list(actions),
            }
        },
        "config": {"state_activation_delay_ms": 0} if config is None else config,
    }


def _record_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replace the runtime's ``time.sleep`` with a recorder; return what it records."""
    sleeps: list[float] = []
    monkeypatch.setattr(ui_bridge_runtime.time, "sleep", sleeps.append)
    return sleeps


class TestUIBridgeState:
    """Tests for UIBridgeState dataclass."""

    def test_state_creation(self) -> None:
        """Test creating a basic state."""
        state = UIBridgeState(
            id="dashboard",
            name="Dashboard View",
            element_ids=["nav-menu", "sidebar", "main-content"],
        )

        assert state.id == "dashboard"
        assert state.name == "Dashboard View"
        assert len(state.element_ids) == 3
        assert state.blocking is False
        assert state.path_cost == 1.0

    def test_state_with_blocking(self) -> None:
        """Test creating a blocking (modal) state."""
        state = UIBridgeState(
            id="confirm_dialog",
            name="Confirmation Dialog",
            element_ids=["dialog-overlay", "dialog-content", "confirm-btn"],
            blocking=True,
            blocks=["dashboard", "sidebar"],
        )

        assert state.blocking is True
        assert "dashboard" in state.blocks

    def test_to_multistate_conversion(self) -> None:
        """Test converting to multistate format."""
        state = UIBridgeState(
            id="test_state",
            name="Test State",
            element_ids=["elem1", "elem2"],
            blocking=True,
            blocks=["other_state"],
            group="modals",
        )

        ms_params = state.to_multistate()

        assert ms_params["id"] == "test_state"
        assert ms_params["name"] == "Test State"
        assert ms_params["blocking"] is True
        assert "elem1" in ms_params["elements"]
        assert ms_params["group"] == "modals"


class TestUIBridgeTransition:
    """Tests for UIBridgeTransition dataclass."""

    def test_transition_creation(self) -> None:
        """Test creating a basic transition."""
        transition = UIBridgeTransition(
            id="open_settings",
            name="Open Settings Panel",
            from_states=["dashboard"],
            activate_states=["settings_panel"],
            exit_states=[],
            actions=[{"type": "click", "target": "settings-btn"}],
        )

        assert transition.id == "open_settings"
        assert "dashboard" in transition.from_states
        assert "settings_panel" in transition.activate_states
        assert len(transition.actions) == 1


class TestUIBridgeRuntime:
    """Tests for UIBridgeRuntime."""

    def test_runtime_creation(self) -> None:
        """Test creating runtime with mock client."""
        client = MockUIBridgeClient()
        runtime = UIBridgeRuntime(client)

        assert runtime.client == client
        assert runtime.manager is not None

    def test_register_state(self) -> None:
        """Test registering a state."""
        client = MockUIBridgeClient()
        runtime = UIBridgeRuntime(client)

        state = UIBridgeState(
            id="test_state",
            name="Test State",
            element_ids=["elem1", "elem2"],
        )

        runtime.register_state(state)

        assert "test_state" in runtime._ui_states
        assert "elem1" in runtime._element_to_states
        assert "test_state" in runtime._element_to_states["elem1"]

    def test_register_duplicate_state_fails(self) -> None:
        """Test that registering duplicate state fails."""
        client = MockUIBridgeClient()
        runtime = UIBridgeRuntime(client)

        state = UIBridgeState(id="test", name="Test", element_ids=["e1"])
        runtime.register_state(state)

        with pytest.raises(ValueError, match="already registered"):
            runtime.register_state(state)

    def test_register_transition(self) -> None:
        """Test registering a transition."""
        client = MockUIBridgeClient()
        runtime = UIBridgeRuntime(client)

        # Register states first
        runtime.register_state(
            UIBridgeState(id="state_a", name="State A", element_ids=["a1"])
        )
        runtime.register_state(
            UIBridgeState(id="state_b", name="State B", element_ids=["b1"])
        )

        # Register transition
        transition = UIBridgeTransition(
            id="a_to_b",
            name="A to B",
            from_states=["state_a"],
            activate_states=["state_b"],
            exit_states=["state_a"],
            actions=[{"type": "click", "target": "btn"}],
        )

        runtime.register_transition(transition)

        assert "a_to_b" in runtime._ui_transitions

    def test_detect_states_from_elements(self) -> None:
        """Test state detection from visible elements."""
        client = MockUIBridgeClient()
        runtime = UIBridgeRuntime(client)

        # Register states
        runtime.register_state(
            UIBridgeState(
                id="dashboard", name="Dashboard", element_ids=["nav", "sidebar"]
            )
        )
        runtime.register_state(
            UIBridgeState(
                id="settings", name="Settings", element_ids=["settings-panel"]
            )
        )

        # Set visible elements to match dashboard
        client.set_visible_elements(["nav", "sidebar", "extra-elem"])

        active = runtime.get_active_states()

        assert "dashboard" in active
        assert "settings" not in active

    def test_execute_transition_success(self) -> None:
        """Test successful transition execution."""
        client = MockUIBridgeClient()
        config = UIBridgeRuntimeConfig(state_activation_delay_ms=0)
        runtime = UIBridgeRuntime(client, config)

        # Register states and transition
        runtime.register_state(
            UIBridgeState(id="login", name="Login", element_ids=["login-form"])
        )
        runtime.register_state(
            UIBridgeState(id="dashboard", name="Dashboard", element_ids=["dashboard"])
        )

        runtime.register_transition(
            UIBridgeTransition(
                id="do_login",
                name="Login",
                from_states=["login"],
                activate_states=["dashboard"],
                exit_states=["login"],
                actions=[{"type": "click", "target": "submit-btn"}],
            )
        )

        result = runtime.execute_transition("do_login")

        assert result.success is True
        assert "dashboard" in result.activated_states
        assert "login" in result.deactivated_states
        assert client.calls == [("execute_action", "submit-btn", "click", {}, WAIT)]

    def test_execute_transition_not_found(self) -> None:
        """Test transition execution with unknown transition."""
        client = MockUIBridgeClient()
        runtime = UIBridgeRuntime(client)

        result = runtime.execute_transition("unknown_transition")

        assert result.success is False
        assert "not registered" in result.error


# The nineteen action types the web API stores: qontinui-web
# ``UIBridgeTransitionActionCreate`` (backend/app/schemas/ui_bridge_state.py).
STORED_ACTION_TYPES = [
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
    "wait",
    "navigate",
]

# One stored action per type, carrying every field its type reads, with the
# exact client calls and runtime sleeps (in seconds) it must produce.
STORED_ACTION_CALLS = [
    pytest.param(
        {"type": "click", "target": "save", "position": {"x": 3, "y": 4}},
        [("execute_action", "save", "click", {"position": {"x": 3, "y": 4}}, WAIT)],
        [],
        id="click",
    ),
    pytest.param(
        {"type": "doubleClick", "target": "row-1", "position": {"x": 1, "y": 2}},
        [("execute_action", "row-1", "doubleClick", {"position": {"x": 1, "y": 2}}, WAIT)],
        [],
        id="doubleClick",
    ),
    pytest.param(
        {"type": "rightClick", "target": "row-1", "position": {"x": 5, "y": 6}},
        [("execute_action", "row-1", "rightClick", {"position": {"x": 5, "y": 6}}, WAIT)],
        [],
        id="rightClick",
    ),
    pytest.param(
        {
            "type": "type",
            "target": "email",
            "text": "a@b.c",
            "clear_first": True,
            "type_delay": 15,
        },
        [("execute_action", "email", "type", {"text": "a@b.c", "clear": True, "delay": 15}, WAIT)],
        [],
        id="type",
    ),
    pytest.param(
        {"type": "clear", "target": "email"},
        [("execute_action", "email", "clear", {}, WAIT)],
        [],
        id="clear",
    ),
    pytest.param(
        {"type": "select", "target": "country", "value": "Canada", "select_by_label": True},
        [("execute_action", "country", "select", {"value": "Canada", "byLabel": True}, WAIT)],
        [],
        id="select",
    ),
    pytest.param(
        {"type": "focus", "target": "email"},
        [("execute_action", "email", "focus", {}, NO_WAIT)],
        [],
        id="focus",
    ),
    pytest.param(
        {"type": "blur", "target": "email"},
        [("execute_action", "email", "blur", {}, NO_WAIT)],
        [],
        id="blur",
    ),
    pytest.param(
        {"type": "hover", "target": "menu", "position": {"x": 7, "y": 8}},
        [("execute_action", "menu", "hover", {"position": {"x": 7, "y": 8}}, NO_WAIT)],
        [],
        id="hover",
    ),
    pytest.param(
        {"type": "scroll", "target": "list", "scroll_direction": "down", "scroll_amount": 300},
        [("execute_action", "list", "scroll", {"direction": "down", "amount": 300}, NO_WAIT)],
        [],
        id="scroll",
    ),
    pytest.param(
        {"type": "check", "target": "terms"},
        [("execute_action", "terms", "check", {}, NO_WAIT)],
        [],
        id="check",
    ),
    pytest.param(
        {"type": "uncheck", "target": "terms"},
        [("execute_action", "terms", "uncheck", {}, NO_WAIT)],
        [],
        id="uncheck",
    ),
    pytest.param(
        {"type": "toggle", "target": "dark-mode"},
        [("execute_action", "dark-mode", "toggle", {}, NO_WAIT)],
        [],
        id="toggle",
    ),
    pytest.param(
        {"type": "setValue", "target": "date", "value": "2026-12-08"},
        [("execute_action", "date", "setValue", {"value": "2026-12-08"}, NO_WAIT)],
        [],
        id="setValue",
    ),
    pytest.param(
        {
            "type": "drag",
            "target": "card",
            "drag_target": "done-column",
            "drag_target_position": '{"x": 10, "y": 20}',
            "drag_steps": 5,
            "drag_hold_delay": 150,
            "drag_html5": False,
        },
        [
            (
                "execute_action",
                "card",
                "drag",
                {
                    "target": {"elementId": "done-column"},
                    "targetOffset": {"x": 10, "y": 20},
                    "steps": 5,
                    "holdDelay": 150,
                    "html5": False,
                },
                NO_WAIT,
            )
        ],
        [],
        id="drag",
    ),
    pytest.param(
        {"type": "submit", "target": "login-form"},
        [("execute_action", "login-form", "submit", {}, NO_WAIT)],
        [],
        id="submit",
    ),
    pytest.param(
        {"type": "reset", "target": "login-form"},
        [("execute_action", "login-form", "reset", {}, NO_WAIT)],
        [],
        id="reset",
    ),
    pytest.param({"type": "wait", "delay_ms": 250}, [], [0.25], id="wait"),
    pytest.param(
        {"type": "navigate", "url": "/settings"},
        [("page_navigate", "/settings")],
        [],
        id="navigate",
    ),
]

# Actions from_dict must refuse, each with a fragment of the reason it gives.
UNRUNNABLE_ACTIONS = [
    pytest.param({"target": "save"}, "no type", id="no-type"),
    pytest.param(
        # A spec-compiled action: an ElementQuery target and no type.
        {
            "target": {"role": "tab", "id": "tab-debug-22"},
            "action": "click",
            "params": {},
            "waitAfter": 100,
        },
        "no type",
        id="spec-compiled-action",
    ),
    pytest.param({"type": "bogus", "target": "x"}, "unknown type 'bogus'", id="unknown-type"),
    pytest.param(
        {"type": "click", "target": {"role": "tab", "id": "tab-debug-22"}},
        "'click' has a dict target",
        id="non-string-target",
    ),
    pytest.param({"type": "click"}, "'click' needs a target", id="click-without-target"),
    pytest.param(
        # The qontinui recording pipeline's shape: a fingerprint, no target.
        {"type": "click", "targetFingerprint": "fp-1", "actionId": "a-1"},
        "'click' needs a target",
        id="recorded-action-without-target",
    ),
    pytest.param({"type": "type", "target": "email"}, "'type' needs text", id="type-without-text"),
    pytest.param(
        {"type": "select", "target": "country"}, "'select' needs value", id="select-without-value"
    ),
    pytest.param(
        {"type": "setValue", "target": "date"},
        "'setValue' needs value",
        id="setValue-without-value",
    ),
    pytest.param({"type": "navigate"}, "'navigate' needs url", id="navigate-without-url"),
    pytest.param({"type": "wait"}, "'wait' needs delay_ms", id="wait-without-delay_ms"),
    pytest.param(
        {"type": "wait", "delay_ms": -1},
        "'wait' needs delay_ms, a number of milliseconds >= 0 (got -1)",
        id="wait-with-negative-delay_ms",
    ),
    pytest.param(
        {"type": "wait", "delay_ms": True},
        "'wait' needs delay_ms, a number of milliseconds >= 0 (got True)",
        id="wait-with-bool-delay_ms",
    ),
    pytest.param(
        {"type": "drag", "target": "card"},
        "'drag' needs drag_target or a JSON {x, y} drag_target_position",
        id="drag-without-target-or-position",
    ),
    pytest.param(
        {"type": "drag", "target": "card", "drag_target_position": "center"},
        "'drag' needs drag_target or a JSON {x, y} drag_target_position",
        id="drag-to-the-center-of-nothing",
    ),
    pytest.param(
        {"type": "click", "target": "save", "button": "side"},
        "'click' has button 'side'; a button is left, right or middle",
        id="unknown-button",
    ),
    pytest.param(
        {"type": "doubleClick", "target": "row-1", "button": "right"},
        "'doubleClick' has button 'right', which contradicts its own button 'left'",
        id="doubleClick-with-right-button",
    ),
    pytest.param(
        {"type": "rightClick", "target": "row-1", "button": "left"},
        "'rightClick' has button 'left', which contradicts its own button 'right'",
        id="rightClick-with-left-button",
    ),
    pytest.param(
        {"type": "rightClick", "target": "row-1", "button": "middle"},
        "'rightClick' has button 'middle', which contradicts its own button 'right'",
        id="rightClick-with-middle-button",
    ),
    pytest.param(
        {"type": "hover", "target": "menu", "button": "middle"},
        "'hover' has button 'middle', which contradicts its own button 'left'",
        id="hover-with-middle-button",
    ),
    pytest.param(
        {"type": "wait", "delay_ms": 5, "button": "right"},
        "'wait' presses no button, so its button may only be 'left' or absent (got 'right')",
        id="wait-with-right-button",
    ),
    pytest.param(
        {"type": "navigate", "url": "/home", "button": "middle"},
        "'navigate' presses no button, so its button may only be 'left' or absent (got 'middle')",
        id="navigate-with-middle-button",
    ),
    pytest.param(
        {"type": "drag", "target": "card", "drag_target": "done", "drag_target_position": "top"},
        "drag_target_position 'top'",
        id="named-drag-position",
    ),
]


class TestStoredActionTypes:
    """The runtime runs all nineteen stored types, read in the API's spelling."""

    def test_the_case_table_covers_the_nineteen_stored_types(self) -> None:
        """Guard: the API's types are the runtime's, and the mapping test covers each once."""
        assert sorted(STORED_ACTION_TYPES) == sorted(_STORED_ACTION_TYPES)
        covered = [case.values[0]["type"] for case in STORED_ACTION_CALLS]
        assert sorted(covered) == sorted(STORED_ACTION_TYPES)

    @pytest.mark.parametrize(("action", "expected_calls", "expected_sleeps"), STORED_ACTION_CALLS)
    def test_each_stored_action_type_issues_its_mapped_client_call(
        self,
        action: dict[str, Any],
        expected_calls: list[tuple[Any, ...]],
        expected_sleeps: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A stored action loads, runs, and makes exactly its mapped client call."""
        sleeps = _record_sleeps(monkeypatch)
        client = MockUIBridgeClient()
        runtime = UIBridgeRuntime.from_dict(_machine(action), client)

        result = runtime.execute_transition("open_settings")

        assert result.success is True, result.error
        assert client.calls == expected_calls
        assert sleeps == expected_sleeps

    def test_wait_sleeps_delay_ms(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sleeps = _record_sleeps(monkeypatch)
        client = MockUIBridgeClient()
        runtime = UIBridgeRuntime.from_dict(_machine({"type": "wait", "delay_ms": 40}), client)

        assert runtime.execute_transition("open_settings").success is True
        assert sleeps == [0.04]
        assert client.calls == []

    def test_type_sends_clear_from_clear_first_and_delay_from_type_delay(self) -> None:
        client = MockUIBridgeClient()
        action = {
            "type": "type",
            "target": "email",
            "text": "a@b.c",
            "clear_first": True,
            "type_delay": 25,
        }
        runtime = UIBridgeRuntime.from_dict(_machine(action), client)

        assert runtime.execute_transition("open_settings").success is True
        assert client.calls == [
            ("execute_action", "email", "type", {"text": "a@b.c", "clear": True, "delay": 25}, WAIT)
        ]

    def test_select_sends_by_label(self) -> None:
        client = MockUIBridgeClient()
        action = {"type": "select", "target": "country", "value": "Canada", "select_by_label": True}
        runtime = UIBridgeRuntime.from_dict(_machine(action), client)

        assert runtime.execute_transition("open_settings").success is True
        assert client.calls == [
            ("execute_action", "country", "select", {"value": "Canada", "byLabel": True}, WAIT)
        ]

    def test_drag_sends_a_stored_html5_false(self) -> None:
        """A stored False is sent: dropped, the React relay's default (true) applies."""
        client = MockUIBridgeClient()
        action = {"type": "drag", "target": "card", "drag_target": "done", "drag_html5": False}
        runtime = UIBridgeRuntime.from_dict(_machine(action), client)

        assert runtime.execute_transition("open_settings").success is True
        assert client.calls == [
            (
                "execute_action",
                "card",
                "drag",
                {"target": {"elementId": "done"}, "html5": False},
                NO_WAIT,
            )
        ]

    @pytest.mark.parametrize(
        ("drag_fields", "expected_params"),
        [
            pytest.param(
                {"drag_target": "done"},
                {"target": {"elementId": "done"}},
                id="target-without-position",
            ),
            pytest.param(
                {"drag_target": "done", "drag_target_position": "center"},
                {"target": {"elementId": "done"}},
                id="center-sends-no-position",
            ),
            pytest.param(
                {"drag_target": "done", "drag_target_position": '{"x": 4, "y": 9}'},
                {"target": {"elementId": "done"}, "targetOffset": {"x": 4, "y": 9}},
                id="point-on-a-target-is-a-target-offset",
            ),
            pytest.param(
                {"drag_target_position": '{"x": 640.5, "y": 360}'},
                {"targetPosition": {"x": 640.5, "y": 360}},
                id="point-without-a-target-is-a-target-position",
            ),
        ],
    )
    def test_drag_maps_drag_target_position(
        self, drag_fields: dict[str, Any], expected_params: dict[str, Any]
    ) -> None:
        client = MockUIBridgeClient()
        runtime = UIBridgeRuntime.from_dict(
            _machine({"type": "drag", "target": "card", **drag_fields}), client
        )

        assert runtime.execute_transition("open_settings").success is True
        assert client.calls == [("execute_action", "card", "drag", expected_params, NO_WAIT)]

    @pytest.mark.parametrize(
        ("button", "verb"),
        [("left", "click"), ("right", "rightClick"), ("middle", "middleClick")],
    )
    def test_click_button_chooses_the_verb(self, button: str, verb: str) -> None:
        """The UI Bridge has a verb per button, not a button param."""
        client = MockUIBridgeClient()
        action = {"type": "click", "target": "row-1", "button": button}
        runtime = UIBridgeRuntime.from_dict(_machine(action), client)

        assert runtime.execute_transition("open_settings").success is True
        assert client.calls == [("execute_action", "row-1", verb, {}, WAIT)]

    @pytest.mark.parametrize(
        ("action_type", "button"),
        [("rightClick", "right"), ("doubleClick", "left"), ("hover", "left")],
    )
    def test_a_button_that_agrees_with_its_type_runs_the_type(
        self, action_type: str, button: str
    ) -> None:
        """Off click, a button is allowed only when it names the type's own button."""
        client = MockUIBridgeClient()
        action = {"type": action_type, "target": "row-1", "button": button}
        runtime = UIBridgeRuntime.from_dict(_machine(action), client)

        assert runtime.execute_transition("open_settings").success is True
        waits = NO_WAIT if action_type == "hover" else WAIT
        assert client.calls == [("execute_action", "row-1", action_type, {}, waits)]

    def test_wait_and_navigate_accept_a_left_button(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """They press no button; 'left' is the stored default, so it is not a contradiction."""
        sleeps = _record_sleeps(monkeypatch)
        client = MockUIBridgeClient()
        actions = (
            {"type": "wait", "delay_ms": 5, "button": "left"},
            {"type": "navigate", "url": "/home", "button": "left"},
        )
        runtime = UIBridgeRuntime.from_dict(_machine(*actions), client)

        assert runtime.execute_transition("open_settings").success is True
        assert sleeps == [0.005]
        assert client.calls == [("page_navigate", "/home")]

    def test_the_legacy_keys_are_not_read(self) -> None:
        """elementId, delayMs, delay and clear are not the stored spelling."""
        for legacy, reason in [
            ({"type": "click", "elementId": "save"}, "'click' needs a target"),
            ({"type": "wait", "delayMs": 5}, "'wait' needs delay_ms"),
            ({"type": "wait", "delay": 5}, "'wait' needs delay_ms"),
        ]:
            with pytest.raises(ValueError) as refused:
                UIBridgeRuntime.from_dict(_machine(legacy), MockUIBridgeClient())
            assert reason in str(refused.value)

        client = MockUIBridgeClient()
        action = {"type": "type", "target": "email", "text": "x", "clear": True}
        runtime = UIBridgeRuntime.from_dict(_machine(action), client)

        assert runtime.execute_transition("open_settings").success is True
        assert client.calls == [("execute_action", "email", "type", {"text": "x"}, WAIT)]


class TestLoadChecks:
    """from_dict refuses what the runtime cannot run; register_transition does not."""

    @pytest.mark.parametrize(("action", "reason"), UNRUNNABLE_ACTIONS)
    def test_from_dict_refuses_an_unrunnable_action_naming_the_transition(
        self, action: dict[str, Any], reason: str
    ) -> None:
        runnable = {"type": "click", "target": "nav"}

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(_machine(runnable, action), MockUIBridgeClient())

        message = str(refused.value)
        assert "transition 'open_settings', action 2 of 2" in message
        assert reason in message

    def test_from_dict_names_every_refused_transition(self) -> None:
        data = _machine({"type": "select", "target": "country"}, transition_id="pick_country")
        data["transitions"]["go_home"] = {
            "id": "go_home",
            "name": "Go home",
            "from_states": ["settings"],
            "activate_states": ["dashboard"],
            "exit_states": ["settings"],
            "actions": [{"type": "navigate"}],
        }

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        message = str(refused.value)
        assert "2 action(s) cannot run" in message
        assert "transition 'pick_country', action 1 of 1: 'select' needs value" in message
        assert "transition 'go_home', action 1 of 1: 'navigate' needs url" in message

    @pytest.mark.parametrize(
        ("action", "verb"),
        [
            pytest.param({"type": "click", "target": "save"}, "execute_action", id="element"),
            pytest.param({"type": "navigate", "url": "/settings"}, "page_navigate", id="navigate"),
        ],
    )
    def test_from_dict_refuses_an_action_whose_client_verb_is_missing(
        self, action: dict[str, Any], verb: str
    ) -> None:
        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(_machine(action), ClickAndTypeOnlyClient())

        message = str(refused.value)
        assert "transition 'open_settings', action 1 of 1" in message
        assert f"needs the client verb {verb}" in message

    @pytest.mark.parametrize(
        "export_config",
        [
            pytest.param(
                # qontinui-web build_export_response
                # (backend/app/api/v1/endpoints/ui_bridge_states/_presenters.py).
                {"name": "Shop", "description": None, "render_count": 12, "element_count": 40},
                id="web-export",
            ),
            pytest.param(
                # A config block carrying include_html_ids, the key
                # qontinui-workflow-utils buildExportConfig adds; the states and
                # transitions here are still the web export's.
                {
                    "name": "Shop",
                    "description": "Checkout flow",
                    "render_count": 12,
                    "element_count": 40,
                    "include_html_ids": False,
                },
                id="config-block-with-include_html_ids",
            ),
        ],
    )
    def test_from_dict_loads_the_web_export_shape(
        self, export_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The exact build_export_response shape loads, its config block ignored."""
        _record_sleeps(monkeypatch)
        state_fields = {
            "blocking": False,
            "blocks": [],
            "group": None,
            "path_cost": 1.0,
            "metadata": {},
        }
        export = {
            "states": {
                "login": {
                    "id": "login",
                    "name": "Login",
                    "element_ids": ["login-form"],
                    **state_fields,
                },
                "dashboard": {
                    "id": "dashboard",
                    "name": "Dashboard",
                    "element_ids": ["dashboard"],
                    **state_fields,
                },
            },
            "transitions": {
                "do_login": {
                    "id": "do_login",
                    "name": "Log in",
                    "from_states": ["login"],
                    "activate_states": ["dashboard"],
                    "exit_states": ["login"],
                    "actions": [
                        {"type": "type", "target": "email", "text": "a@b.c"},
                        {"type": "click", "target": "submit-btn"},
                    ],
                    "path_cost": 1.0,
                    "stays_visible": False,
                    "metadata": {},
                },
            },
            "config": export_config,
        }
        client = MockUIBridgeClient()

        runtime = UIBridgeRuntime.from_dict(export, client)

        assert set(runtime._ui_states) == {"login", "dashboard"}
        assert set(runtime._ui_transitions) == {"do_login"}
        assert runtime.config == UIBridgeRuntimeConfig()
        assert runtime.execute_transition("do_login").success is True
        assert client.calls == [
            ("execute_action", "email", "type", {"text": "a@b.c"}, WAIT),
            ("execute_action", "submit-btn", "click", {}, WAIT),
        ]

    def test_from_dict_refuses_an_unknown_config_key_naming_it(self) -> None:
        data = _machine(
            {"type": "click", "target": "nav"},
            config={"state_activation_delay_ms": 0, "max_retries": 3},
        )

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        assert "config has unknown key(s) 'max_retries'" in str(refused.value)

    def test_from_dict_names_an_unregistered_state_and_an_unrunnable_action_in_one_load(
        self,
    ) -> None:
        data = _machine({"target": "save"}, transition_id="save_settings")
        data["transitions"]["open_ghost"] = {
            "id": "open_ghost",
            "name": "Open ghost",
            "from_states": ["ghost"],
            "activate_states": ["settings"],
            "exit_states": [],
            "actions": [{"type": "click", "target": "nav"}],
        }

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        message = str(refused.value)
        assert "1 part(s) cannot load, 1 action(s) cannot run" in message
        assert "transition 'open_ghost': State 'ghost' not registered" in message
        assert "transition 'save_settings', action 1 of 1: no type" in message

    def test_from_dict_refuses_a_state_or_transition_it_cannot_build_naming_its_fields(
        self,
    ) -> None:
        data = _machine({"type": "click", "target": "nav"})
        data["states"]["settings"]["colour"] = "blue"
        del data["transitions"]["open_settings"]["exit_states"]

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        message = str(refused.value)
        assert "state 'settings': unexpected field(s) 'colour'" in message
        assert "transition 'open_settings': missing field(s) 'exit_states'" in message

    def test_from_dict_refuses_the_workflow_utils_export_naming_each_state_and_its_fields(
        self,
    ) -> None:
        """qontinui-workflow-utils buildExportConfig: records keyed by id, with no id field."""

        def state(name: str, element_id: str) -> dict[str, Any]:
            # src/state-machine/export.ts buildExportConfig's state record.
            return {
                "name": name,
                "description": "",
                "element_ids": [element_id],
                "render_ids": ["render-1"],
                "confidence": 0.9,
                "acceptance_criteria": [],
                "extra_metadata": {},
            }

        export = {
            "states": {"login": state("Login", "login-form"), "home": state("Home", "nav")},
            "transitions": {
                "do_login": {
                    "name": "Log in",
                    "from_states": ["login"],
                    "activate_states": ["home"],
                    "exit_states": ["login"],
                    "actions": [{"type": "click", "target": "submit-btn"}],
                    "path_cost": 1.0,
                    "stays_visible": False,
                    "extra_metadata": {},
                }
            },
            "config": {
                "name": "Shop",
                "description": "",
                "render_count": 12,
                "element_count": 40,
                "include_html_ids": False,
            },
        }

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(export, MockUIBridgeClient())

        message = str(refused.value)
        fields = (
            "unexpected field(s) 'acceptance_criteria', 'confidence', 'description', "
            "'extra_metadata', 'render_ids' and missing field(s) 'id'"
        )
        assert f"state 'login': {fields}" in message
        assert f"state 'home': {fields}" in message
        assert (
            "transition 'do_login': unexpected field(s) 'extra_metadata' and missing field(s) 'id'"
        ) in message

    @pytest.mark.parametrize(
        ("edit", "fault"),
        [
            pytest.param(
                lambda m: m["states"]["settings"].update(element_ids=None),
                "state 'settings': 'element_ids' is null, not a list",
                id="state-element_ids-null",
            ),
            pytest.param(
                lambda m: m["states"]["settings"].update(id=["settings"]),
                "state 'settings': 'id' is a list, not a string",
                id="state-id-a-list",
            ),
            pytest.param(
                lambda m: m["states"]["settings"].update(element_ids=[["panel"]]),
                "state 'settings': cannot register: unhashable type: 'list'",
                id="state-element-unhashable",
            ),
            pytest.param(
                lambda m: m["transitions"]["open_settings"].update(from_states=None),
                "transition 'open_settings': 'from_states' is null, not a list",
                id="transition-from_states-null",
            ),
            pytest.param(
                lambda m: m["transitions"]["open_settings"].update(id=["open_settings"]),
                "transition 'open_settings': 'id' is a list, not a string",
                id="transition-id-a-list",
            ),
        ],
    )
    def test_from_dict_names_a_stored_field_of_the_wrong_type(
        self, edit: Callable[[dict[str, Any]], None], fault: str
    ) -> None:
        """A field registration reads is refused by name, not as a bare TypeError."""
        data = _machine({"type": "click", "target": "nav"})
        edit(data)

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        assert fault in str(refused.value)

    def test_from_dict_refuses_a_transition_into_a_state_that_could_not_register(self) -> None:
        """A state that fails to register leaves nothing half-registered behind."""
        data = _machine({"type": "click", "target": "nav"})
        data["states"]["settings"]["element_ids"] = [["panel"]]

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        assert "transition 'open_settings': State 'settings' not registered" in str(refused.value)

    def test_a_state_the_multistate_manager_refuses_is_not_stored(self) -> None:
        """The manager's refusal comes before the runtime stores the state."""
        runtime = UIBridgeRuntime(MockUIBridgeClient())
        refused = UIBridgeState(id="settings", name="Settings", element_ids=["panel"], group=["g"])  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="group is a list, not a string"):
            runtime.register_state(refused)

        assert "settings" not in runtime._ui_states
        assert "panel" not in runtime._element_to_states
        assert "settings" not in runtime.manager.states
        runtime.register_state(
            UIBridgeState(id="settings", name="Settings", element_ids=["panel"], group="g")
        )
        assert "settings" in runtime.manager.states

    def test_from_dict_refuses_a_transition_into_a_state_the_manager_refused(self) -> None:
        data = _machine({"type": "click", "target": "nav"})
        data["states"]["settings"]["group"] = ["g"]

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        assert "state 'settings': cannot register: group is a list, not a string" in str(
            refused.value
        )
        assert "transition 'open_settings': State 'settings' not registered" in str(refused.value)

    def test_from_dict_names_a_refused_group_and_a_repeated_state_id_in_one_load(self) -> None:
        """A refused state leaves nothing in the manager for a second record to collide with."""
        data = _machine({"type": "click", "target": "nav"})
        data["states"]["settings"]["group"] = ["g"]
        data["states"]["settings_again"] = {**data["states"]["settings"], "group": None}
        data["states"]["dashboard_again"] = dict(data["states"]["dashboard"])

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        message = str(refused.value)
        assert "state 'settings': cannot register: group is a list, not a string" in message
        assert "state 'dashboard_again': State 'dashboard' already registered" in message

    def test_a_transition_the_multistate_manager_refuses_is_not_stored(self) -> None:
        runtime = UIBridgeRuntime(MockUIBridgeClient())
        runtime.register_state(UIBridgeState(id="a", name="A", element_ids=["x"]))
        runtime.manager.add_transition(id="t", name="T", from_states=["a"], activate_states=["a"])
        transition = UIBridgeTransition(
            id="t", name="T", from_states=["a"], activate_states=["a"], exit_states=[], actions=[]
        )

        with pytest.raises(StateManagerError):
            runtime.register_transition(transition)

        assert "t" not in runtime._ui_transitions

    @pytest.mark.parametrize("name", ["states", "transitions"])
    @pytest.mark.parametrize("stored", [[], "x", 0], ids=["list", "string", "zero"])
    def test_from_dict_refuses_states_or_transitions_that_are_not_an_object(
        self, name: str, stored: Any
    ) -> None:
        data = _machine({"type": "click", "target": "nav"})
        data[name] = stored

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        fault = f"{name} must be an object keyed by id, got {type(stored).__name__}"
        assert fault in str(refused.value)

    def test_from_dict_reads_null_transitions_as_empty(self) -> None:
        data = _machine({"type": "click", "target": "nav"})
        data["transitions"] = None

        runtime = UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        assert set(runtime._ui_states) == {"dashboard", "settings"}
        assert runtime._ui_transitions == {}

    def test_from_dict_names_a_config_fault_with_every_other_fault_in_one_load(self) -> None:
        data = _machine({"type": "wait"}, config={"max_retries": 3})
        data["states"]["settings"]["element_ids"] = None
        data["transitions"]["open_ghost"] = {
            "id": "open_ghost",
            "name": "Open ghost",
            "from_states": ["ghost"],
            "activate_states": [],
            "exit_states": [],
        }

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        message = str(refused.value)
        assert "4 part(s) cannot load, 1 action(s) cannot run" in message
        assert "config has unknown key(s) 'max_retries'" in message
        assert "state 'settings': 'element_ids' is null, not a list" in message
        assert "transition 'open_settings': State 'settings' not registered" in message
        assert "transition 'open_ghost': State 'ghost' not registered" in message
        assert "transition 'open_settings', action 1 of 1: 'wait' needs delay_ms" in message

    def test_from_dict_names_a_registration_fault_and_an_action_fault_of_one_transition(
        self,
    ) -> None:
        data = _machine({"type": "navigate"})
        data["transitions"]["open_settings"]["from_states"] = ["ghost"]

        with pytest.raises(ValueError) as refused:
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        message = str(refused.value)
        assert "1 part(s) cannot load, 1 action(s) cannot run" in message
        assert "transition 'open_settings': State 'ghost' not registered" in message
        assert "transition 'open_settings', action 1 of 1: 'navigate' needs url" in message

    @pytest.mark.parametrize("config", [[], 0, "", False], ids=["list", "zero", "string", "false"])
    def test_from_dict_refuses_a_falsy_non_object_config(self, config: Any) -> None:
        data = _machine({"type": "click", "target": "nav"}, config=config)

        with pytest.raises(
            ValueError, match=f"config must be an object, got {type(config).__name__}"
        ):
            UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

    @pytest.mark.parametrize("absent", [True, False], ids=["missing", "null"])
    def test_from_dict_reads_a_missing_or_null_config_as_empty(self, absent: bool) -> None:
        data = _machine({"type": "click", "target": "nav"})
        if absent:
            del data["config"]
        else:
            data["config"] = None

        runtime = UIBridgeRuntime.from_dict(data, MockUIBridgeClient())

        assert runtime.config == UIBridgeRuntimeConfig()

    def test_register_transition_does_not_check_actions(self) -> None:
        """The runner's pathfind registers stored actions it never runs."""
        client = MockUIBridgeClient()
        runtime = UIBridgeRuntime(client, UIBridgeRuntimeConfig(state_activation_delay_ms=0))
        runtime.register_state(UIBridgeState(id="dashboard", name="Dashboard", element_ids=["nav"]))
        runtime.register_state(UIBridgeState(id="settings", name="Settings", element_ids=["panel"]))
        spec_compiled = {
            "target": {"role": "tab", "id": "tab-debug-22"},
            "action": "click",
            "params": {},
            "waitAfter": 100,
        }

        runtime.register_transition(
            UIBridgeTransition(
                id="open_settings",
                name="Open settings",
                from_states=["dashboard"],
                activate_states=["settings"],
                exit_states=[],
                actions=[spec_compiled],
            )
        )
        result = runtime.execute_transition("open_settings")

        assert "open_settings" in runtime._ui_transitions
        assert result.success is False
        assert result.error == "action 1 of 1 failed: no type"
        assert client.calls == []


# Every return shape the result contract reads, with the failure it reports
# (None: the action passes). A verb raises on failure; a return fails only when it
# is False, carries a success that is explicitly False, or carries a truthy error
# while its success is not True.
RESULT_SHAPES = [
    pytest.param(False, "execute_action returned False", id="False"),
    pytest.param(
        {"success": False}, "execute_action answered success: false", id="mapping-success-false"
    ),
    pytest.param(
        SimpleNamespace(success=False),
        "execute_action answered success: false",
        id="attribute-success-false",
    ),
    pytest.param(
        {"error": "save is disabled"},
        "execute_action answered error: save is disabled",
        id="mapping-error-without-success",
    ),
    pytest.param(
        {"success": None, "error": "save is disabled"},
        "execute_action answered error: save is disabled",
        id="mapping-error-with-success-null",
    ),
    pytest.param(
        SimpleNamespace(error="save is disabled"),
        "execute_action answered error: save is disabled",
        id="attribute-error-without-success",
    ),
    pytest.param(None, None, id="None"),
    pytest.param({}, None, id="empty-mapping"),
    pytest.param({"success": None}, None, id="mapping-success-null"),
    pytest.param({"success": True, "error": "x"}, None, id="mapping-success-true-with-error"),
    pytest.param(SimpleNamespace(success=True), None, id="attribute-success-true"),
    pytest.param({"elementId": "save", "durationMs": 12}, None, id="mapping-without-success"),
]


class TestActionResults:
    """A verb raises on failure; a return fails the action only as the result contract says."""

    def test_a_plain_dict_result_is_read_by_its_success_key(self) -> None:
        """{"success": true} passes; {"success": false} fails and stops the transition."""
        passing = MockUIBridgeClient()
        runtime = UIBridgeRuntime.from_dict(_machine({"type": "click", "target": "save"}), passing)
        assert runtime.execute_transition("open_settings").success is True

        failing = MockUIBridgeClient()
        failing.result = {"success": False, "error": "element 'save' is disabled"}
        first = {"type": "click", "target": "save"}
        second = {"type": "click", "target": "close"}
        runtime = UIBridgeRuntime.from_dict(_machine(first, second), failing)

        result = runtime.execute_transition("open_settings")

        assert result.success is False
        assert "element 'save' is disabled" in result.error
        assert failing.calls == [("execute_action", "save", "click", {}, WAIT)]
        assert result.action_results == [
            {
                "action": first,
                "call": {
                    "client_verb": "execute_action",
                    "args": ["save", "click", {}],
                    "kwargs": WAIT,
                },
                "success": False,
                "error": "execute_action answered success: false: element 'save' is disabled",
            }
        ]

    @pytest.mark.parametrize(("answer", "failure"), RESULT_SHAPES)
    def test_a_return_fails_the_action_only_as_the_result_contract_says(
        self, answer: Any, failure: str | None
    ) -> None:
        client = MockUIBridgeClient()
        client.result = answer
        actions = ({"type": "click", "target": "save"}, {"type": "click", "target": "close"})
        runtime = UIBridgeRuntime.from_dict(_machine(*actions), client)

        result = runtime.execute_transition("open_settings")

        if failure is None:
            assert result.success is True, result.error
            assert len(client.calls) == 2
        else:
            assert result.success is False
            assert result.error == f"action 1 of 2 failed: {failure}"
            assert len(client.calls) == 1

    def test_a_raising_verb_fails_the_action_with_its_message_in_action_results(self) -> None:
        class RaisingClient(MockUIBridgeClient):
            def execute_action(
                self, element_id: str, action: str, params: dict[str, Any], **kwargs: Any
            ) -> Any:
                raise RuntimeError("UI Bridge API error: element 'save' is not visible")

        action = {"type": "click", "target": "save"}
        runtime = UIBridgeRuntime.from_dict(_machine(action), RaisingClient())

        result = runtime.execute_transition("open_settings")

        assert result.success is False
        assert result.error == (
            "action 1 of 1 failed: UI Bridge API error: element 'save' is not visible"
        )
        assert result.action_results == [
            {
                "action": action,
                "call": {
                    "client_verb": "execute_action",
                    "args": ["save", "click", {}],
                    "kwargs": WAIT,
                },
                "success": False,
                "error": "UI Bridge API error: element 'save' is not visible",
            }
        ]

    def test_action_results_record_and_the_debug_log_names_the_call_each_action_sent(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A failed drag shows the verb and the targetOffset actually sent."""
        _record_sleeps(monkeypatch)

        class DragFailsClient(MockUIBridgeClient):
            def execute_action(
                self, element_id: str, action: str, params: dict[str, Any], **kwargs: Any
            ) -> Any:
                super().execute_action(element_id, action, params, **kwargs)
                if action == "drag":
                    raise RuntimeError("drop target 'done' is not visible")
                return self.result

        client = DragFailsClient()
        drag_params = {"target": {"elementId": "done"}, "targetOffset": {"x": 4, "y": 9}}
        actions = (
            {"type": "navigate", "url": "/board"},
            {"type": "wait", "delay_ms": 50},
            {"type": "focus", "target": "card"},
            {
                "type": "drag",
                "target": "card",
                "drag_target": "done",
                "drag_target_position": '{"x": 4, "y": 9}',
            },
        )
        config = {"state_activation_delay_ms": 0, "log_level": "DEBUG"}
        runtime = UIBridgeRuntime.from_dict(_machine(*actions, config=config), client)
        caplog.set_level(logging.DEBUG, logger=ui_bridge_runtime.__name__)

        result = runtime.execute_transition("open_settings")

        assert result.success is False
        assert client.calls == [
            ("page_navigate", "/board"),
            ("execute_action", "card", "focus", {}, NO_WAIT),
            ("execute_action", "card", "drag", drag_params, NO_WAIT),
        ]
        sent = [
            {"client_verb": "page_navigate", "args": ["/board"], "kwargs": {}},
            {"sleep_ms": 50},
            {"client_verb": "execute_action", "args": ["card", "focus", {}], "kwargs": NO_WAIT},
            {
                "client_verb": "execute_action",
                "args": ["card", "drag", drag_params],
                "kwargs": NO_WAIT,
            },
        ]
        assert [entry["call"] for entry in result.action_results] == sent
        assert [entry["success"] for entry in result.action_results] == [True, True, True, False]
        logged = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
        for position, call in enumerate(sent, start=1):
            line = f"Transition 'open_settings', action {position} of 4: {call}"
            assert line in logged

    def test_the_recorded_call_is_what_was_sent_when_the_client_mutates_its_params(
        self,
    ) -> None:
        class MutatingClient(MockUIBridgeClient):
            def execute_action(
                self, element_id: str, action: str, params: dict[str, Any], **kwargs: Any
            ) -> Any:
                params["text"] = "rewritten"
                params["injected"] = {"by": "client"}
                return self.result

        client = MutatingClient()
        action = {"type": "type", "target": "email", "text": "a@b.c"}
        runtime = UIBridgeRuntime.from_dict(_machine(action), client)

        result = runtime.execute_transition("open_settings")

        assert result.success is True
        assert result.action_results[0]["call"] == {
            "client_verb": "execute_action",
            "args": ["email", "type", {"text": "a@b.c"}],
            "kwargs": WAIT,
        }

    def test_an_action_it_cannot_translate_records_no_call(self) -> None:
        client = MockUIBridgeClient()
        runtime = UIBridgeRuntime(client, UIBridgeRuntimeConfig(state_activation_delay_ms=0))
        runtime.register_state(UIBridgeState(id="dashboard", name="Dashboard", element_ids=["nav"]))
        runtime.register_transition(
            UIBridgeTransition(
                id="t",
                name="t",
                from_states=["dashboard"],
                activate_states=[],
                exit_states=[],
                actions=[{"target": "save"}],
            )
        )

        result = runtime.execute_transition("t")

        assert result.action_results == [
            {"action": {"target": "save"}, "call": None, "success": False, "error": "no type"}
        ]

    def test_navigate_fails_on_a_client_with_no_page_navigate(self) -> None:
        """A missing verb is a failure at run, and a refusal at load."""
        client = ClickAndTypeOnlyClient()
        navigate = {"type": "navigate", "url": "/settings"}
        runtime = UIBridgeRuntime(client, UIBridgeRuntimeConfig(state_activation_delay_ms=0))
        runtime.register_state(UIBridgeState(id="dashboard", name="Dashboard", element_ids=["nav"]))
        runtime.register_state(UIBridgeState(id="settings", name="Settings", element_ids=["panel"]))
        runtime.register_transition(
            UIBridgeTransition(
                id="open_settings",
                name="Open settings",
                from_states=["dashboard"],
                activate_states=["settings"],
                exit_states=[],
                actions=[navigate],
            )
        )

        result = runtime.execute_transition("open_settings")

        assert result.success is False
        assert "needs the client verb page_navigate" in result.error
        with pytest.raises(ValueError, match="needs the client verb page_navigate"):
            UIBridgeRuntime.from_dict(_machine(navigate), client)


class TestStateDiscovery:
    """Tests for UIBridgeStateDiscovery."""

    def test_process_single_render(self) -> None:
        """Test processing a single render."""
        discovery = UIBridgeStateDiscovery()

        # Registry ID lives on the node-level "id" field (bridge registry is
        # the source of truth). The legacy data-ui-id attribute was removed.
        render = {
            "id": "render_1",
            "type": "dom_snapshot",
            "snapshot": {
                "root": {
                    "id": "nav-menu",
                    "attributes": {},
                    "children": [
                        {"attributes": {"data-testid": "sidebar"}},
                    ],
                },
            },
        }

        elements = discovery.process_render(render)

        assert "ui:nav-menu" in elements
        assert "testid:sidebar" in elements

    def test_discover_states_from_renders(self) -> None:
        """Test state discovery from multiple renders."""
        config = StateDiscoveryConfig(
            min_element_occurrences=1,
            cooccurrence_threshold=0.9,
        )
        discovery = UIBridgeStateDiscovery(config)

        # Create renders where elements co-occur
        for i in range(3):
            discovery.process_render(
                {
                    "id": f"render_{i}",
                    "elements": [
                        {"id": "nav"},
                        {"id": "sidebar"},
                    ],
                }
            )

        states = discovery.discover_states()

        # Should find at least one state grouping nav and sidebar
        assert len(states) >= 1


class TestTransitionDetector:
    """Tests for TransitionDetector."""

    def test_record_action(self) -> None:
        """Test recording an action with state change."""
        # Two observations required so the first is unconfirmed and the
        # second confirms the pattern.
        config = TransitionDetectorConfig(min_observation_count=2)
        detector = TransitionDetector(config)

        # Record an action
        transition = detector.record_action(
            action={"type": "click", "elementId": "settings-btn"},
            before_states=["dashboard"],
            after_states=["dashboard", "settings_panel"],
        )

        # First observation won't create confirmed transition
        assert transition is None

        # Second observation confirms the pattern
        transition = detector.record_action(
            action={"type": "click", "elementId": "settings-btn"},
            before_states=["dashboard"],
            after_states=["dashboard", "settings_panel"],
        )

        assert transition is not None
        assert "settings_panel" in transition.activate_states

    def test_get_transitions_from_state(self) -> None:
        """Test getting transitions available from a state."""
        config = TransitionDetectorConfig(min_observation_count=1)
        detector = TransitionDetector(config)

        # Record multiple observations to confirm transition
        for _ in range(3):
            detector.record_action(
                action={"type": "click", "elementId": "btn"},
                before_states=["state_a"],
                after_states=["state_a", "state_b"],
            )

        transitions = detector.get_transitions_from_state("state_a")

        assert len(transitions) >= 1


class TestGenerateStateId:
    """Tests for state ID generation."""

    def test_deterministic_id(self) -> None:
        """Test that same elements produce same ID."""
        elements1 = ["elem_a", "elem_b", "elem_c"]
        elements2 = ["elem_c", "elem_a", "elem_b"]  # Different order

        id1 = generate_state_id(elements1)
        id2 = generate_state_id(elements2)

        assert id1 == id2  # Order shouldn't matter

    def test_different_elements_different_id(self) -> None:
        """Test that different elements produce different IDs."""
        id1 = generate_state_id(["a", "b"])
        id2 = generate_state_id(["a", "c"])

        assert id1 != id2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
