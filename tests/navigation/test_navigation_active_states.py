"""The active-state set as navigation runs transitions."""

from typing import Any

import pytest

from qontinui import navigation_api, registry


@pytest.fixture(autouse=True)
def _reset_navigation():
    navigation_api.reset_for_tests()
    registry.clear_workflows()
    yield
    navigation_api.reset_for_tests()
    registry.clear_workflows()


class _Workflows:
    """Workflow executor that records each run; the ones in `failing` fail."""

    def __init__(self, failing: set[str] | None = None) -> None:
        self.failing = failing or set()
        self.ran: list[str] = []

    def execute_workflow(
        self, workflow_id: str, context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.ran.append(workflow_id)
        return {"success": workflow_id not in self.failing}


def _transition(
    name: str, source: str | None, target: str, **extra: Any
) -> dict[str, Any]:
    transition = {
        "id": name,
        "toState": target,
        "inlineWorkflows": [{"id": name, "actions": [{"type": "WAIT"}]}],
        **extra,
    }
    if source is None:
        transition["type"] = "IncomingTransition"
    else:
        transition["fromState"] = source
    return transition


def _load(
    states: list[str],
    transitions: list[dict[str, Any]],
    initial: tuple[str, ...],
    workflows: _Workflows,
) -> None:
    navigation_api.load_configuration(
        {
            "states": [
                {"id": name, "name": name, "isInitial": name in initial}
                for name in states
            ],
            "transitions": transitions,
        }
    )
    navigation_api.set_workflow_executor(workflows)


def _active() -> set[str]:
    return set(navigation_api.get_active_states())


def _planner_active() -> set[str]:
    """The same set as MultiState holds it, by state name."""
    manager = navigation_api._navigator.multistate_adapter.manager
    return {state.name for state in manager.active_states}


def test_transition_that_leaves_its_source_deactivates_it():
    _load(["A", "B"], [_transition("a-b", "A", "B")], ("A",), _Workflows())

    assert navigation_api.open_state("B")

    assert _active() == {"B"}
    assert _planner_active() == {"B"}


@pytest.mark.parametrize("stays_visible", [True, "true"], ids=["bool", "string"])
def test_transition_whose_source_stays_visible_keeps_it(stays_visible: Any):
    _load(
        ["A", "B"],
        [_transition("a-b", "A", "B", staysVisible=stays_visible)],
        ("A",),
        _Workflows(),
    )

    assert navigation_api.open_state("B")

    assert _active() == {"A", "B"}
    assert _planner_active() == {"A", "B"}


def test_planned_path_returns_to_a_source_it_left():
    workflows = _Workflows()
    _load(
        ["A", "B", "C"],
        [
            _transition("a-b", "A", "B"),
            _transition("b-a", "B", "A"),
            _transition("a-c", "A", "C"),
        ],
        ("A",),
        workflows,
    )

    assert navigation_api.open_states(["B", "C"])

    assert _active() == {"C"}
    assert "b-a" in workflows.ran


def test_navigating_to_an_active_state_succeeds():
    workflows = _Workflows()
    _load(["A", "B"], [_transition("a-b", "A", "B")], ("A",), workflows)

    assert navigation_api.open_state("A")

    assert workflows.ran == []
    assert _active() == {"A"}


def test_partly_active_target_set_succeeds():
    _load(["A", "B"], [_transition("a-b", "A", "B")], ("A",), _Workflows())

    assert navigation_api.open_states(["A", "B"])

    assert _active() == {"B"}


def test_failed_transition_keeps_previously_active_states():
    workflows = _Workflows(failing={"verify-b"})
    _load(
        ["A", "Y", "B"],
        [
            _transition("a-b", "A", "B", activateStates=["Y"]),
            _transition("verify-b", None, "B"),
        ],
        ("A", "Y"),
        workflows,
    )

    assert not navigation_api.open_state("B")

    assert "verify-b" in workflows.ran
    assert _active() == {"A", "Y"}
    assert _planner_active() == {"A", "Y"}


def test_recovery_that_reaches_every_target_stops_and_succeeds():
    class _MovesToX(_Workflows):
        def execute_workflow(
            self, workflow_id: str, context: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            if workflow_id == "b-c":
                # The screen went to X instead, so recovery has a different route
                memory = navigation_api._state_memory
                service = navigation_api._state_service
                memory.remove_active_state(service.get_state_by_name("B").id)
                memory.add_active_state(service.get_state_by_name("X").id)
            return super().execute_workflow(workflow_id, context)

    workflows = _MovesToX(failing={"b-c"})
    _load(
        ["S", "B", "X", "C", "D"],
        [
            _transition(name, source, target, staysVisible=True)
            for name, source, target in [
                ("s-b", "S", "B"),
                ("b-c", "B", "C"),
                ("s-x", "S", "X"),
                ("x-c", "X", "C"),
                ("c-d", "C", "D"),
            ]
        ],
        ("S",),
        workflows,
    )

    assert navigation_api.open_states(["B", "C", "D"])

    assert workflows.ran == ["s-b", "b-c", "x-c", "c-d"]


class _LosesB(_Workflows):
    """The screen leaves B when the transition out of it fails."""

    def execute_workflow(
        self, workflow_id: str, context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if workflow_id == "b-c":
            memory = navigation_api._state_memory
            service = navigation_api._state_service
            memory.remove_active_state(service.get_state_by_name("B").id)
        return super().execute_workflow(workflow_id, context)


@pytest.mark.parametrize(
    "other_route, reached, ran",
    [
        ([("s-x", "S", "X"), ("x-c", "X", "C")], True, ["s-b", "b-c", "s-x", "x-c"]),
        ([], False, ["s-b", "b-c"]),
    ],
    ids=["takes-the-other-route", "no-other-route"],
)
def test_recovery_never_reruns_a_failed_transition(
    other_route: list[tuple[str, str, str]], reached: bool, ran: list[str]
):
    # The cheapest route from S is still s-b then b-c, with b-c not first
    workflows = _LosesB(failing={"b-c"})
    _load(
        ["S", "B", "X", "C"],
        [
            _transition(name, source, target, staysVisible=True)
            for name, source, target in [
                ("s-b", "S", "B"),
                ("b-c", "B", "C"),
                *other_route,
            ]
        ],
        ("S",),
        workflows,
    )

    assert navigation_api.open_state("C") is reached

    assert workflows.ran == ran


def test_state_both_activated_and_deactivated_stays_active_as_planned():
    workflows = _Workflows()
    _load(
        ["A", "B", "C"],
        [
            _transition("a-b", "A", "B", deactivateStates=["B"]),
            _transition("b-c", "B", "C"),
        ],
        ("A",),
        workflows,
    )

    assert navigation_api.open_state("C")

    assert workflows.ran == ["a-b", "b-c"]
    assert _active() == {"C"}


def _id(state_name: str) -> int:
    return navigation_api._state_service.get_state_by_name(state_name).id


def test_recovery_credits_a_target_that_is_active_after_the_failure():
    class _ShowsB(_Workflows):
        """The transition to B reports failure although the screen shows B."""

        def execute_workflow(
            self, workflow_id: str, context: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            if workflow_id == "s-b":
                navigation_api._state_memory.add_active_state(_id("B"))
            return super().execute_workflow(workflow_id, context)

    workflows = _ShowsB(failing={"s-b"})
    _load(
        ["S", "B", "C"],
        [
            _transition("s-b", "S", "B", staysVisible=True),
            _transition("s-c", "S", "C", staysVisible=True),
        ],
        ("S",),
        workflows,
    )

    assert navigation_api.open_states(["B", "C"])

    assert workflows.ran == ["s-b", "s-c"]


def test_recovery_credits_an_active_target_after_the_last_attempt():
    routes = ["s-t-1", "s-t-2", "s-t-3", "s-t-4"]

    class _ShowsTOnLastRoute(_Workflows):
        """The last route reports failure although the screen shows T."""

        def execute_workflow(
            self, workflow_id: str, context: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            # self.ran does not yet include this run
            if len(self.ran) == len(routes) - 1:
                navigation_api._state_memory.add_active_state(_id("T"))
            return super().execute_workflow(workflow_id, context)

    workflows = _ShowsTOnLastRoute(failing=set(routes))
    _load(
        ["S", "T"],
        [_transition(name, "S", "T", staysVisible=True) for name in routes],
        ("S",),
        workflows,
    )

    # The fourth failure is past the recovery attempt cap, but needs no recovery
    assert navigation_api.open_state("T")

    assert sorted(workflows.ran) == routes


def test_unknown_target_beside_an_active_one_is_not_reachable():
    _load(["A", "B"], [_transition("a-b", "A", "B")], ("A",), _Workflows())
    navigator = navigation_api._navigator

    assert not navigator.can_reach_states([_id("A"), 999])


def test_active_state_is_reachable_without_any_transition():
    _load(["A", "B"], [], ("A",), _Workflows())

    assert navigation_api.open_state("A")
    assert not navigation_api.open_state("B")


def test_plan_without_execution_reports_nothing_reached():
    workflows = _Workflows()
    _load(["A", "B"], [_transition("a-b", "A", "B")], ("A",), workflows)
    navigator = navigation_api._navigator

    context = navigator.navigate_to_states([_id("A"), _id("B")], execute=False)

    assert context.targets_reached == set()
    assert navigator.get_navigation_statistics()["successful"] == 0
    assert workflows.ran == []
