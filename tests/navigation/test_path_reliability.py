"""How often transitions succeed, and what that does to the choice of a path."""

import itertools
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

# Add src to path for direct import
src_path = Path(__file__).parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

from qontinui import navigation_api, registry  # noqa: E402
from qontinui.json_executor.navigation_setup import (  # noqa: E402
    TransitionWorkflowExecutor,
)
from qontinui.model.state.state import State  # noqa: E402
from qontinui.model.state.state_service import StateService  # noqa: E402
from qontinui.model.transition.enhanced_joint_table import (  # noqa: E402
    StateTransitionsJointTable,
)
from qontinui.model.transition.enhanced_state_transition import (  # noqa: E402
    CodeStateTransition,
    TaskSequenceStateTransition,
)
from qontinui.multistate_integration.enhanced_transition_executor import (  # noqa: E402
    EnhancedTransitionExecutor,
)
from qontinui.navigation.hybrid_path_finder import (  # noqa: E402
    HybridPathFinder,
    PathStrategy,
)
from qontinui.navigation.path_reliability import (  # noqa: E402
    TransitionReliability,
    get_transition_reliability,
    set_transition_reliability,
)
from qontinui.navigation.transition_executor import TransitionExecutor  # noqa: E402
from qontinui.state_management.enhanced_active_state_set import (  # noqa: E402
    EnhancedActiveStateSet,
)

MENU, SETTINGS = 1, 2


def _two_ways():
    """Two transitions from the menu to the settings, a cheap one and a dear one.

    The settings do not confirm the arrival, if a test makes `arrives` False.
    """
    table = StateTransitionsJointTable()
    arrives = [True]
    cheap, dear = (
        CodeStateTransition(
            name=name, from_states={MENU}, activate={SETTINGS}, exit={MENU}, path_cost=cost
        )
        for name, cost in (("cheap", 1), ("dear", 3))
    )
    table.add_transition(cheap, MENU)
    table.add_transition(dear, MENU)
    table.add_incoming_transition(
        CodeStateTransition(name="arrive", action=lambda: arrives[0]), SETTINGS
    )
    active = EnhancedActiveStateSet()
    active.add_state(MENU)
    executor = TransitionExecutor(joint_table=table, active_states=active)
    return table, executor, arrives, cheap, dear


def _outcomes(transition):
    return transition.times_successful, transition.times_failed


def test_a_failed_arrival_counts_as_a_failure(clock):
    _table, executor, arrives, cheap, _dear = _two_ways()
    arrives[0] = False

    assert executor.execute_transition(cheap).successful is False

    assert _outcomes(cheap) == (0, 1)
    assert cheap.get_success_rate() == 0.5


@pytest.fixture
def clock(monkeypatch):
    """The seconds on the clock that failures are forgotten by, as the only item."""
    seconds = [1000.0]
    time = SimpleNamespace(monotonic=lambda: seconds[0])
    for module in (
        "model.transition.enhanced_state_transition",
        "model.transition.state_transitions",
        "multistate_integration.multistate_adapter",
        "navigation.hybrid_path_finder",
    ):
        monkeypatch.setattr(f"qontinui.{module}.time", time)
    return seconds


@pytest.mark.parametrize(
    "strategy", [PathStrategy.OPTIMAL, PathStrategy.ALL_PATHS, PathStrategy.MOST_RELIABLE]
)
def test_the_first_of_equal_routes_is_taken_while_time_passes(monkeypatch, strategy):
    table = StateTransitionsJointTable()
    for name in ("first", "second"):
        transition = CodeStateTransition(name=name, activate={SETTINGS}, times_failed=1)
        transition._failed_at = 0.0
        table.add_transition(transition, MENU)
    monkeypatch.setattr("time.monotonic", itertools.count(1).__next__)

    path = HybridPathFinder(table).find_path_to_states({MENU}, {SETTINGS}, strategy)

    assert _names(path) == ["first"]


def test_failures_given_at_the_start_count_from_then(clock):
    assert CodeStateTransition(times_failed=1).get_success_rate() == 0.5


def test_failures_are_forgotten_the_slower_the_more_there_are(clock):
    once, often, mostly_good = (CodeStateTransition() for _ in range(3))
    once.record_failure()
    for _ in range(4):
        often.record_failure()
    for _ in range(8):
        mostly_good.record_success()
    mostly_good.record_failure()

    def rates():
        return [one.get_success_rate() for one in (once, often, mostly_good)]

    assert rates() == pytest.approx([0.5, 0.2, 0.9])
    clock[0] += 60
    assert rates() == pytest.approx([0.75, 1 - 0.8 * 0.5**0.25, 0.95])
    clock[0] += 24 * 3600
    assert rates() == pytest.approx([1, 1, 1])


def test_an_arrival_counts_once():
    _table, executor, _arrives, cheap, _dear = _two_ways()

    assert executor.execute_transition(cheap).successful is True

    assert _outcomes(cheap) == (1, 0)


@pytest.mark.parametrize(
    "strategy", [PathStrategy.OPTIMAL, PathStrategy.ALL_PATHS, PathStrategy.MOST_RELIABLE]
)
def test_a_route_is_not_taken_from_the_cache_after_a_failure(strategy, clock):
    table, executor, arrives, cheap, dear = _two_ways()
    finder = HybridPathFinder(table, strategy=strategy)

    def route():
        return finder.find_path_to_states({MENU}, {SETTINGS})

    first = route()
    assert first.transitions == [cheap]
    assert route() is first

    arrives[0] = False
    executor.execute_transition(cheap)

    assert route().transitions == [dear]
    clock[0] += 24 * 3600
    assert route().transitions == [cheap]


def test_the_cheapest_path_is_found_before_one_that_is_listed_earlier():
    table = StateTransitionsJointTable()

    def add(name, source, target, cost):
        table.add_transition(
            CodeStateTransition(name=name, activate={target}, path_cost=cost), source
        )

    add("direct", 1, 4, 20)
    add("dear", 1, 2, 9)
    add("cheap", 1, 3, 1)
    add("from the dear one", 2, 4, 1)
    add("from the cheap one", 3, 4, 1)

    path = HybridPathFinder(table).find_path_to_states({1}, {4})

    assert [one.name for one in path.transitions] == ["cheap", "from the cheap one"]


def _two_step_routes(*routes, direct_cost=None):
    """A table with a way from state 1 to state 4 over each (state, cost) of routes."""
    table = StateTransitionsJointTable()

    def add(source, target, cost):
        name = f"{source}-{target}"
        transition = CodeStateTransition(name=name, activate={target}, path_cost=cost)
        table.add_transition(transition, source)

    if direct_cost is not None:
        add(1, 4, direct_cost)
    for over, cost in routes:
        add(1, over, cost)
        add(over, 4, 1)
    return table


def _names(path):
    return [transition.name for transition in path.transitions]


def test_a_path_of_another_strategy_is_not_taken_from_the_cache():
    finder = HybridPathFinder(_two_step_routes((2, 1), direct_cost=20))

    def route(strategy):
        return _names(finder.find_path_to_states({1}, {4}, strategy))

    assert route(PathStrategy.SHORTEST) == ["1-4"]
    assert route(PathStrategy.ALL_PATHS) == ["1-2", "2-4"]
    assert route(PathStrategy.SHORTEST) == ["1-4"]


@pytest.fixture
def scored_states(monkeypatch):
    """States 1 to 4, of which state 2 is dear to pass through."""
    # Only the choice of the route is looked at, not the score of the result
    monkeypatch.setattr(HybridPathFinder, "_calculate_path_score", lambda *_: None)
    service = StateService()
    for number in range(1, 5):
        one = State(name=f"S{number}", id=number)
        one.path_score = 10 if number == 2 else 1
        service.add_state(one)
    return service


@pytest.mark.parametrize("strategy", [PathStrategy.OPTIMAL, PathStrategy.MOST_RELIABLE])
def test_a_dear_state_on_the_way_is_avoided(scored_states, strategy):
    finder = HybridPathFinder(_two_step_routes((2, 1), (3, 2)), scored_states)

    path = finder.find_path_to_states({1}, {4}, strategy)

    assert _names(path) == ["1-3", "3-4"]


def test_the_most_reliable_path_goes_through_a_dear_state(scored_states):
    table = _two_step_routes((2, 1), (3, 1))
    [_, over_the_cheap] = table.get_transitions_from(1)
    for _ in range(3):
        over_the_cheap.record_success()
    over_the_cheap.record_failure()
    finder = HybridPathFinder(table, scored_states)

    def route(strategy):
        return _names(finder.find_path_to_states({1}, {4}, strategy))

    assert route(PathStrategy.OPTIMAL) == ["1-3", "3-4"]
    assert route(PathStrategy.MOST_RELIABLE) == ["1-2", "2-4"]


class _Workflows:
    """Workflow executor; the workflows in `results` give that result."""

    def __init__(self):
        self.ran = []
        self.results = {}

    def execute_workflow(self, workflow_id, _context=None):
        self.ran.append(workflow_id)
        result = self.results.get(workflow_id, {"success": True})
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def workflows():
    """A loaded configuration with a short and a long way from Menu to Settings."""

    def transition(name, **extra):
        return {
            "id": name,
            "inlineWorkflows": [{"id": name, "actions": [{"type": "WAIT"}]}],
            **extra,
        }

    navigation_api.reset_for_tests()
    registry.clear_workflows()
    navigation_api.load_configuration(
        {
            "states": [
                {"id": name, "name": name, "isInitial": name == "Menu"}
                for name in ("Menu", "Help", "Settings")
            ],
            "transitions": [
                transition("direct", fromState="Menu", toState="Settings"),
                transition("to-help", fromState="Menu", toState="Help"),
                transition("from-help", fromState="Help", toState="Settings"),
                transition("arrive", toState="Settings", type="IncomingTransition"),
            ],
        }
    )
    executor = _Workflows()
    navigation_api.set_workflow_executor(executor)
    yield executor
    navigation_api.reset_for_tests()
    registry.clear_workflows()


def _open_settings_from_menu(workflows):
    navigation_api.reset_to_initial_state()
    workflows.ran.clear()
    opened = navigation_api.open_state("Settings")
    return opened, workflows.ran.copy()


def _loaded_outcomes():
    states = navigation_api._state_service.get_all_states()
    found = [one for state in states for one in state.transitions]
    return {one.workflow_ids[0]: _outcomes(one) for one in found if _outcomes(one) != (0, 0)}


def test_navigation_takes_another_path_after_a_transition_failed(workflows):
    assert _open_settings_from_menu(workflows) == (True, ["direct", "arrive"])
    assert _loaded_outcomes() == {"direct": (1, 0)}

    workflows.results["direct"] = {"success": False}
    _open_settings_from_menu(workflows)
    assert _loaded_outcomes()["direct"] == (1, 1)
    workflows.results.clear()

    assert _open_settings_from_menu(workflows) == (
        True,
        ["to-help", "from-help", "arrive"],
    )


def test_navigation_comes_back_to_a_path_that_failed(workflows, clock):
    around = ["to-help", "from-help", "arrive"]
    workflows.results["direct"] = {"success": False}
    assert _open_settings_from_menu(workflows) == (True, ["direct", *around])

    for _ in range(3):
        assert _open_settings_from_menu(workflows) == (True, around)

    clock[0] += 300
    assert _open_settings_from_menu(workflows) == (True, ["direct", *around])
    # The second failure is remembered longer
    clock[0] += 300
    assert _open_settings_from_menu(workflows) == (True, around)
    clock[0] += 300
    workflows.results.clear()
    assert _open_settings_from_menu(workflows) == (True, ["direct", "arrive"])


@pytest.mark.parametrize("arrival", [{"success": False}, RuntimeError("no screen")])
def test_navigation_counts_a_failed_arrival_once_for_each_transition(workflows, arrival):
    workflows.results["arrive"] = arrival

    assert _open_settings_from_menu(workflows)[0] is False

    assert _loaded_outcomes() == {"direct": (0, 1), "to-help": (1, 0), "from-help": (0, 1)}


def test_an_arrival_that_was_stopped_says_nothing_about_its_transition(workflows):
    workflows.results["arrive"] = {"success": False, "halted": True}

    assert _open_settings_from_menu(workflows)[0] is False

    assert _loaded_outcomes() == {"to-help": (1, 0)}


_FAILS = {"success": False}
_STOPPED = {"success": False, "halted": True}


@pytest.mark.parametrize(
    "first, second, failures",
    [
        (_FAILS, _STOPPED, 1),
        (_STOPPED, _FAILS, 1),
        (_STOPPED, RuntimeError("no screen"), 1),
        (_STOPPED, {"success": True}, 0),
        (_STOPPED, _STOPPED, 0),
    ],
)
def test_a_stop_does_not_hide_the_failure_of_another_arrival(first, second, failures):
    workflows = _Workflows()
    workflows.results = {"arrive-1": first, "arrive-2": second}
    states = {
        number: SimpleNamespace(
            name=f"S{number}",
            incoming_transitions=[SimpleNamespace(workflow_ids=[f"arrive-{number}"])],
        )
        for number in (1, 2)
    }
    memory = SimpleNamespace(
        active_states=set(), state_service=SimpleNamespace(get_state=states.get)
    )
    executor = EnhancedTransitionExecutor(memory, Mock(), workflows)
    transition = TaskSequenceStateTransition(workflow_ids=["open"], activate={1, 2})

    assert executor.execute_transition(transition) is False

    assert workflows.ran == ["open", "arrive-1", "arrive-2"]
    assert _outcomes(transition) == (0, failures)


def test_a_stopped_run_says_nothing_about_its_transition(workflows):
    workflows.results["direct"] = {"success": False, "halted": True}
    workflows.results["to-help"] = {"success": False, "halted": True}

    assert _open_settings_from_menu(workflows)[0] is False

    assert _loaded_outcomes() == {}


@pytest.mark.parametrize("reason", [None, TimeoutError("the time limit was reached")])
def test_a_transition_workflow_says_whether_the_run_was_stopped(reason):
    async def run_action(_action):
        return SimpleNamespace(success=False, error=RuntimeError("not clicked"))

    actions = SimpleNamespace(
        run_action=run_action, context=SimpleNamespace(halt_reason=lambda: reason)
    )

    result = TransitionWorkflowExecutor(actions).execute_workflow("open")

    assert result["halted"] is (reason is not None)


class TestTransitionReliability:
    """Tests for TransitionReliability class."""

    def test_initial_reliability(self):
        """Test reliability score for unknown transition."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            # Unknown transitions should return neutral score
            score = reliability.get_reliability("A", "B")
            assert score == 0.5  # Unknown returns neutral

    def test_record_success(self):
        """Test recording a successful transition."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            reliability.record_attempt("A", "B", success=True)
            score = reliability.get_reliability("A", "B")

            assert score == 1.0

    def test_record_failure(self):
        """Test recording a failed transition."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            reliability.record_attempt("A", "B", success=False)
            score = reliability.get_reliability("A", "B")

            assert score == 0.0

    def test_mixed_results(self):
        """Test reliability with mixed success/failure."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            # Record 3 successes and 1 failure
            reliability.record_attempt("A", "B", success=True)
            reliability.record_attempt("A", "B", success=True)
            reliability.record_attempt("A", "B", success=True)
            reliability.record_attempt("A", "B", success=False)

            score = reliability.get_reliability("A", "B", use_recency_weighting=False)

            # Without recency: 3/4 = 0.75
            assert 0.74 <= score <= 0.76

    def test_recency_weighting(self):
        """Test that recent results are weighted more heavily."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(
                persistence_path=f.name, recency_decay=0.9
            )

            # Record older successes, then a recent failure
            reliability.record_attempt("A", "B", success=True)
            reliability.record_attempt("A", "B", success=True)
            reliability.record_attempt("A", "B", success=True)
            reliability.record_attempt("A", "B", success=False)  # Most recent

            score_weighted = reliability.get_reliability(
                "A", "B", use_recency_weighting=True
            )
            score_unweighted = reliability.get_reliability(
                "A", "B", use_recency_weighting=False
            )

            # With recency weighting, recent failure should have more impact
            assert score_weighted < score_unweighted

    def test_cost_multiplier_reliable(self):
        """Test cost multiplier for reliable transition."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            # All successes
            for _ in range(10):
                reliability.record_attempt("A", "B", success=True)

            multiplier = reliability.get_cost_multiplier("A", "B")

            # Should be close to min_multiplier (1.0)
            assert multiplier <= 1.5

    def test_cost_multiplier_unreliable(self):
        """Test cost multiplier for unreliable transition."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            # All failures
            for _ in range(10):
                reliability.record_attempt("A", "B", success=False)

            multiplier = reliability.get_cost_multiplier("A", "B")

            # Should be at max_multiplier (10.0 by default)
            assert multiplier >= 9.0

    def test_custom_multiplier_range(self):
        """Test custom min/max multiplier range."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            # All failures
            for _ in range(10):
                reliability.record_attempt("A", "B", success=False)

            multiplier = reliability.get_cost_multiplier(
                "A", "B", min_multiplier=2.0, max_multiplier=5.0
            )

            # Should be at custom max
            assert 4.5 <= multiplier <= 5.0

    def test_get_failing_transitions(self):
        """Test getting list of failing transitions."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            # Create a transition that only fails (no successes, so is_failing=True)
            reliability.record_attempt("X", "Y", success=False)
            reliability.record_attempt("X", "Y", success=False)

            # Create a reliable transition (only successes)
            reliability.record_attempt("C", "D", success=True)
            reliability.record_attempt("C", "D", success=True)

            failing = reliability.get_failing_transitions(min_failures=2)

            assert len(failing) == 1
            assert failing[0].from_state == "X"
            assert failing[0].to_state == "Y"

    def test_record_duration(self):
        """Test recording transition duration."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            reliability.record_attempt("A", "B", success=True, duration_ms=100.0)
            reliability.record_attempt("A", "B", success=True, duration_ms=200.0)

            stats = reliability.get_stats("A", "B")
            assert stats is not None
            assert stats.avg_duration_ms == 150.0

    def test_record_failure_reason(self):
        """Test recording failure reason."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            reliability.record_attempt(
                "A", "B", success=False, failure_reason="Element not found"
            )

            stats = reliability.get_stats("A", "B")
            assert stats is not None
            assert stats.failures == 1

    def test_persistence(self):
        """Test that data persists across instances."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name

        # First instance
        reliability1 = TransitionReliability(persistence_path=path)
        reliability1.record_attempt("A", "B", success=True)
        reliability1.record_attempt("A", "B", success=False)
        reliability1.save()

        # Second instance
        reliability2 = TransitionReliability(persistence_path=path)
        score = reliability2.get_reliability("A", "B", use_recency_weighting=False)

        assert 0.4 <= score <= 0.6  # 1/2 = 0.5

    def test_clear_history(self):
        """Test clearing all reliability data."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            reliability.record_attempt("A", "B", success=True)
            reliability.record_attempt("C", "D", success=False)

            reliability.clear_history()

            # Should return neutral for unknown
            assert reliability.get_reliability("A", "B") == 0.5
            assert reliability.get_reliability("C", "D") == 0.5

    def test_multiple_transitions(self):
        """Test tracking multiple independent transitions."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            reliability = TransitionReliability(persistence_path=f.name)

            # A->B always succeeds
            for _ in range(5):
                reliability.record_attempt("A", "B", success=True)

            # B->C always fails
            for _ in range(5):
                reliability.record_attempt("B", "C", success=False)

            assert reliability.get_reliability("A", "B") == 1.0
            assert reliability.get_reliability("B", "C") == 0.0


class TestGlobalReliability:
    """Tests for global reliability functions."""

    def test_get_transition_reliability(self):
        """Test getting global reliability instance."""
        reliability = get_transition_reliability()
        assert reliability is not None
        assert isinstance(reliability, TransitionReliability)

    def test_set_transition_reliability(self):
        """Test setting global reliability instance."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            custom = TransitionReliability(persistence_path=f.name)
            set_transition_reliability(custom)

            reliability = get_transition_reliability()
            assert reliability is custom
