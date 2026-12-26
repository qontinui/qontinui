"""State graph pathfinding, and the transitions the JSON configuration parses into."""

import pytest

from qontinui.json_executor.config_parser import (
    ConfigParser,
    IncomingTransition,
    OutgoingTransition,
)
from qontinui.state_management.models import State as StateGraphState
from qontinui.state_management.models import StateGraph, Transition, TransitionType
from qontinui.state_management.traversal import StateTraversal, TraversalStrategy

# ====================
# FIXTURES
# ====================


@pytest.fixture
def state_graph_simple() -> StateGraph:
    """Create a simple state graph for pathfinding tests."""
    graph = StateGraph()

    # Add states
    for state_name in ["Main", "Processing", "Inventory", "Settings", "Final"]:
        state = StateGraphState(
            name=state_name,
            elements=[],
            metadata={"description": f"{state_name} state"},
        )
        graph.add_state(state)

    # Add transitions
    graph.add_transition(
        Transition(
            from_state="Main",
            to_state="Processing",
            action_type=TransitionType.CLICK,
            probability=1.0,
        )
    )
    graph.add_transition(
        Transition(
            from_state="Processing",
            to_state="Inventory",
            action_type=TransitionType.CLICK,
            probability=1.0,
        )
    )
    graph.add_transition(
        Transition(
            from_state="Inventory",
            to_state="Settings",
            action_type=TransitionType.CLICK,
            probability=1.0,
        )
    )
    graph.add_transition(
        Transition(
            from_state="Settings",
            to_state="Final",
            action_type=TransitionType.CLICK,
            probability=1.0,
        )
    )

    # Add shortcuts
    graph.add_transition(
        Transition(
            from_state="Main",
            to_state="Settings",
            action_type=TransitionType.CLICK,
            probability=0.8,
        )
    )

    return graph


@pytest.fixture
def state_graph_complex() -> StateGraph:
    """Create a complex state graph with multiple paths."""
    graph = StateGraph()

    states = ["S1", "S2", "S3", "S4", "S5", "S6", "Goal"]
    for state_name in states:
        state = StateGraphState(
            name=state_name,
            elements=[],
            metadata={"description": f"State {state_name}"},
        )
        graph.add_state(state)

    # Create multiple paths to goal
    transitions_data = [
        ("S1", "S2", TransitionType.CLICK, 1.0),
        ("S1", "S3", TransitionType.CLICK, 2.0),
        ("S2", "S4", TransitionType.CLICK, 1.0),
        ("S3", "S4", TransitionType.CLICK, 1.5),
        ("S3", "S5", TransitionType.CLICK, 1.0),
        ("S4", "Goal", TransitionType.CLICK, 2.0),
        ("S5", "S6", TransitionType.CLICK, 1.0),
        ("S6", "Goal", TransitionType.CLICK, 1.0),
    ]

    for from_s, to_s, action_type, prob in transitions_data:
        graph.add_transition(
            Transition(
                from_state=from_s,
                to_state=to_s,
                action_type=action_type,
                probability=prob,
            )
        )

    return graph


    # Verify: settings NOT activated (incoming failed)
    # Note: actual behavior depends on implementation details
    # This test documents expected behavior


# ====================
# PATHFINDING TESTS
# ====================


def test_state_traversal_breadth_first(state_graph_simple: StateGraph):
    """Test BFS pathfinding finds shortest path."""
    traversal = StateTraversal(state_graph_simple)

    result = traversal.find_path("Main", "Final", TraversalStrategy.BREADTH_FIRST)

    assert result is not None
    assert result.success is True
    assert result.path[0] == "Main"
    assert result.path[-1] == "Final"
    assert len(result.transitions) > 0


def test_state_traversal_dijkstra_optimal_path(state_graph_complex: StateGraph):
    """Test Dijkstra finds optimal path considering costs."""
    traversal = StateTraversal(state_graph_complex)

    result = traversal.find_path("S1", "Goal", TraversalStrategy.SHORTEST_PATH)

    assert result is not None
    assert result.success is True
    assert result.path[0] == "S1"
    assert result.path[-1] == "Goal"

    # Optimal path should be S1 -> S3 -> S5 -> S6 -> Goal (cost: 3.0)
    assert result.cost < 5.0  # Should be less than S1->S2->S4->Goal


def test_state_traversal_no_path_exists(state_graph_simple: StateGraph):
    """Test pathfinding returns None when no path exists."""
    # Create isolated state
    isolated_state = StateGraphState(name="Isolated", elements=[])
    state_graph_simple.add_state(isolated_state)

    traversal = StateTraversal(state_graph_simple)
    result = traversal.find_path("Main", "Isolated", TraversalStrategy.BREADTH_FIRST)

    assert result is not None
    assert result.success is False
    assert len(result.path) == 0
    assert result.cost == float("inf")


def test_state_traversal_same_start_goal(state_graph_simple: StateGraph):
    """Test pathfinding when start equals goal."""
    traversal = StateTraversal(state_graph_simple)

    result = traversal.find_path("Main", "Main", TraversalStrategy.BREADTH_FIRST)

    assert result is not None
    assert result.success is True
    assert result.path == ["Main"]
    assert len(result.transitions) == 0
    assert result.cost == 0.0


def test_duplicate_transition_prevention():
    """Test that duplicate transitions are prevented in paths."""
    graph = StateGraph()

    # Create cycle: A -> B -> C -> B (potential duplicate)
    for state_name in ["A", "B", "C"]:
        state = StateGraphState(name=state_name, elements=[])
        graph.add_state(state)

    graph.add_transition(
        Transition(
            from_state="A",
            to_state="B",
            action_type=TransitionType.CLICK,
            probability=1.0,
        )
    )
    graph.add_transition(
        Transition(
            from_state="B",
            to_state="C",
            action_type=TransitionType.CLICK,
            probability=1.0,
        )
    )
    graph.add_transition(
        Transition(
            from_state="C",
            to_state="B",
            action_type=TransitionType.CLICK,
            probability=1.0,
        )
    )

    traversal = StateTraversal(graph)
    result = traversal.find_path("A", "C", TraversalStrategy.BREADTH_FIRST)

    assert result is not None
    assert result.success is True

    # Should be A -> B -> C, not cycling
    assert len(result.path) == 3
    assert result.path == ["A", "B", "C"]


# ====================
# STATE GRAPH BUILDING TESTS
# ====================


def test_build_state_graph_from_json():
    """Test building StateGraph from JSON configuration."""
    json_config = {
        "version": "2.0.0",
        "metadata": {"name": "Test"},
        "images": [],
        "workflows": [],
        "states": [
            {
                "id": "state_1",
                "name": "State 1",
                "description": "First state",
                "stateImages": [],
                "position": {"x": 0, "y": 0},
                "isInitial": True,
            },
            {
                "id": "state_2",
                "name": "State 2",
                "description": "Second state",
                "stateImages": [],
                "position": {"x": 100, "y": 0},
            },
        ],
        "transitions": [
            {
                "id": "trans_1_2",
                "type": "OutgoingTransition",
                "fromState": "state_1",
                "toState": "state_2",
                "workflows": [],
                "timeout": 10000,
                "retryCount": 3,
            }
        ],
        "categories": [],
        "settings": {
            "execution": {
                "defaultTimeout": 10000,
                "defaultRetryCount": 3,
                "actionDelay": 100,
                "failureStrategy": "stop",
            },
            "recognition": {
                "defaultThreshold": 0.9,
                "searchAlgorithm": "template_matching",
                "multiScaleSearch": True,
                "colorSpace": "rgb",
            },
        },
    }

    parser = ConfigParser()
    config = parser.parse_config(json_config)

    assert len(config.states) == 2
    assert len(config.transitions) == 1
    assert config.states[0].id == "state_1"
    assert config.states[0].is_initial is True


def test_complex_multi_state_json_config():
    """Test complex JSON config with multiple OutgoingTransitions and activate_states."""
    json_config = {
        "version": "2.0.0",
        "metadata": {"name": "Complex Test"},
        "images": [],
        "workflows": [
            {
                "id": "proc_1",
                "name": "Workflow 1",
                "version": "1.0.0",
                "format": "graph",
                "actions": [],
                "connections": {},
            }
        ],
        "states": [
            {
                "id": "s1",
                "name": "S1",
                "description": "",
                "stateImages": [],
                "position": {"x": 0, "y": 0},
                "isInitial": True,
            },
            {
                "id": "s2",
                "name": "S2",
                "description": "",
                "stateImages": [],
                "position": {"x": 1, "y": 0},
            },
            {
                "id": "s3",
                "name": "S3",
                "description": "",
                "stateImages": [],
                "position": {"x": 2, "y": 0},
            },
            {
                "id": "s4",
                "name": "S4",
                "description": "",
                "stateImages": [],
                "position": {"x": 3, "y": 0},
            },
        ],
        "transitions": [
            {
                "id": "trans_1",
                "type": "OutgoingTransition",
                "fromState": "s1",
                "toState": "s2",
                "activateStates": ["s3", "s4"],
                "staysVisible": False,
                "workflows": ["proc_1"],
                "timeout": 10000,
                "retryCount": 3,
            },
            {
                "id": "trans_2",
                "type": "IncomingTransition",
                "toState": "s2",
                "workflows": [],
                "timeout": 5000,
                "retryCount": 3,
            },
        ],
        "categories": [],
        "settings": {
            "execution": {
                "defaultTimeout": 10000,
                "defaultRetryCount": 3,
                "actionDelay": 100,
                "failureStrategy": "stop",
            },
            "recognition": {
                "defaultThreshold": 0.9,
                "searchAlgorithm": "template_matching",
                "multiScaleSearch": True,
                "colorSpace": "rgb",
            },
        },
    }

    parser = ConfigParser()
    config = parser.parse_config(json_config)

    assert len(config.states) == 4
    assert len(config.transitions) == 2

    outgoing = config.transitions[0]
    assert isinstance(outgoing, OutgoingTransition)
    assert outgoing.from_state == "s1"
    assert outgoing.to_state == "s2"
    assert len(outgoing.activate_states) == 2
    assert "s3" in outgoing.activate_states
    assert "s4" in outgoing.activate_states

    incoming = config.transitions[1]
    assert isinstance(incoming, IncomingTransition)
    assert incoming.to_state == "s2"


def test_reachable_states_exploration(state_graph_complex: StateGraph):
    """Test exploring all reachable states from a starting point."""
    traversal = StateTraversal(state_graph_complex)

    reachable = traversal.get_reachable_states("S1")

    # All states should be reachable from S1
    assert "S2" in reachable
    assert "S3" in reachable
    assert "S4" in reachable
    assert "S5" in reachable
    assert "S6" in reachable
    assert "Goal" in reachable


def test_transition_cost_function_customization(state_graph_simple: StateGraph):
    """Test custom cost function for pathfinding."""
    traversal = StateTraversal(state_graph_simple)

    # Define custom cost function (constant cost)
    def custom_cost(transition: Transition) -> float:
        return 1.0

    traversal.set_cost_function(custom_cost)

    result = traversal.find_path("Main", "Final", TraversalStrategy.SHORTEST_PATH)

    assert result is not None
    assert result.success is True
    # With constant cost, BFS and Dijkstra should find same path


# ====================
# ERROR HANDLING TESTS
# ====================


def test_pathfinding_with_invalid_states(state_graph_simple: StateGraph):
    """Test pathfinding with invalid state names."""
    traversal = StateTraversal(state_graph_simple)

    # Invalid start state
    result = traversal.find_path(
        "InvalidStart", "Final", TraversalStrategy.BREADTH_FIRST
    )
    assert result is None

    # Invalid goal state
    result = traversal.find_path("Main", "InvalidGoal", TraversalStrategy.BREADTH_FIRST)
    assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
