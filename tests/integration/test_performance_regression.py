"""Performance regression tests for qontinui fixes.

Counts the work that key operations do, so that neither thread safety nor the amount
of data makes a single operation expensive, and checks for memory usage issues. The
time that they take says as much about the load of the machine as about them.
"""

import gc
import threading
import tracemalloc
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from qontinui.actions.action_result import ActionResultBuilder
from qontinui.annotations.enhanced_state import state
from qontinui.annotations.state_registry import StateRegistry

from .._work_counter import CountingLock, count_calls


# Mock match for testing
class MockMatch:
    """Mock Match object."""

    def __init__(self, x: int, y: int, name: str):
        self.x = x
        self.y = y
        self.name = name

    def __repr__(self):
        return f"MockMatch({self.name})"


class CountingList(list[Any]):
    """A list that counts how many of its elements are read, at most."""

    read = 0

    def __iter__(self) -> Iterator[Any]:
        for element in super().__iter__():
            self.read += 1
            yield element

    def __getitem__(self, index: Any) -> Any:
        found = super().__getitem__(index)
        self.read += len(found) if isinstance(index, slice) else 1
        return found

    def __contains__(self, element: object) -> bool:
        self.read += len(self)
        return super().__contains__(element)

    def index(self, *args: Any) -> int:
        self.read += len(self)
        return super().index(*args)

    def count(self, element: Any) -> int:
        self.read += len(self)
        return super().count(element)

    def copy(self) -> list[Any]:
        self.read += len(self)
        return super().copy()


class Name(str):
    """A name whose every comparison is a call, so that count_calls() sees it."""

    __hash__ = str.__hash__

    def __eq__(self, other: object) -> bool:
        return str.__eq__(self, other)


def calls_of(work: Callable[[], object]) -> int:
    with count_calls() as calls:
        work()
    return calls.number


def run_in_threads(work: Callable[[int], None], num_threads: int) -> None:
    """Run work(0), work(1) and so on at once, and raise what any of them raised."""
    errors: list[Exception] = []

    def guarded(thread_id: int) -> None:
        try:
            work(thread_id)
        except Exception as e:
            errors.append(e)

    threads = [
        threading.Thread(target=guarded, args=(i,)) for i in range(num_threads)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def new_state(state_name: str) -> type:
    @state(name=state_name)
    class NewState:
        pass

    return NewState


def filled_registry(num_states: int) -> StateRegistry:
    registry = StateRegistry()
    for i in range(num_states):
        registry.register_state(new_state(f"state_{i}"))
    return registry


class TestActionResultPerformance:
    """Performance tests for ActionResult operations."""

    @pytest.mark.parametrize("num_matches", [100, 1000, 10000])
    def test_adding_a_match_costs_the_same_however_many_there_are(
        self, num_matches: int
    ):
        """Neither reads the matches before it nor copies them."""
        builder = ActionResultBuilder()
        held = builder._matches = CountingList()
        new = [MockMatch(i, i * 2, f"match_{i}") for i in range(num_matches)]

        first = calls_of(lambda: builder.add_match(new[0]))
        for match in new[1:-1]:
            builder.add_match(match)
        last = calls_of(lambda: builder.add_match(new[-1]))

        assert last == first
        assert builder._matches is held
        assert held.read == 0
        assert builder.build().matches == tuple(new)

    @pytest.mark.parametrize("num_threads", [1, 2, 5, 10, 20, 50])
    def test_adding_a_match_takes_the_lock_once(self, num_threads: int):
        """However many threads add matches at the same time."""
        matches_per_thread = 1000
        builder = ActionResultBuilder()
        lock = builder._lock = CountingLock()  # type: ignore[assignment]

        def add_matches(thread_id: int) -> None:
            for i in range(matches_per_thread):
                builder.add_match(MockMatch(thread_id, i, f"m_{thread_id}_{i}"))

        run_in_threads(add_matches, num_threads)

        total = num_threads * matches_per_thread
        assert lock.taken == total
        assert len({m.name for m in builder.build().matches}) == total

    def test_reading_a_result_costs_the_same_however_many_matches_it_has(self):
        """Its properties give what is there, and build nothing."""

        def read(result: Any) -> None:
            _ = result.matches
            _ = result.is_success
            _ = len(result.matches)

        costs = []
        for num_matches in (1, 1000):
            builder = ActionResultBuilder()
            for i in range(num_matches):
                builder.add_match(MockMatch(i, i, f"prop_{i}"))
            result = builder.build()
            assert result.matches is result.matches
            costs.append(calls_of(lambda result=result: read(result)))

        assert costs[0] == costs[1]


class TestStateRegistryPerformance:
    """Performance tests for StateRegistry operations."""

    def test_registering_a_state_costs_the_same_however_many_there_are(self):
        registry = filled_registry(1)
        second, last = new_state(Name("second")), new_state(Name("last"))

        early = calls_of(lambda: registry.register_state(second))
        for i in range(1000):
            registry.register_state(new_state(f"more_{i}"))
        late = calls_of(lambda: registry.register_state(last))

        assert late == early
        assert len(registry.states) == 1003

    def test_registering_a_state_takes_the_lock_once(self):
        """However many threads register states at the same time."""
        num_threads = 10
        states_per_thread = 100
        registry = StateRegistry()
        lock = registry._lock = CountingLock()  # type: ignore[assignment]

        def register_states(thread_id: int) -> None:
            for i in range(states_per_thread):
                registry.register_state(new_state(f"concurrent_{thread_id}_{i}"))

        run_in_threads(register_states, num_threads)

        total = num_threads * states_per_thread
        assert lock.taken == total
        assert len(registry.states) == total
        assert len(registry.state_ids) == total
        assert (
            len(set(registry.state_ids.values())) == total
        ), "concurrent registration produced duplicate state IDs"

    def test_looking_up_a_state_costs_the_same_however_many_there_are(self):
        costs = []
        for num_states in (1, 1000):
            registry = filled_registry(num_states)
            # A search would come to it last
            name = Name(f"state_{num_states - 1}")
            lock = registry._lock = CountingLock()  # type: ignore[assignment]

            def look_up(registry: StateRegistry = registry, name: str = name) -> None:
                registry.get_state(name)
                registry.get_state_id(name)

            costs.append(calls_of(look_up))
            assert lock.taken == 2

        assert costs[0] == costs[1]


class TestMemoryUsage:
    """Test memory usage of concurrent operations."""

    def test_action_result_memory_usage(self):
        """Test memory usage of ActionResult with many matches."""
        tracemalloc.start()

        builder = ActionResultBuilder()

        # Take baseline
        gc.collect()
        baseline = tracemalloc.get_traced_memory()[0]

        # Add many matches via builder
        for i in range(10000):
            match = MockMatch(i, i, f"mem_{i}")
            builder.add_match(match)

        result = builder.build()

        # Measure
        gc.collect()
        current, peak = tracemalloc.get_traced_memory()

        tracemalloc.stop()

        memory_used_mb = (current - baseline) / 1024 / 1024

        print(f"Memory used: {memory_used_mb:.2f} MB for 10000 matches")
        print(f"Per match: {(current - baseline) / 10000:.0f} bytes")

        # Should be reasonable (rough estimate)
        assert memory_used_mb < 50, f"Too much memory used: {memory_used_mb:.2f} MB"
        # Anchor result so it isn't GC'd before the measurement
        assert len(result.matches) == 10000

    def test_state_registry_memory_usage(self):
        """Test memory usage of StateRegistry with many states."""
        tracemalloc.start()

        registry = StateRegistry()

        # Take baseline
        gc.collect()
        baseline = tracemalloc.get_traced_memory()[0]

        # Register many states
        for i in range(1000):

            @state(name=f"mem_state_{i}")
            class MemState:
                pass

            registry.register_state(MemState)

        # Measure
        gc.collect()
        current, peak = tracemalloc.get_traced_memory()

        tracemalloc.stop()

        memory_used_mb = (current - baseline) / 1024 / 1024

        print(f"Memory used: {memory_used_mb:.2f} MB for 1000 states")
        print(f"Per state: {(current - baseline) / 1000:.0f} bytes")

        # Should be reasonable
        assert memory_used_mb < 20, f"Too much memory used: {memory_used_mb:.2f} MB"

    def test_no_memory_leaks_in_concurrent_operations(self):
        """Test for memory leaks in concurrent operations."""
        tracemalloc.start()

        # Baseline
        gc.collect()
        baseline = tracemalloc.get_traced_memory()[0]

        # Perform many concurrent operations
        for iteration in range(10):
            builder = ActionResultBuilder()
            registry = StateRegistry()

            # Concurrent operations
            threads = []

            def work(
                bldr: ActionResultBuilder, reg: StateRegistry, iter_num: int
            ) -> None:
                for i in range(100):
                    match = MockMatch(i, i, f"leak_{i}")
                    bldr.add_match(match)

                    @state(name=f"leak_state_{iter_num}_{i}_{threading.get_ident()}")
                    class LeakState:
                        pass

                    reg.register_state(LeakState)

            for _ in range(10):
                t = threading.Thread(target=work, args=(builder, registry, iteration))
                threads.append(t)
                t.start()

            for t in threads:
                t.join()

            # Materialize and clear references
            _result = builder.build()
            del _result
            del builder
            del registry
            gc.collect()

        # Measure
        gc.collect()
        final = tracemalloc.get_traced_memory()[0]

        tracemalloc.stop()

        # Memory growth should be minimal
        growth_mb = (final - baseline) / 1024 / 1024

        print(f"Memory growth after 10 iterations: {growth_mb:.2f} MB")

        # Allow some growth but not excessive. The @state decorator registers
        # dynamically-created classes in a module-level registry that persists
        # across iterations, so a few MB of legitimate retention is expected.
        assert growth_mb < 25, f"Possible memory leak: {growth_mb:.2f} MB growth"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])  # -s to show print output
