"""Who gets the runner, who waits for it, and for how long."""

import contextvars
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from qontinui.execution.run_gate import RunGate, StuckRunError

from ..json_executor.test_run_lifecycle import SOON, InBackground

PATIENCE = 0.4


@pytest.fixture
def gate() -> RunGate:
    return RunGate(patience=PATIENCE)


class Holder:
    """A run, or only a turn, that lasts until it is told to end."""

    def __init__(self, gate: RunGate, running: bool = True) -> None:
        self.stop = threading.Event()
        self.end = threading.Event()
        self.context = contextvars.copy_context()
        began = threading.Event()

        def hold() -> None:
            with gate.run(self.stop) if running else gate.turn(self.stop):
                self.context = contextvars.copy_context()
                began.set()
                self.end.wait(SOON)

        self._thread = InBackground(hold)
        assert began.wait(SOON)

    def inside(self, function: Callable[[], Any]) -> Any:
        """Call a function as an action of the run does on another thread."""
        return InBackground(lambda: self.context.run(function)).result()

    def finish(self) -> None:
        self.end.set()
        self._thread.result()


def begin(gate: RunGate, stop: threading.Event | None = None) -> str:
    """Run nothing, and tell why that was refused."""
    try:
        with gate.run(stop):
            return ""
    except RuntimeError as e:
        return str(e)


def take_turn(gate: RunGate, stop: threading.Event | None = None) -> bool:
    with gate.turn(stop or threading.Event()) as has_turn:
        return has_turn


# Runs


def test_a_run_is_refused_during_another_and_not_after_it(gate: RunGate):
    holder = Holder(gate)

    assert "another workflow is running" in begin(gate)

    holder.finish()
    assert begin(gate) == ""


@pytest.mark.parametrize("stopped", [False, True])
def test_a_run_cannot_begin_another_one(gate: RunGate, stopped: bool):
    holder = Holder(gate)
    if stopped:
        gate.stop()

    assert "that asks for another" in holder.inside(lambda: begin(gate))
    # With its own event too, which only the owner of a turn may use
    assert "that asks for another" in holder.inside(lambda: begin(gate, holder.stop))

    holder.finish()


def test_a_run_gives_up_on_a_stopped_one_that_does_not_end(gate: RunGate):
    holder = Holder(gate)
    gate.stop()
    began = time.monotonic()

    reason = InBackground(lambda: begin(gate)).result()

    assert "its last action has not ended within 0.4 seconds" in reason
    assert PATIENCE <= time.monotonic() - began < 10 * PATIENCE

    holder.finish()
    assert begin(gate) == ""


def test_a_stop_also_reaches_the_runs_that_wait(gate: RunGate):
    gate = RunGate(patience=SOON)
    holder = Holder(gate)
    gate.stop()
    waiting = InBackground(lambda: begin(gate))
    time.sleep(0.1)
    assert not waiting.is_done

    assert gate.stop()

    assert "stopped before it began" in waiting.result()
    holder.finish()
    assert not gate.stop()


def test_the_caller_s_own_event_ends_its_wait(gate: RunGate):
    gate = RunGate(patience=SOON)
    holder = Holder(gate)
    gate.stop()
    stop = threading.Event()
    waiting = InBackground(lambda: begin(gate, stop))
    time.sleep(0.1)

    stop.set()

    assert "stopped before it began" in waiting.result()
    assert not holder.end.is_set()
    holder.finish()


def test_a_run_that_was_stopped_before_does_not_begin(gate: RunGate):
    stop = threading.Event()
    stop.set()

    assert "stopped before it began" in begin(gate, stop)


def test_a_stop_reaches_a_retry_until_it_is_forgotten(gate: RunGate):
    retry = threading.Event()
    gate.expect_retry(retry)
    assert gate.stop()
    assert retry.is_set()

    retry = threading.Event()
    gate.expect_retry(retry)
    gate.forget_retry(retry)
    gate.forget_retry(retry)
    assert not retry.is_set()


# Turns


def test_a_turn_waits_until_it_is_next(gate: RunGate):
    is_next: list[bool] = []

    def wait() -> bool:
        with gate.turn(threading.Event(), lambda: bool(is_next)) as has_turn:
            return has_turn

    turn = InBackground(wait)
    time.sleep(0.1)
    assert not turn.is_done

    is_next.append(True)

    assert turn.result() is True


def test_a_turn_waits_for_a_run_and_a_run_only_for_a_turn_without_a_run(gate: RunGate):
    holder = Holder(gate)
    turn = InBackground(lambda: take_turn(gate))
    time.sleep(2 * PATIENCE)
    assert not turn.is_done
    holder.finish()
    assert turn.result() is True

    holder = Holder(gate, running=False)
    assert not gate.stop()
    run = InBackground(lambda: begin(gate))
    time.sleep(0.1)
    assert not run.is_done
    holder.finish()
    assert run.result() == ""


def test_a_run_goes_before_the_turns_that_wait(gate: RunGate):
    gate = RunGate(patience=SOON)
    order = []

    def run() -> None:
        with gate.run():
            order.append("run")

    def turn() -> None:
        with gate.turn(threading.Event()):
            order.append("turn")

    holder = Holder(gate)
    gate.stop()
    waiting = [InBackground(turn), InBackground(run)]
    time.sleep(0.1)
    holder.finish()
    for each in waiting:
        each.result()

    assert order == ["run", "turn"]


def test_a_stopped_turn_does_not_begin(gate: RunGate):
    holder = Holder(gate)
    stop = threading.Event()
    turn = InBackground(lambda: take_turn(gate, stop))

    stop.set()

    assert turn.result() is False
    holder.finish()


def test_a_turn_gives_up_on_a_stopped_run_that_does_not_end(gate: RunGate):
    holder = Holder(gate)
    gate.stop()

    with pytest.raises(StuckRunError):
        take_turn(gate)

    holder.finish()


def test_the_owner_of_a_turn_runs_in_it(gate: RunGate):
    stop = threading.Event()
    with gate.turn(stop):
        for _ in range(2):
            with gate.run(stop) as used:
                assert used is stop
                assert "that asks for another" in begin(gate, stop)
        assert "that asks for another" in begin(gate)
        with gate.run(stop):
            assert gate.stop()
    assert stop.is_set()


# Closing


def test_the_function_is_called_once_nothing_runs(gate: RunGate):
    holder = Holder(gate)
    called: list[str] = []
    closing = InBackground(
        lambda: gate.when_stopped(lambda: called.append(begin(gate)))
    )
    assert holder.stop.wait(SOON)
    assert not called

    holder.finish()
    closing.result()

    # Nothing can begin meanwhile
    assert called == ["the configuration is being unloaded"]
    assert begin(gate) == ""


@pytest.mark.parametrize("inside", [True, False])
def test_the_function_is_called_at_the_end_of_a_run_that_cannot_be_waited_for(
    gate: RunGate, inside: bool, caplog: pytest.LogCaptureFixture
):
    holder = Holder(gate)
    called: list[Any] = []

    def close() -> None:
        # From another thread, since a run on this one would be inside
        called.append(InBackground(lambda: begin(gate)).result())
        called.append(gate.stop())

    ask = InBackground if not inside else holder.inside
    asked = ask(lambda: gate.when_stopped(close))
    if isinstance(asked, InBackground):
        asked.result()
        assert "Cleaning up only when the run ends" in caplog.text
    assert holder.stop.is_set()
    assert called == []

    holder.finish()

    assert called[0] == "the configuration is being unloaded"
    assert len(called) == 2
    assert begin(gate) == ""


def test_a_second_cleanup_leaves_it_to_the_first(gate: RunGate):
    holder = Holder(gate)
    called: list[int] = []
    gate.when_stopped(lambda: called.append(1))
    assert called == []

    gate.when_stopped(lambda: called.append(2))
    holder.finish()

    assert called == [1]


def test_closing_inside_a_run_is_refused(gate: RunGate):
    holder = Holder(gate)

    def close() -> None:
        with pytest.raises(RuntimeError, match="cannot wait for its own end"):
            with gate.closed():
                pass

    holder.inside(close)
    assert not holder.stop.is_set()
    holder.finish()


def test_closing_gives_up_on_a_run_that_does_not_end(gate: RunGate):
    holder = Holder(gate)

    with pytest.raises(StuckRunError):
        with gate.closed():
            pass

    holder.finish()
    assert begin(gate) == ""


def test_only_one_closes_at_a_time_and_turns_wait(gate: RunGate):
    entered = threading.Event()
    leave = threading.Event()
    closed: list[int] = []

    def close(number: int) -> None:
        with gate.closed():
            closed.append(number)
            entered.set()
            leave.wait(SOON)

    first = InBackground(lambda: close(1))
    assert entered.wait(SOON)
    second = InBackground(lambda: close(2))
    turn = InBackground(lambda: take_turn(gate))
    time.sleep(0.3)
    assert closed == [1]
    assert not turn.is_done
    leave.set()
    first.result()
    second.result()
    assert closed == [1, 2]
    assert turn.result() is True
