"""A transition method that takes longer than its timeout, and one within it."""

import asyncio
import re
import threading
import time

import pytest

from qontinui.annotations import incoming_transition, outgoing_transition, state, transition_set
from qontinui.annotations.transition_set_processor import TransitionSetProcessor
from qontinui.model.transition import TransitionContext
from qontinui.model.transition.state_transition_service import StateTransitionService
from qontinui.model.transition.state_transitions_joint_table import StateTransitionsJointTable


@state(name="Menu")
class MenuState:
    pass


@state(name="Settings")
class SettingsState:
    pass


def _open_settings(go, arrive=lambda: True, *, go_limit=10.0, arrive_limit=5.0, required=True):
    """Execute the transition of a set whose methods return what go and arrive do."""

    @transition_set(to_states=SettingsState)
    class ToSettings:
        @outgoing_transition(from_state=MenuState, timeout=go_limit)
        def from_menu(self):
            return go()

        @incoming_transition(timeout=arrive_limit, required=required)
        def verify(self):
            return arrive()

    class Module:
        pass

    Module.ToSettings = ToSettings
    table = StateTransitionsJointTable()
    TransitionSetProcessor(table, StateTransitionService()).process_transition_sets(
        Module, {"Menu": 1, "Settings": 2}
    )
    transition = table.find_transition("Menu", "Settings")
    return transition.execute(TransitionContext({1}, {2}, set())), transition


def test_a_transition_past_its_timeout_fails():
    ended = []

    async def go():
        await asyncio.sleep(60)
        ended.append("go")

    started = time.monotonic()
    result, transition = _open_settings(go, lambda: ended.append("arrive"), go_limit=0.05)

    assert time.monotonic() - started < 30
    assert ended == []
    assert result.successful is False
    assert "TimeoutError" in result.errors[0]
    assert "ToSettings.from_menu took longer than its timeout of 0.05 s" in result.errors[0]
    assert (transition.times_successful, transition.times_failed) == (0, 1)


def test_a_plain_method_ends_on_its_thread_before_it_fails():
    ended = []

    def go():
        time.sleep(0.2)
        ended.append(threading.current_thread())

    result, _ = _open_settings(go, lambda: ended.append("arrive"), go_limit=0.05)

    assert ended == [threading.current_thread()]
    assert "from_menu took longer than its timeout" in result.errors[0]


def test_an_async_method_that_never_pauses_fails_too():
    async def go():
        time.sleep(0.2)

    result, _ = _open_settings(go, go_limit=0.05)

    assert "from_menu took longer than its timeout" in result.errors[0]


async def _never_arrive():
    await asyncio.sleep(30)


async def _raise_on_arrival():
    raise RuntimeError("no settings")


@pytest.mark.parametrize(("required", "successful"), [(True, False), (False, True)])
@pytest.mark.parametrize(
    ("arrive", "reason"),
    [
        (_never_arrive, "TimeoutError: .*verify took longer than its timeout of 0.5 s"),
        (_raise_on_arrival, "RuntimeError: no settings"),
    ],
)
def test_a_verification_that_raises_is_a_failed_one(
    caplog, required, successful, arrive, reason
):
    result, _ = _open_settings(lambda: True, arrive, arrive_limit=0.5, required=required)

    assert result.successful is successful
    warnings = [r.getMessage() for r in caplog.records if "Optional incoming" in r.getMessage()]
    [told] = result.errors if required else warnings
    assert re.search(reason, told)


def test_a_thread_that_a_method_leaves_behind_does_not_make_it_late():
    async def go():
        asyncio.get_running_loop().run_in_executor(None, time.sleep, 2)

    result, _ = _open_settings(go, go_limit=1)

    assert result.errors == []


def test_a_timeout_of_the_method_itself_keeps_its_message():
    async def go():
        raise TimeoutError("the server did not answer")

    result, _ = _open_settings(go)

    assert "the server did not answer" in result.errors[0]


def test_methods_within_their_limits_succeed():
    async def go():
        await asyncio.sleep(0.01)

    result, _ = _open_settings(go)

    assert result.successful is True
