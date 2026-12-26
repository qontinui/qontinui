"""run_action() tells why an action failed; execute_action() only that it did."""

from types import SimpleNamespace
from typing import Any

import pytest

from qontinui import navigation_api
from qontinui.action_executors import ActionOutcome, DelegatingActionExecutor
from qontinui.action_executors import delegating_executor as module
from qontinui.config import Action
from qontinui.exceptions import ActionExecutionError
from qontinui.json_executor.config_parser import State
from qontinui.navigation_visibility import PositionUnknownError, VisualSearchError


@pytest.fixture
def executor(monkeypatch: pytest.MonkeyPatch) -> DelegatingActionExecutor:
    state = State(id="id-B", name="B")
    executor = DelegatingActionExecutor(
        SimpleNamespace(workflows=[], state_map={"id-B": state}, states=[state]),
        state_executor=object(),
    )
    monkeypatch.setattr(executor.time_wrapper, "wait", lambda _seconds: None)
    return executor


def _go_to_state() -> Action:
    return Action(id="go", type="GO_TO_STATE", config={"stateIds": ["id-B"]})


def _wait(action_id: str, retries: int = 0) -> Action:
    return Action(
        id=action_id,
        type="WAIT",
        config={"waitFor": "time", "duration": 1},
        execution={"retryCount": retries},
    )


def _script(monkeypatch: pytest.MonkeyPatch, *attempts: Any) -> None:
    """Replace what the specialized executor does on each attempt."""
    remaining = iter(attempts)

    async def execute(_action: Action, _config: Any) -> Any:
        attempt = next(remaining)
        if callable(attempt):
            attempt = await attempt()
        if isinstance(attempt, Exception):
            raise attempt
        return attempt

    monkeypatch.setattr(module, "create_executor", lambda *_: SimpleNamespace(execute=execute))


@pytest.mark.parametrize("error_type", [VisualSearchError, PositionUnknownError])
async def test_failed_navigation_keeps_its_error_type(
    executor: DelegatingActionExecutor,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
):
    raised = error_type("nowhere")

    async def open_states_async(*_: Any, **__: Any) -> bool:
        raise raised

    monkeypatch.setattr(navigation_api, "open_states_async", open_states_async)

    assert await executor.run_action(_go_to_state()) == ActionOutcome(False, raised)
    assert await executor.execute_action(_go_to_state()) is False


async def test_error_that_wraps_nothing_is_reported_itself(
    executor: DelegatingActionExecutor, monkeypatch: pytest.MonkeyPatch
):
    error = ActionExecutionError(action_type="WAIT", reason="broken")
    _script(monkeypatch, error)

    assert (await executor.run_action(_wait("w"))).error is error


async def test_nested_actions_error_is_not_the_outer_actions(
    executor: DelegatingActionExecutor, monkeypatch: pytest.MonkeyPatch
):
    nested: list[ActionOutcome] = []

    async def run_nested() -> bool:
        nested.append(await executor.run_action(_wait("inner")))
        return nested[0].success

    _script(monkeypatch, run_nested, ValueError("inner broke"))

    outer = await executor.run_action(_wait("outer"))

    assert isinstance(nested[0].error, ValueError)
    assert outer == ActionOutcome(success=False, error=None)


@pytest.mark.parametrize("last", ["raises", "answers-false", "succeeds"])
async def test_last_retry_wins(
    executor: DelegatingActionExecutor, monkeypatch: pytest.MonkeyPatch, last: str
):
    error = ValueError("second")
    attempt, expected = {
        "raises": (error, ActionOutcome(False, error)),
        "answers-false": (False, ActionOutcome(False, None)),
        "succeeds": (True, ActionOutcome(True, None)),
    }[last]
    _script(monkeypatch, KeyError("first"), attempt)

    assert await executor.run_action(_wait("w", retries=1)) == expected


async def test_invalid_config_is_reported(executor: DelegatingActionExecutor):
    action = Action(id="go", type="GO_TO_STATE", config={"stateIds": 5})

    outcome = await executor.run_action(action)

    assert not outcome.success
    assert isinstance(outcome.error, ActionExecutionError)
    assert "stateIds" in str(outcome.error)


async def test_the_values_of_an_invalid_config_are_not_logged(
    executor: DelegatingActionExecutor, caplog: pytest.LogCaptureFixture
):
    action = Action(id="type", type="TYPE", config={"text": ["s3cret"]})

    outcome = await executor.run_action(action)
    assert not outcome.success
    assert "s3cret" not in str(outcome.error)
    assert "validation failed: text" in caplog.text
    assert "s3cret" not in caplog.text
