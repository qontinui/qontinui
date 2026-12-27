"""The library keeps to its own connection of the runner."""

from __future__ import annotations

import inspect
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

import aiohttp
import pytest
from qontinui_schemas.accessibility import AccessibilityRole, AccessibilitySelector

from qontinui.hal.implementations.accessibility import rust_backend
from qontinui.hal.implementations.accessibility.rust_backend import RustBackendCapture
from qontinui.hal.interfaces import ConnectionLostError
from tests.fake_runner import MAX_OWN_CONNECTIONS, Element, FakeRunner

BUTTONS = AccessibilitySelector(role=AccessibilityRole.BUTTON)


@pytest.fixture
def runner() -> Iterator[FakeRunner]:
    runner = FakeRunner(
        {"desktop": [Element("button", "OK")], "Notepad": [Element("edit", "Text")]}
    )
    yield runner
    runner.stop()


@pytest.fixture
async def capture(runner: FakeRunner) -> AsyncIterator[RustBackendCapture]:
    capture = RustBackendCapture(runner.url)
    yield capture
    await capture.disconnect()


def sent_ids(runner: FakeRunner, path: str) -> list[Any]:
    return [b.get("connection_id") for p, b in runner.requests if p == path]


async def names(capture: RustBackendCapture) -> list[str | None]:
    return [n.name for n in (await capture.capture_tree()).root.children]


def test_the_runner_is_called_by_its_ipv4_address():
    assert RustBackendCapture()._runner_url == "http://127.0.0.1:9876"
    probe = inspect.signature(RustBackendCapture.is_runner_available)
    assert probe.parameters["runner_url"].default == "http://127.0.0.1:9876"


async def test_connecting_again_moves_the_same_connection(
    runner: FakeRunner, capture: RustBackendCapture
):
    assert await capture.connect()
    assert await capture.connect("Notepad")
    assert await names(capture) == ["Text"]
    [own] = runner.own
    assert sent_ids(runner, "/a11y/connect") == [None, own]
    assert not capture.is_shared


async def test_an_expired_connection_is_replaced_by_a_new_one(
    runner: FakeRunner, capture: RustBackendCapture
):
    assert await capture.connect()
    [expired] = runner.own
    runner.expire()
    assert await capture.connect()
    assert await names(capture) == ["OK"]
    [own] = runner.own
    assert own != expired
    assert sent_ids(runner, "/a11y/connect") == [None, expired, None]
    assert runner.shared.target is None


REQUESTS: list[Any] = [
    pytest.param(lambda capture: capture.capture_tree(), id="capture"),
    pytest.param(lambda capture: capture.find_nodes(BUTTONS), id="query"),
    pytest.param(lambda capture: capture.click_by_ref("@e2"), id="click"),
    pytest.param(lambda capture: capture.type_by_ref("@e2", "x"), id="type"),
    pytest.param(lambda capture: capture.focus_by_ref("@e2"), id="focus"),
]


@pytest.mark.parametrize("request_", REQUESTS)
async def test_an_expired_connection_is_lost_also_when_it_is_tried_again(
    runner: FakeRunner, capture: RustBackendCapture, request_: Any
):
    runner.post("/a11y/connect", target="Notepad")
    runner.post("/a11y/capture")
    await capture.connect()
    await capture.capture_tree()
    runner.expire()
    with pytest.raises(ConnectionLostError, match="has ended"):
        await request_(capture)
    assert not capture.is_connected()
    sent = len(runner.requests)
    with pytest.raises(ConnectionLostError, match="Not connected"):
        await request_(capture)
    assert len(runner.requests) == sent and runner.acted == []


@pytest.mark.parametrize("request_", REQUESTS)
@pytest.mark.parametrize("left", [False, True])
async def test_without_a_connection_nothing_is_sent(
    runner: FakeRunner, capture: RustBackendCapture, request_: Any, left: bool
):
    if left:
        await capture.connect()
        await capture.disconnect()
        runner.requests.clear()
    with pytest.raises(ConnectionLostError, match="Not connected"):
        await request_(capture)
    assert runner.requests == []


async def test_a_query_searches_the_own_tree(
    runner: FakeRunner, capture: RustBackendCapture
):
    await capture.connect()
    await capture.capture_tree()
    runner.post("/a11y/connect", target="Notepad")
    runner.post("/a11y/capture")
    assert [n.name for n in await capture.find_nodes(BUTTONS)] == ["OK"]
    assert sent_ids(runner, "/a11y/query") == list(runner.own)


async def test_an_older_runner_acts_for_a_client_without_an_id(
    runner: FakeRunner, capture: RustBackendCapture
):
    runner.gives_own_connections = False
    await capture.connect()
    await capture.capture_tree()
    assert [n.name for n in await capture.find_nodes(BUTTONS)] == ["OK"]
    assert await capture.click_by_ref("@e2")
    assert runner.acted == [("click", "OK")]


async def test_after_a_timeout_the_same_connection_is_used_again(
    runner: FakeRunner, capture: RustBackendCapture
):
    await capture.connect()
    answer = threading.Event()
    runner.before["/a11y/capture"] = lambda: answer.wait(10)
    session = await capture._get_session()
    session._timeout = aiohttp.ClientTimeout(total=0.1)
    with pytest.raises(RuntimeError, match="Failed to reach runner"):
        await capture.capture_tree()
    session._timeout = aiohttp.ClientTimeout(total=10)
    assert not capture.is_connected()
    answer.set()

    assert await capture.connect()
    assert await names(capture) == ["OK"]
    [own] = runner.own
    assert sent_ids(runner, "/a11y/connect") == [None, own]


async def test_a_failed_move_keeps_the_connection_for_the_next_try(
    runner: FakeRunner, capture: RustBackendCapture
):
    await capture.connect()
    [own] = runner.own
    assert not await capture.connect("No such window")
    assert not capture.is_connected()
    assert await capture.connect()
    assert list(runner.own) == [own]


async def test_at_the_limit_the_shared_connection_is_not_used(
    runner: FakeRunner, capture: RustBackendCapture
):
    for _ in range(MAX_OWN_CONNECTIONS):
        runner.post("/a11y/connect", target="Notepad", own_connection=True)
    with pytest.raises(RuntimeError, match="a11y_connection_limit"):
        await capture.connect()
    assert not capture.is_connected()
    assert runner.shared.target is None

    runner.own.popitem()
    assert await capture.connect()
    assert not capture.is_shared


async def test_an_answer_without_the_id_is_discarded(
    runner: FakeRunner, capture: RustBackendCapture
):
    await capture.connect()
    await capture.capture_tree()
    runner.become_older()
    runner.post("/a11y/connect", target="Notepad")
    runner.post("/a11y/capture")

    with pytest.raises(RuntimeError, match="does not name") as clicked:
        await capture.click_by_ref("@e2")
    # Something was clicked, so the caller must not click again
    assert not isinstance(clicked.value, ConnectionLostError)
    assert runner.acted == [("click", "Text")]
    assert not capture.is_connected()


async def test_an_error_without_the_id_ends_the_use_of_the_connection(
    runner: FakeRunner, capture: RustBackendCapture
):
    """An older runner has no tree at first, but any client can make it read one."""
    await capture.connect()
    await capture.capture_tree()
    runner.become_older()
    with pytest.raises(RuntimeError, match="Element not found: @e2"):
        await capture.click_by_ref("@e2")
    runner.post("/a11y/connect", target="Notepad")
    runner.post("/a11y/capture")
    with pytest.raises(ConnectionLostError):
        await capture.click_by_ref("@e2")
    assert runner.acted == []


async def test_an_older_runner_is_connected_to_after_it_took_over(
    runner: FakeRunner, capture: RustBackendCapture
):
    await capture.connect()
    [own] = runner.own
    runner.become_older()
    assert await capture.connect()
    assert capture.is_shared
    assert sent_ids(runner, "/a11y/connect") == [None, own, None]
    assert await names(capture) == ["OK"]


async def test_a_newer_runner_ends_the_sharing(
    runner: FakeRunner, capture: RustBackendCapture
):
    runner.gives_own_connections = False
    assert await capture.connect()
    assert capture.is_shared
    runner.gives_own_connections = True
    assert await capture.connect()
    assert not capture.is_shared


async def test_leaving_ends_only_the_own_connection(
    runner: FakeRunner, capture: RustBackendCapture
):
    runner.post("/a11y/connect", target="Notepad")
    _, other = runner.post("/a11y/connect", target="Notepad", own_connection=True)
    await capture.connect()
    await capture.disconnect()
    await capture.disconnect()
    assert list(runner.own) == [other["connection_id"]]
    assert runner.shared.target == "Notepad"
    assert runner.paths().count("disconnect") == 1


async def test_leaving_does_not_wait_for_a_runner_that_hangs(
    runner: FakeRunner, capture: RustBackendCapture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(rust_backend, "_RELEASE_TIMEOUT_S", 0.05)
    await capture.connect()
    answer = threading.Event()
    waited: list[bool] = []
    runner.before["/a11y/disconnect"] = lambda: waited.append(answer.wait(10))
    await capture.disconnect()
    assert waited == [] and capture._session is None
    answer.set()
