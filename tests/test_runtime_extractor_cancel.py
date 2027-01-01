"""Cancelling an extraction leaves neither a browser, a driver nor a dev server."""

import asyncio
from types import SimpleNamespace

import pytest

from qontinui.extraction.hybrid.nextjs import NextJSExtractor
from qontinui.extraction.hybrid.tauri_typescript import TauriTypeScriptExtractor
from qontinui.extraction.runtime.playwright.extractor import PlaywrightExtractor
from qontinui.extraction.runtime.tauri import extractor as tauri
from qontinui.extraction.runtime.tauri.extractor import TauriExtractor
from qontinui.extraction.web.playwright_driver import running_driver
from qontinui.util.cancellation import finish_even_if_cancelled


async def _cancel_at(started: asyncio.Event, coroutine) -> None:
    task = asyncio.create_task(coroutine)
    await asyncio.wait_for(started.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def _blocking(started: asyncio.Event):
    async def block(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    return block


def _record(calls: list, name: str):
    async def call(*args, **kwargs):
        calls.append(name)

    return call


def test_a_cancelled_extraction_disconnects(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

    async def run():
        started = asyncio.Event()
        extractor = PlaywrightExtractor()

        async def connect(target):
            extractor.is_connected = True

        monkeypatch.setattr(extractor, "connect", connect)
        monkeypatch.setattr(extractor, "extract_current_state", _blocking(started))
        monkeypatch.setattr(extractor, "disconnect", _record(calls, "disconnect"))

        target = SimpleNamespace(url="http://localhost:1")
        await _cancel_at(started, extractor.extract(target))

    asyncio.run(run())

    assert calls == ["disconnect"]


def test_a_cancelled_connect_closes_the_browser(monkeypatch):
    calls: list[str] = []

    async def run():
        started = asyncio.Event()
        extractor = PlaywrightExtractor()
        playwright = SimpleNamespace(
            chromium=SimpleNamespace(launch=_blocking(started)),
            stop=_record(calls, "stop"),
        )

        async def start():
            return playwright

        monkeypatch.setattr(
            "qontinui.extraction.runtime.playwright.extractor.async_playwright",
            lambda: SimpleNamespace(start=start),
        )
        await _cancel_at(started, extractor.connect(SimpleNamespace(url="http://localhost:1")))

    asyncio.run(run())

    assert calls == ["stop"]


@pytest.mark.parametrize("waiting_for", ["_start_dev_server", "_wait_for_server"])
def test_a_cancelled_tauri_connect_stops_the_server(monkeypatch, waiting_for):
    calls: list[object] = []
    monkeypatch.setattr(tauri, "stop_process_tree", calls.append)

    async def run():
        started = asyncio.Event()
        extractor = TauriExtractor()
        extractor.dev_process = "server"
        for name in ("_start_dev_server", "_wait_for_server"):
            monkeypatch.setattr(extractor, name, _record([], name))
        monkeypatch.setattr(extractor, waiting_for, _blocking(started))

        target = SimpleNamespace(
            tauri_config_path=None,
            app_dev_command="serve",
            url="http://localhost:1",
            tauri_mocks={},
        )
        await _cancel_at(started, extractor.connect(target))

    asyncio.run(run())

    assert calls == ["server"]


def test_a_tauri_connect_that_fails_after_the_browser_opened_closes_it(monkeypatch):
    calls: list[str] = []

    async def connect(self, target):
        self.page = SimpleNamespace(
            add_init_script=_fail, close=_record(calls, "page closed")
        )
        await self._prepare_page(self.page)

    async def _fail(script):
        raise RuntimeError("the page is gone")

    monkeypatch.setattr(PlaywrightExtractor, "connect", connect)
    extractor = TauriExtractor()
    monkeypatch.setattr(extractor, "_generate_mock_script", lambda target: "script")
    target = SimpleNamespace(tauri_config_path=None, app_dev_command=None, url=None)

    with pytest.raises(ConnectionError):
        asyncio.run(extractor.connect(target))

    assert calls == ["page closed"]


def _slow(started: asyncio.Event, calls: list, name: str):
    async def call():
        started.set()
        await asyncio.sleep(0.05)
        calls.append(name)

    return call


@pytest.mark.parametrize(
    "extractor_class", [PlaywrightExtractor, NextJSExtractor, TauriTypeScriptExtractor]
)
def test_a_cancellation_during_cleanup_still_closes_everything(extractor_class):
    calls: list[str] = []

    async def run():
        started = asyncio.Event()
        extractor = extractor_class()
        extractor.page = SimpleNamespace(close=_slow(started, calls, "page"))
        extractor.browser = SimpleNamespace(close=_record(calls, "browser"))
        extractor.playwright = SimpleNamespace(stop=_record(calls, "driver"))

        await _cancel_at(started, extractor._cleanup())

    asyncio.run(run())

    assert calls == ["page", "browser", "driver"]


@pytest.mark.parametrize(
    "module, extractor_class, connect",
    [
        ("runtime.playwright.extractor", PlaywrightExtractor, "connect"),
        ("hybrid.nextjs", NextJSExtractor, "_connect_playwright"),
        ("hybrid.tauri_typescript", TauriTypeScriptExtractor, "_connect_playwright"),
    ],
)
def test_a_driver_cancelled_while_starting_is_stopped(
    monkeypatch, module, extractor_class, connect
):
    calls: list[str] = []

    async def run():
        started = asyncio.Event()
        driver = SimpleNamespace(stop=_record(calls, "stop"))

        async def start():
            started.set()
            await asyncio.sleep(0.05)
            return driver

        monkeypatch.setattr(
            f"qontinui.extraction.{module}.async_playwright",
            lambda: SimpleNamespace(start=start),
        )
        extractor = extractor_class()

        async def connect_and_clean_up():
            try:
                await getattr(extractor, connect)(SimpleNamespace(url="http://localhost:1"))
            finally:
                await extractor._cleanup()

        await _cancel_at(started, connect_and_clean_up())

    asyncio.run(run())

    assert calls == ["stop"]


def test_a_step_that_fails_does_not_replace_the_cancellation():
    async def run():
        started = asyncio.Event()

        async def fail():
            started.set()
            await asyncio.sleep(0.05)
            raise RuntimeError("the browser is gone")

        await _cancel_at(started, finish_even_if_cancelled(fail()))

    asyncio.run(run())


def test_a_driver_of_a_block_cancelled_while_starting_is_stopped():
    calls: list[str] = []

    async def run():
        started = asyncio.Event()
        driver = SimpleNamespace(stop=_record(calls, "stop"))

        async def start():
            started.set()
            await asyncio.sleep(0.05)
            return driver

        async def use():
            async with running_driver(SimpleNamespace(start=start)):
                await asyncio.Event().wait()

        await _cancel_at(started, use())

    asyncio.run(run())

    assert calls == ["stop"]


def test_the_driver_of_a_block_is_stopped_when_the_block_fails():
    calls: list[str] = []
    driver = SimpleNamespace(stop=_record(calls, "stop"))

    async def start():
        return driver

    async def run():
        async with running_driver(SimpleNamespace(start=start)) as given:
            assert given is driver
            raise ValueError("no page")

    with pytest.raises(ValueError):
        asyncio.run(run())

    assert calls == ["stop"]
