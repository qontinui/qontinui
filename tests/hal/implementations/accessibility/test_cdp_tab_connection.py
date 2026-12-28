"""One capture on its own, connected to the tabs of a private Chromium."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import aiohttp
import pytest

from qontinui.hal.implementations.accessibility.cdp_capture import CDPAccessibilityCapture
from qontinui.hal.implementations.accessibility.cdp_pages import (
    ClosedTabError,
    UnclearTabError,
)
from tests.real_browser import RealBrowser, real_browser


@pytest.fixture(scope="module")
def browser(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RealBrowser]:
    with real_browser(tmp_path_factory.mktemp("profile")) as browser:
        yield browser


async def test_disconnect_forgets_the_tab(browser: RealBrowser):
    [shop] = browser.show(shop="")
    capture = CDPAccessibilityCapture()
    assert await capture.connect(port=browser.port)
    browser.pages["/bank"] = ""
    browser.open("/bank")
    browser.close(shop)
    with pytest.raises(ClosedTabError):
        await capture.connect(port=browser.port)
    await capture.disconnect()
    assert await capture.connect(port=browser.port)
    await capture.disconnect()


async def test_another_wish_does_not_come_back_to_the_last_tab(browser: RealBrowser):
    shop, bank = browser.show(shop="", bank="")
    capture = CDPAccessibilityCapture()
    for wanted, tab in (("/shop", shop), ("/bank", bank)):
        assert await capture.connect(wanted, port=browser.port)
        assert str(capture._ws_url).endswith(tab)
    await capture.disconnect()


async def test_a_capture_goes_to_the_tab_that_another_one_chose(browser: RealBrowser):
    [shop] = browser.show(shop="")
    first, second = CDPAccessibilityCapture(), CDPAccessibilityCapture()
    assert await first.connect(port=browser.port)
    assert first.tab_id == shop
    browser.pages["/bank"] = ""
    browser.open("/bank")
    second.tab_id = first.tab_id
    # The host as it was not written before
    assert await second.connect(host="127.0.0.1", port=browser.port)
    assert second.tab_id == shop

    browser.close(shop)
    await second.disconnect()
    assert second.tab_id is None
    second.tab_id = shop
    with pytest.raises(ClosedTabError):
        await second.connect(port=browser.port)
    assert second.tab_id == shop
    second.may_replace_tab = True
    assert await second.connect(port=browser.port)
    assert second.tab_id != shop
    await first.disconnect()
    await second.disconnect()


async def test_an_unclear_choice_leaves_no_session_open(
    browser: RealBrowser, monkeypatch: pytest.MonkeyPatch
):
    opened: list[aiohttp.ClientSession] = []

    class Session(aiohttp.ClientSession):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            opened.append(self)

    monkeypatch.setattr(aiohttp, "ClientSession", Session)
    browser.show(shop="", bank="")
    with pytest.raises(UnclearTabError):
        await CDPAccessibilityCapture().connect(port=browser.port)
    assert [session.closed for session in opened] == [True]
