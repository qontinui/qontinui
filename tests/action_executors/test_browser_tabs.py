"""Accessibility targets reach the browser tab that is meant.

The tabs are those of a private Chromium. Every action has an event loop of its own, as
in the JSON runner.
"""

from __future__ import annotations

import asyncio
import dataclasses
import gc
import logging
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest

from qontinui.action_executors import DelegatingActionExecutor
from qontinui.config import Action
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.config.models.targets import AccessibilityTarget
from qontinui.hal import config as hal_config
from qontinui.hal import initialization
from qontinui.hal.config import HALConfig
from qontinui.hal.implementations.accessibility.cdp_capture import CDPAccessibilityCapture
from qontinui.hal.implementations.accessibility.rust_backend import RustBackendCapture
from qontinui.hal.services.accessibility_session import AccessibilitySession
from qontinui.hal.services.chosen_tabs import ChosenTabs, TabKey
from qontinui.mock.mock_mode_manager import MockModeManager
from tests.real_browser import RealBrowser, real_browser

SHOP = "<button>Shop</button>"
BANK = "<button>Bank</button>"
WAIT = {"searchOptions": {"timeout": 20_000, "polling": {"interval": 100}}}


class Run:
    """Actions on the pages of one browser, by one executor."""

    def __init__(self, browser: RealBrowser) -> None:
        self.browser = browser
        self.executor = DelegatingActionExecutor(
            SimpleNamespace(workflows=[], state_map={}, states=[])
        )

    def error(self, action: str, name: str, page: str | None = None, **config: Any) -> str | None:
        """Run an action, and get why it failed or None."""
        target = {"type": "accessibility", "cdpPort": self.browser.port, "name": name}
        if page is not None:
            target["cdpPageUrl"] = page
        target |= config.pop("target", {})
        action_ = Action(id="a", type=action, config={"target": target, **config})
        outcome = asyncio.run(self.executor.run_action(action_))
        return None if outcome.success else str(outcome.error)

    def finds(self, name: str, page: str | None = None, **target: Any) -> bool:
        return self.error("FIND", name, page, target=target) is None

    def close(self, tab: str) -> None:
        """Close a tab, and wait until the session has noticed that."""
        self.browser.close(tab)
        self.notice_closed()

    def notice_closed(self) -> None:
        """Wait until the session has noticed which of its tabs are closed."""
        tabs = self.browser.tabs()
        session = self.executor.context.accessibility
        captures: list[Any] = [s.capture for s in session._sources.values()] if session else []
        for capture in captures:
            if capture.tab_id not in tabs:
                self.browser.wait_until(lambda c=capture: not c.is_connected())

    def lose_connections(self) -> None:
        session = self.executor.context.accessibility
        assert session is not None and session._loop is not None
        for source in session._sources.values():
            closing = source.capture._cdp._socket.close()  # type: ignore[attr-defined]
            asyncio.run_coroutine_threadsafe(closing, session._loop).result(10)
            self.browser.wait_until(lambda s=source: not s.capture.is_connected())


@pytest.fixture
def run(browser: RealBrowser, monkeypatch: pytest.MonkeyPatch) -> Iterator[Run]:
    use(monkeypatch, HALConfig(accessibility_backend="none"))
    monkeypatch.setattr(MockModeManager, "_mock_mode", False)
    monkeypatch.setattr(MockModeManager, "_initialized", True)
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", False)
    monkeypatch.setenv("QONTINUI_ACTION_SPEED_PROFILE", "fast")
    run = Run(browser)
    yield run
    run.executor.close()


def use(monkeypatch: pytest.MonkeyPatch, config: HALConfig) -> None:
    monkeypatch.setattr(hal_config, "_config", config)


def lists(error: str | None, *addresses: str) -> bool:
    assert error is not None
    listed = error.partition("Open tabs:")[2].split()
    return sorted(listed) == sorted(addresses)


def test_the_exact_address_wins(run: Run, browser: RealBrowser):
    browser.show(**{"shop": SHOP, "shop/cart": BANK})
    assert run.finds("Shop", browser.url("/shop"))
    assert not run.finds("Bank", browser.url("/shop"))


def test_an_address_in_no_tab_fails_and_lists_the_tabs(run: Run, browser: RealBrowser):
    browser.show(shop=SHOP, bank=BANK)
    error = run.error("FIND", "Shop", "/news")
    assert error and "No open browser tab has '/news' in its address" in error
    assert lists(error, browser.url("/shop"), browser.url("/bank"))


@pytest.mark.parametrize("page", ["127.0.0.1", "/shop", None])
@pytest.mark.parametrize("action", ["FIND", "VANISH"])
def test_several_tabs_fail_at_once_and_are_listed(
    run: Run, browser: RealBrowser, page: str | None, action: str
):
    browser.show(shop=SHOP)
    browser.open("/shop")
    if page == "/shop":
        page = browser.url(page)  # two tabs have exactly this address
    waited: list[float] = []
    run.executor.context.time = SimpleNamespace(  # type: ignore[assignment]
        wait=lambda seconds, *_: waited.append(seconds) or True,
        now=run.executor.context.time.now,
    )
    wait: dict[str, Any] = {"maxWaitTime": 5000} if action == "VANISH" else WAIT
    error = run.error(action, "Gone", page, **wait)
    assert lists(error, *[browser.url("/shop")] * 2)
    assert waited == []


def test_one_tab_needs_no_address(run: Run, browser: RealBrowser):
    browser.show(shop=SHOP)
    assert run.finds("Shop")


def test_a_page_loaded_in_advance_is_no_tab(run: Run, browser: RealBrowser):
    rules = '{"prerender": [{"urls": ["/bank"], "eagerness": "immediate"}]}'
    browser.asked.clear()
    page = f"{SHOP}<a href='/bank'>Pay</a><script type=speculationrules>{rules}</script>"
    [tab] = browser.show(shop=page, also={"/bank": BANK})
    browser.wait_until(
        lambda: any(p == "/bank" and "prerender" in (why or "") for p, why in browser.asked)
    )
    assert run.finds("Shop")
    assert run.error("CLICK", "Pay") is None
    browser.wait_until(lambda: browser.tabs()[tab]["title"] == "/bank")
    assert run.finds("Bank")


def test_the_tab_stays_the_same_when_it_shows_another_page(run: Run, browser: RealBrowser):
    browser.show(shop="<a href='/bank'>Pay</a>", also={"/bank": BANK})
    assert run.finds("Pay", "/shop")
    assert run.error("CLICK", "Pay", "/shop") is None
    browser.wait_until(lambda: [t["title"] for t in browser.tabs().values()] == ["/bank"])
    browser.open("/shop")
    assert run.finds("Bank", "/shop")


def test_a_popup_changes_nothing(run: Run, browser: RealBrowser):
    browser.show(shop=f"{SHOP}<a href='/bank' target=_blank>Pay</a>")
    browser.pages["/bank"] = BANK
    assert run.error("CLICK", "Pay") is None
    browser.wait_until(lambda: len(browser.tabs()) == 2)
    assert run.finds("Shop")
    assert not run.finds("Bank")
    run.lose_connections()
    assert run.finds("Shop")


def test_two_tabs_keep_their_own_snapshots(run: Run, browser: RealBrowser):
    browser.show(shop=SHOP, bank=BANK)
    assert run.finds("Shop", "/shop")
    assert run.finds("Bank", "/bank")
    assert run.finds("Shop", "/shop", captureFirst=False)
    assert not run.finds("Bank", "/shop", captureFirst=False)
    assert run.finds("Bank", "/bank", captureFirst=False)


def test_the_address_alone_selects_the_browser(
    run: Run, browser: RealBrowser, monkeypatch: pytest.MonkeyPatch
):
    browser.show(shop=SHOP, bank=BANK)
    use(
        monkeypatch,
        HALConfig(accessibility_backend="none", accessibility_cdp_port=browser.port),
    )
    target = {"type": "accessibility", "name": "Shop", "cdpPageUrl": "/shop"}
    action = Action(id="a", type="FIND", config={"target": target})
    assert asyncio.run(run.executor.execute_action(action))


@pytest.mark.parametrize("backend", ["cdp", "auto"])
def test_the_configuration_can_name_the_tab(
    run: Run, browser: RealBrowser, monkeypatch: pytest.MonkeyPatch, backend: str
):
    async def is_available(**_options: Any) -> bool:
        return False

    # Nowhere but there does "auto" come to the browser
    monkeypatch.setattr(initialization, "_detect_platform", lambda _config: "macos")
    monkeypatch.setattr(RustBackendCapture, "is_runner_available", is_available)
    browser.show(shop=SHOP, bank=BANK)
    config = HALConfig(
        accessibility_backend=backend,
        accessibility_cdp_port=browser.port,
        accessibility_cdp_page_url="/shop",
    )
    use(monkeypatch, config)
    action = Action(
        id="a", type="FIND", config={"target": {"type": "accessibility", "name": "Shop"}}
    )
    assert asyncio.run(run.executor.execute_action(action))
    # A target that names only the port, and one that names another tab
    use(monkeypatch, dataclasses.replace(config, accessibility_cdp_port=1))
    assert run.finds("Shop")
    assert run.finds("Bank", "/bank")


@pytest.mark.parametrize("page", [None, "/shop"])
@pytest.mark.parametrize("fails_first", [False, True])
def test_a_lost_connection_comes_back_to_the_same_tab(
    run: Run,
    browser: RealBrowser,
    monkeypatch: pytest.MonkeyPatch,
    page: str | None,
    fails_first: bool,
):
    browser.show(shop="<a href='/bank'>Pay</a>", also={"/bank": BANK})
    assert run.error("CLICK", "Pay", page) is None
    browser.wait_until(lambda: [t["title"] for t in browser.tabs().values()] == ["/bank"])
    browser.open("/shop")
    assert run.finds("Bank", page)
    run.lose_connections()
    if fails_first:
        with monkeypatch.context() as unreachable:
            unreachable.setattr(aiohttp.ClientSession, "get", lambda *_: 1 / 0)
            assert "Could not connect" in str(run.error("FIND", "Bank", page))
    assert run.finds("Bank", page)


CLOSED = "The browser tab that was used is closed. Open tabs:"


def replace_tab(run: Run, tab: str) -> None:
    """Have another tab in place of the one that shows the shop."""
    run.browser.pages["/bank"] = BANK
    run.browser.open("/bank")
    run.close(tab)


def test_without_an_address_the_action_after_the_one_that_failed_chooses_again(
    run: Run, browser: RealBrowser
):
    [shop] = browser.show(shop=SHOP)
    assert run.finds("Shop")
    replace_tab(run, shop)
    waited: list[float] = []
    clock = run.executor.context.time
    run.executor.context.time = SimpleNamespace(  # type: ignore[assignment]
        wait=lambda seconds, *_: waited.append(seconds) or True, now=clock.now
    )
    error = run.error("FIND", "Bank", **WAIT)
    run.executor.context.time = clock
    assert error and CLOSED in error and lists(error, browser.url("/bank"))
    assert waited == []
    assert run.finds("Bank")
    # From here on that is the tab that is meant
    shop = browser.open("/shop")
    assert run.finds("Bank")
    [bank] = browser.tabs().keys() - {shop}
    run.close(bank)
    assert CLOSED in str(run.error("FIND", "Shop"))
    assert run.finds("Shop")


def key(browser: RealBrowser, page: str | None = None, host: str = "localhost") -> TabKey:
    return "cdp", host, browser.port, page


def test_a_session_and_a_capture_outside_it_use_one_tab(run: Run, browser: RealBrowser):
    tabs = ChosenTabs()
    run.executor.context.accessibility = AccessibilitySession(tabs)
    [shop] = browser.show(shop=SHOP)
    # Chosen outside the session, which goes there although several tabs are open now
    tabs.set(key(browser), shop)
    browser.pages["/bank"] = BANK
    bank = browser.open("/bank")
    assert run.finds("Shop")
    # Chosen by the session, for a capture outside it
    assert run.finds("Bank", "/bank")
    assert tabs.get(key(browser, "/bank")) == bank

    # Whoever finds the tab closed, the next action chooses again. VANISH does not
    run.close(shop)
    assert CLOSED in str(run.error("FIND", "Bank"))
    assert tabs.was_closed(key(browser))
    assert run.finds("Bank")
    assert tabs.get(key(browser)) == bank and not tabs.was_closed(key(browser))
    browser.open("/shop")
    run.close(bank)
    # Of a tab that is not in use any more
    tabs.note_closed(key(browser), shop)
    assert CLOSED in str(run.error("FIND", "Shop"))
    assert CLOSED in str(run.error("VANISH", "Bank", maxWaitTime=300))
    assert run.finds("Shop")


@pytest.fixture(params=["two sessions", "one session"])
def two_runs(
    run: Run, browser: RealBrowser, request: pytest.FixtureRequest
) -> Iterator[tuple[Run, Run]]:
    """Two executors that share the tabs in use, or their whole session."""
    other = Run(browser)
    tabs = ChosenTabs()
    session = AccessibilitySession(tabs)
    run.executor.context.accessibility = other.executor.context.accessibility = session
    if request.param == "two sessions":
        other.executor.context.accessibility = AccessibilitySession(tabs)
    yield run, other
    other.executor.close()


def meanwhile(run: Run, work: Any) -> list[float]:
    """Do this while an action first waits, on a thread that has no event loop."""
    waited: list[float] = []

    def wait(seconds: float, *_: Any) -> bool:
        waited.append(seconds)
        if len(waited) == 1:
            with ThreadPoolExecutor() as pool:
                pool.submit(work).result()
        return True

    clock = SimpleNamespace(wait=wait, now=run.executor.context.time.now)
    run.executor.context.time = run.executor.time_wrapper = clock  # type: ignore[assignment]
    return waited


@pytest.mark.parametrize("options", [{}, {"searchOptions": {"minMatches": 1}}])
@pytest.mark.parametrize("page", [None, "127.0.0.1"])
def test_nothing_has_vanished_because_another_session_chose_a_new_tab(
    two_runs: tuple[Run, Run], browser: RealBrowser, page: str | None, options: dict[str, Any]
):
    run, other = two_runs
    [shop] = browser.show(shop=SHOP)

    def choose_again() -> None:
        replace_tab(run, shop)
        if page is None:
            assert CLOSED in str(other.error("FIND", "Bank"))
        assert other.finds("Bank", page)

    waited = meanwhile(run, choose_again)
    error = run.error("VANISH", "Shop", page, target=options, maxWaitTime=60_000)
    assert CLOSED in str(error)
    assert waited
    # The next one looks in the tab that is in use by then
    assert run.error("VANISH", "Shop", page) is None


@pytest.mark.parametrize("closes", ["before", "between"])
def test_retries_stay_in_their_tab_when_another_session_chose_a_new_one(
    two_runs: tuple[Run, Run], browser: RealBrowser, closes: str
):
    """``closes``: the tab closes before the action, or after its first attempt."""
    run, other = two_runs
    [shop] = browser.show(shop=SHOP)
    assert run.finds("Shop") and other.finds("Shop")
    if closes == "before":
        replace_tab(run, shop)

    def choose_again() -> None:
        if closes == "between":
            replace_tab(run, shop)
            assert CLOSED in str(other.error("FIND", "Bank"))
        assert other.finds("Bank")

    waited = meanwhile(run, choose_again)
    target = {"type": "accessibility", "cdpPort": browser.port, "name": "Bank"}
    action = Action(id="a", type="CLICK", config={"target": target}, execution={"retryCount": 2})
    assert CLOSED in str(asyncio.run(run.executor.run_action(action)).error)
    assert waited
    assert run.finds("Bank")


def test_browsers_on_one_port_of_two_addresses_are_kept_apart(
    run: Run, browser: RealBrowser, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Chromium listens on [::1] when the port is in use on 127.0.0.1."""
    first, second = {"cdpHost": "127.0.0.1"}, {"cdpHost": "[::1]"}
    with real_browser(tmp_path) as at_ipv6:
        get = aiohttp.ClientSession.get

        def reach(session: aiohttp.ClientSession, url: str, **options: Any) -> Any:
            there = f"http://[::1]:{browser.port}/"
            return get(session, url.replace(there, f"http://127.0.0.1:{at_ipv6.port}/"), **options)

        monkeypatch.setattr(aiohttp.ClientSession, "get", reach)
        browser.show(shop=SHOP)
        at_ipv6.show(bank=BANK)
        assert run.finds("Shop", **first)
        assert run.finds("Bank", **second)
        # Each has a second tab now, and is connected to again
        browser.pages["/other"] = at_ipv6.pages["/other"] = "<button>Other</button>"
        browser.open("/other")
        at_ipv6.open("/other")
        run.lose_connections()
        assert run.finds("Shop", **first)
        assert run.finds("Bank", **second)
        for name, host in (("Shop", first), ("Bank", second)):
            assert "still there" in str(run.error("VANISH", name, target=host, maxWaitTime=0))


def test_a_closed_tab_is_given_up_for_each_way_to_write_the_host(run: Run, browser: RealBrowser):
    [shop] = browser.show(shop=SHOP)
    hosts: list[dict[str, Any]] = [{"cdpHost": "localhost"}, {"cdpHost": "127.0.0.1"}]
    assert all(run.finds("Shop", **host) for host in hosts)
    replace_tab(run, shop)
    for host in hosts:
        assert CLOSED in str(run.error("FIND", "Bank", target=host))
    assert run.finds("Bank", **hosts[1])
    assert CLOSED in str(run.error("VANISH", "Shop", target=hosts[0], maxWaitTime=300))


@pytest.mark.parametrize("is_reused", [False, True])
def test_a_repeated_attempt_does_not_go_to_another_tab_but_the_next_action_does(
    run: Run, browser: RealBrowser, is_reused: bool
):
    [shop] = browser.show(shop=SHOP)
    assert run.finds("Shop")
    replace_tab(run, shop)
    target: Any = {"type": "accessibility", "cdpPort": browser.port, "name": "Bank"}
    if is_reused:
        target = AccessibilityTarget.model_validate(target)
    action = Action(id="a", type="FIND", config={"target": target}, execution={"retryCount": 2})
    assert CLOSED in str(asyncio.run(run.executor.run_action(action)).error)
    assert asyncio.run(run.executor.execute_action(action))


def test_a_session_forgets_the_actions_that_are_over(run: Run, browser: RealBrowser):
    """A later target can get the id of one that is gone, and is another action."""
    browser.show(shop=SHOP)
    for _ in range(3):
        assert run.finds("Shop")
    gc.collect()
    session = run.executor.context.accessibility
    assert session is not None
    # The last result still holds the last target
    assert len(session._first_tabs) == 1


def test_a_popup_can_open_again_under_its_address(
    run: Run, browser: RealBrowser, caplog: pytest.LogCaptureFixture
):
    browser.show(shop="<a href='/pop?s3cret' target=_blank rel=opener>Pay</a>")
    browser.pages["/pop?s3cret"] = "<button onclick='window.close()'>Confirm</button>"
    for _ in range(3):
        assert run.error("CLICK", "Pay", "/shop") is None
        assert run.error("CLICK", "Confirm", "/pop", target=WAIT) is None
        browser.wait_until(lambda: len(browser.tabs()) == 1)
        run.notice_closed()
    warnings = [r.getMessage() for r in caplog.records if "is closed" in r.getMessage()]
    address = browser.url("/pop?…")
    assert warnings == [f"The browser tab that was used is closed; going on in {address}"] * 2


@pytest.mark.parametrize("page", [None, "127.0.0.1"])
def test_nothing_has_vanished_because_its_tab_was_closed(
    run: Run, browser: RealBrowser, page: str | None
):
    [shop] = browser.show(shop=SHOP)
    assert run.finds("Shop", page)
    replace_tab(run, shop)

    def vanish() -> str | None:
        return run.error("VANISH", "Shop", page, maxWaitTime=300)

    for _ in range(2):
        assert CLOSED in str(vanish())
    if page is None:
        assert CLOSED in str(run.error("FIND", "Bank"))
        assert CLOSED in str(vanish())
    # An action that finds several tabs has not chosen one either
    second = browser.open("/bank")
    unclear = str(run.error("FIND", "Bank", page))
    assert ("2 open browser tabs match" if page else "Several browser tabs") in unclear
    browser.close(second)
    assert CLOSED in str(vanish())
    assert run.finds("Bank", page)
    assert vanish() is None


def test_nothing_has_vanished_from_a_popup_that_nobody_has_read(run: Run, browser: RealBrowser):
    _shop, popup = browser.show(shop=SHOP, pop="<button>Confirm</button>")
    assert run.finds("Confirm", "/pop")
    run.close(popup)
    browser.pages["/pop"] = "<button>Later</button>"
    browser.open("/pop")
    for _ in range(2):
        assert CLOSED in str(run.error("VANISH", "Confirm", "/pop", maxWaitTime=300))
    assert run.finds("Later", "/pop")
    assert run.error("VANISH", "Confirm", "/pop", maxWaitTime=5000) is None


@pytest.mark.parametrize("page", [None, "127.0.0.1"])
def test_nothing_has_vanished_from_a_tab_that_closed_before_it_was_read(
    run: Run, browser: RealBrowser, monkeypatch: pytest.MonkeyPatch, page: str | None
):
    [shop] = browser.show(shop=SHOP)
    read = CDPAccessibilityCapture.capture_tree
    refused: list[bool] = []

    async def refuse_first(capture: CDPAccessibilityCapture, *args: Any) -> Any:
        if refused:
            return await read(capture, *args)
        refused.append(capture.is_connected())
        raise RuntimeError("The page is being replaced")

    monkeypatch.setattr(CDPAccessibilityCapture, "capture_tree", refuse_first)
    error = run.error("VANISH", "Shop", page, maxWaitTime=0)
    assert "being replaced" in str(error) and refused == [True]
    replace_tab(run, shop)
    session = run.executor.context.accessibility
    assert session is not None
    browser.wait_until(lambda: not any(s.capture.is_connected() for s in session._sources.values()))
    for _ in range(2):
        assert CLOSED in str(run.error("VANISH", "Shop", page, maxWaitTime=5000))


@pytest.mark.parametrize("was_used", [False, True])
def test_find_waits_for_the_tab_to_open(run: Run, browser: RealBrowser, was_used: bool):
    shop, _bank = browser.show(shop=SHOP, bank=BANK)
    if was_used:
        assert run.finds("Shop", "/shop")
    run.close(shop)
    opening = threading.Timer(1.5, browser.open, ["/shop"])
    opening.start()
    assert run.error("FIND", "Shop", "/shop", **WAIT) is None
    opening.join()


@pytest.mark.parametrize("comes_later", [False, True])
def test_a_tab_that_closes_while_it_is_connected_to_is_chosen_again(
    run: Run, browser: RealBrowser, monkeypatch: pytest.MonkeyPatch, comes_later: bool
):
    shop, _bank = browser.show(shop=BANK, bank=BANK)
    browser.pages["/shop"] = SHOP
    attached: list[str] = []
    attach = aiohttp.ClientSession.ws_connect
    opening = threading.Timer(1, browser.open, ["/shop"])

    def close_first(session: aiohttp.ClientSession, url: str, **options: Any) -> Any:
        attached.append(url)
        if len(attached) == 1:
            browser.close(shop)
            opening.start() if comes_later else browser.open("/shop")
        return attach(session, url, **options)

    monkeypatch.setattr(aiohttp.ClientSession, "ws_connect", close_first)
    # Only a tab that opens later needs the time to wait
    try:
        assert run.error("FIND", "Shop", "/shop", **(WAIT if comes_later else {})) is None
    finally:
        opening.cancel()
    assert len(attached) == 2


def test_find_reads_a_tab_that_a_click_opened(run: Run, browser: RealBrowser):
    browser.show(shop="<a href='/bank' target=_blank>Pay</a>")
    browser.pages["/bank"] = BANK
    assert run.error("CLICK", "Pay", "/shop") is None
    assert run.error("FIND", "Bank", "/bank", **WAIT) is None


def test_nothing_has_vanished_from_a_tab_that_is_not_open(run: Run, browser: RealBrowser):
    browser.show(shop=SHOP, bank=BANK)
    error = run.error("VANISH", "Gone", "/news", maxWaitTime=300)
    assert lists(error, browser.url("/shop"), browser.url("/bank"))
    assert run.error("VANISH", "Gone", "/shop", maxWaitTime=5000) is None


@pytest.mark.parametrize(
    "wanted",
    [
        None,
        "/reset",
        "/news?token=s3cret-c",
        "/news;id=s3cret-c",
        "token=s3cret",
        "s3cret-c",
        "id=s3cret-c&next=https://a.test/",
    ],
)
def test_secrets_in_addresses_are_told_to_nobody(
    run: Run,
    browser: RealBrowser,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    wanted: str | None,
):
    """Not in the error, nor in the action event on stdout, nor in the log."""
    query, fragment = "/reset?token=s3cret-a", "/reset#token=s3cret-b"
    browser.show(shop=SHOP, also={query: SHOP, "/reset": BANK})
    browser.open(query)
    browser.open(fragment)
    caplog.set_level(logging.DEBUG)
    error = run.error("FIND", "Shop", wanted)
    assert lists(error, *map(browser.url, ("/shop", "/reset?…", "/reset#…")))
    # Connecting is logged
    assert run.finds("Shop", "/reset?")
    assert run.finds("Bank", "/reset#")
    assert f"Connected to CDP: {browser.url('/reset?…')}" in caplog.text
    assert f"Connected to CDP: {browser.url('/reset#…')}" in caplog.text
    written = capfd.readouterr()
    assert '"event": "action_execution"' in written.out and "Open tabs" in written.out
    for text in (str(error), written.out, written.err, caplog.text):
        assert "s3cret" not in text
