"""A private headless Chromium with several tabs, and a server for the pages in them."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import time
import urllib.request
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from playwright.async_api import Browser, async_playwright
from playwright.sync_api import sync_playwright


class RealBrowser:
    def __init__(self, port: int, web: ThreadingHTTPServer) -> None:
        self.port = port
        self._web = web
        # The HTML by path, as "/shop"
        self.pages: dict[str, str] = {}
        # The paths that the browser asked for, with why it did
        self.asked: list[tuple[str, str | None]] = []

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self._web.server_port}{path}"

    def _devtools(self, path: str, method: str = "GET") -> bytes:
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/json{path}", method=method)
        with urllib.request.urlopen(request, timeout=30) as answer:
            return bytes(answer.read())

    def tabs(self) -> dict[str, dict[str, Any]]:
        targets = json.loads(self._devtools(""))
        return {target["id"]: target for target in targets if target["type"] == "page"}

    def open(self, path: str) -> str:
        """Open a tab, and get its id once it shows the page."""
        opened = json.loads(self._devtools(f"/new?{self.url(path).replace('#', '%23')}", "PUT"))[
            "id"
        ]
        self.wait_until(lambda: self.tabs()[opened]["title"] == path.partition("#")[0])
        return str(opened)

    def close(self, tab: str) -> None:
        self._devtools(f"/close/{tab}")
        self.wait_until(lambda: tab not in self.tabs())

    def show(self, also: dict[str, str] | None = None, **pages: str) -> list[str]:
        """Have these pages in tabs of their own, and no others open."""
        before = self.tabs()
        self.pages = {f"/{name}": html for name, html in pages.items()} | (also or {})
        opened = [self.open(f"/{name}") for name in pages]
        for tab in before:
            self.close(tab)
        return opened

    def wait_until(self, is_so: Any) -> None:
        end = time.monotonic() + 30
        while not is_so():
            assert time.monotonic() < end, "The browser did not get there"
            time.sleep(0.05)


def chosen_port(profile: Path) -> int | None:
    """Get the port that a browser chose for its devtools, once it has written it down."""
    try:
        port, ended, _ = (profile / "DevToolsActivePort").read_text().partition("\n")
    except (FileNotFoundError, PermissionError):
        return None  # Windows lets no one read it while it is being written
    return int(port) if ended else None


@asynccontextmanager
async def playwright_browser() -> AsyncIterator[tuple[Browser, int]]:
    """Run a browser of Playwright, which has no tab yet, and get its port for devtools too.

    The browser chooses the port: one that is chosen here can be taken before it starts.
    """
    # It tells its command line, which has the folder of its profile, only to automation
    options = ["--remote-debugging-port=0", "--enable-automation"]
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(args=options)
        try:
            session = await browser.new_browser_cdp_session()
            command_line = await session.send("Browser.getBrowserCommandLine")
            await session.detach()
            [profile] = [
                Path(argument.partition("=")[2])
                for argument in command_line["arguments"]
                if argument.startswith("--user-data-dir=")
            ]
            end = time.monotonic() + 60
            while (port := chosen_port(profile)) is None:
                assert time.monotonic() < end, "The browser did not write down its port"
                await asyncio.sleep(0.05)
            yield browser, port
        finally:
            await browser.close()


@contextmanager
def real_browser(profile: Path) -> Iterator[RealBrowser]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            browser.asked.append((self.path, self.headers["Sec-Purpose"]))
            html = browser.pages.get(self.path)
            self.send_response(200 if html is not None else 404)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            title = f"<!doctype html><title>{self.path}</title>"
            self.wfile.write(f"{title}{html}".encode())

        def log_message(self, *_args: Any) -> None:
            pass

    with sync_playwright() as playwright:
        program = playwright.chromium.executable_path
    errors = profile / "stderr.txt"
    with errors.open("wb") as stderr:
        process = subprocess.Popen(
            [
                program,
                "--headless",
                "--no-sandbox",
                "--no-first-run",
                "--remote-debugging-port=0",
                f"--user-data-dir={profile}",
            ],
            stderr=stderr,
        )
    web = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    try:
        end = time.monotonic() + 60
        while (port := chosen_port(profile)) is None:
            is_starting = process.poll() is None and time.monotonic() < end
            assert is_starting, f"No browser: {errors.read_text(errors='replace')[-2000:]}"
            time.sleep(0.1)
        browser = RealBrowser(port, web)
        # It answers before it has opened its first tab, which show() has to close
        browser.wait_until(browser.tabs)
        yield browser
    finally:
        web.shutdown()
        web.server_close()
        process.terminate()
        process.wait(30)
