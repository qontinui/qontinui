"""One browser page over the Chrome DevTools Protocol, with all its processes.

Chromium runs a frame of another site in a process of its own. The browser answers for
each of these processes in a session of its own, over the page's one socket.
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Frames of other sites attach by themselves, now and later. Workers do not: being
# attached would keep a service worker running.
_ATTACH_FRAMES = {
    "autoAttach": True,
    "waitForDebuggerOnStart": False,
    "flatten": True,
    "filter": [{"type": "iframe"}],
}


# How long a command may take. A page can be large; a frame that takes this long is
# taken for dead, so that it does not hold up the page.
_PAGE_ANSWERS_S = 30.0
_FRAME_ANSWERS_S = 10.0
# How long a frame may take to be read, at first and at most. A frame with 6000 nodes
# took 0.3 s on a busy computer, one with 30000 took 2 s.
_READ_S = 3.0
_LONGEST_READ_S = 30.0
# How long to wait before asking a frame again that refused
_ASK_AGAIN_S = 0.2

_SILENT = "The frame does not answer"
_LOST = "The CDP connection was lost"
_GONE = "The frame is gone, or now shows another site"


class CdpError(RuntimeError):
    """The browser answered a command with an error."""


@dataclass(eq=False)
class CdpSession:
    """The commands of one process: the page's own, or that of a frame of another site."""

    id: str | None = None
    # The frame at the top of this process; None for the page
    frame_id: str | None = None
    # The session that shows the <iframe> element of the frame
    parent: "CdpSession | None" = None
    is_ready: bool = False
    # Whether the last command was not answered in time, and none was since
    is_silent: bool = False
    # How long reading it may take. Grows for a frame that is slow and not dead.
    read_limit: float = field(default_factory=lambda: _READ_S)
    # Sets the session up, or waits until it answers again
    reviving: "asyncio.Task[None] | None" = field(default=None, repr=False)

    def allow_for(self, seconds: float) -> None:
        """Let the next read take twice as long as one that took this long.

        After a quicker one the limit falls by half at most, as the next may be slow.
        """
        limit = max(_READ_S, 2 * seconds, self.read_limit / 2)
        self.read_limit = min(limit, _LONGEST_READ_S)

    @property
    def is_answering(self) -> bool:
        """Whether neither this frame nor one around it is silent."""
        return not self.is_silent and (self.parent is None or self.parent.is_answering)


@dataclass
class _Pending:
    answer: "asyncio.Future[dict[str, Any]]"
    session: CdpSession
    method: str


class CdpConnection:
    """The socket of one page, the sessions on it, and the answers that are due."""

    def __init__(self, socket: Any) -> None:
        """Take over an open aiohttp WebSocket. Needs start() before the first command."""
        self._socket = socket
        self._receiving: asyncio.Task[None] | None = None
        self._telling: set[asyncio.Task[None]] = set()
        self._last_id = 0
        self._pending: dict[int, _Pending] = {}
        # Chromium tells the page's session about a dialog of any of its frames
        self._dialog_is_open = False
        self._is_closing = False
        self.page = CdpSession()
        self._frames: dict[str, CdpSession] = {}
        # Where the element of each frame is that was seen, also while the frame moves
        # from one process to another and belongs to none
        self.home_of: dict[str, CdpSession] = {}

    async def start(self) -> None:
        """Begin to receive, and set the page up.

        Raises:
            RuntimeError: If the page does not answer
        """
        self._receiving = asyncio.create_task(self._receive())
        try:
            await self._set_up(self.page)
        except TimeoutError as e:
            raise RuntimeError("The page does not answer") from e

    async def close(self) -> None:
        """Close the socket and give up all that is still going on."""
        try:
            if self._telling and self.is_open:
                await asyncio.wait(self._telling, timeout=1)
        finally:
            tasks = [s.reviving for s in self._frames.values() if s.reviving]
            if self._receiving:
                tasks.append(self._receiving)
            tasks.extend(self._telling)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._frames.clear()
            await self._socket.close()

    @property
    def is_open(self) -> bool:
        """Whether the browser can still be asked."""
        lost = self._receiving is not None and self._receiving.done()
        return not (lost or self._is_closing or self._socket.closed)

    @property
    def frame_sessions(self) -> list[CdpSession]:
        """The sessions of all frames of other sites, ready or not."""
        return list(self._frames.values())

    def session_of(self, frame_id: str | None) -> CdpSession:
        """Get the session with a frame at its top, or that of the page for None.

        Raises:
            RuntimeError: If no process has the frame at its top any more
        """
        if frame_id is None:
            return self.page
        # The newest, as a frame can come back before its old process is reported gone
        for session in reversed(self._frames.values()):
            if session.frame_id == frame_id:
                return session
        raise RuntimeError(_GONE)

    async def wait_until_ready(
        self, session: CdpSession, timeout: float | None
    ) -> None:
        """Wait until a session can be asked.

        Raises:
            RuntimeError: If it is silent, or not ready in time; it is then silent
        """
        if not (session.is_ready or session.is_silent) and session.reviving:
            await asyncio.wait([session.reviving], timeout=timeout)
        if not session.is_ready:
            self._silence(session)
            raise RuntimeError(_SILENT)

    def tell(self, method: str, params: dict[str, Any], session: CdpSession) -> None:
        """Send a command without waiting for its answer."""
        if self.is_open and self._has(session):
            self._last_id += 1
            message = _message(self._last_id, method, params, session)
            task = asyncio.create_task(self._write(message))
            self._telling.add(task)
            task.add_done_callback(self._told)

    async def _write(self, message: dict[str, Any]) -> None:
        try:
            await self._socket.send_json(message)
        except ConnectionResetError as e:  # it is closing, and does not say so before
            self._is_closing = True
            raise RuntimeError(_LOST) from e

    def _told(self, task: "asyncio.Task[None]") -> None:
        self._telling.discard(task)
        if not task.cancelled() and (error := task.exception()):
            logger.debug(f"A command was not sent: {error}")

    async def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        session: CdpSession | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send a command and wait for its answer.

        A frame that does not answer in time is not asked again until it does.

        Args:
            method: CDP method name
            params: Method parameters
            session: Which process to ask; None for the page's own
            timeout: How long to wait for the answer; None for the usual time

        Raises:
            CdpError: If the browser answers with an error
            RuntimeError: If there is no answer to be had
        """
        session = session or self.page
        if session.is_silent:
            raise RuntimeError(_SILENT)
        try:
            return await self._ask(method, params, session, timeout)
        except TimeoutError as e:
            if session is not self.page:
                self._silence(session)
            raise RuntimeError(f"CDP command timeout: {method}") from e

    async def _ask(
        self,
        method: str,
        params: dict[str, Any] | None,
        session: CdpSession,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if not self.is_open:
            raise RuntimeError("Not connected to CDP")
        if not self._has(session):
            raise RuntimeError(_GONE)
        if self._dialog_is_open:
            if (params or {}).get("type") in ("mouseReleased", "keyUp"):
                return {}  # the press before it was already acted on
            raise RuntimeError("The page waits for an open dialog, such as an alert")

        self._last_id += 1
        message_id = self._last_id
        answer: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[message_id] = _Pending(answer, session, method)
        if timeout is None:
            timeout = _PAGE_ANSWERS_S if session is self.page else _FRAME_ANSWERS_S
        try:
            await self._write(_message(message_id, method, params, session))
            async with asyncio.timeout(timeout):
                return await answer
        finally:
            del self._pending[message_id]

    def _has(self, session: CdpSession) -> bool:
        return session is self.page or session.id in self._frames

    def _silence(self, session: CdpSession) -> None:
        """Ask a frame no more until it answers again."""
        session.is_silent = True
        if session.reviving is None and self._has(session):
            session.reviving = asyncio.create_task(self._revive(session))

    async def _revive(self, session: CdpSession) -> None:
        """Set a frame up, or wait until it answers again, for as long as that takes."""
        loop = asyncio.get_running_loop()
        start, is_slow = loop.time(), True
        try:
            while self.is_open and self._has(session):
                try:
                    if session.is_ready:
                        # Answered after what it still does for a read that was given up
                        await self._ask("Page.getFrameTree", None, session, _LONGEST_READ_S)
                    else:
                        await self._set_up(session)
                    if session.is_silent and is_slow:
                        session.allow_for(session.read_limit + loop.time() - start)
                    session.is_silent = False
                    return
                except (RuntimeError, TimeoutError) as e:
                    is_slow, session.read_limit = False, _READ_S  # it is dead
                    logger.debug(f"Frame {session.frame_id} does not answer: {e}")
                await asyncio.sleep(_ASK_AGAIN_S)
        finally:
            if session.reviving is asyncio.current_task():  # not after a crash
                session.reviving = None

    async def _set_up(self, session: CdpSession) -> None:
        for domain in ("Accessibility", "DOM", "Page"):
            await self._ask(f"{domain}.enable", None, session)
        await self._ask("Target.setAutoAttach", _ATTACH_FRAMES, session)
        session.is_ready = True

    async def _receive(self) -> None:
        """Hand out what the browser sends, until the connection ends."""
        import aiohttp

        try:
            async for message in self._socket:
                if message.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(message.data)
                    if "id" in data:
                        self._answer(data)
                    else:
                        self._note(data)
                elif message.type == aiohttp.WSMsgType.ERROR:
                    logger.error(f"WebSocket error: {self._socket.exception()}")
                    break
        except Exception as e:
            logger.error(f"Receive error: {e}")
        finally:
            # A tab can close itself on a click, and the browser answers no more then
            self._stop_waiting_for_input("Input.dispatchMouseEvent")
            self._give_up(list(self._pending.values()), _LOST)

    def _answer(self, data: dict[str, Any]) -> None:
        pending = self._pending.get(data["id"])
        if pending is None or pending.answer.done():
            return
        if "error" in data:
            error = CdpError(data["error"].get("message", "CDP error"))
            pending.answer.set_exception(error)
        else:
            pending.answer.set_result(data.get("result", {}))

    def _note(self, event: dict[str, Any]) -> None:
        method, params = event.get("method"), event.get("params", {})
        session_id = event.get("sessionId")
        session = self.page if session_id is None else self._frames.get(session_id)
        if session is None:
            return
        if method == "Page.javascriptDialogOpening":
            self._dialog_is_open = True
            # The page answers an event that opened a dialog only when it closes
            self._stop_waiting_for_input()
        elif method == "Page.javascriptDialogClosed":
            self._dialog_is_open = False
        elif method == "Target.attachedToTarget":
            if params["targetInfo"]["type"] == "iframe":
                frame = CdpSession(
                    params["sessionId"], params["targetInfo"]["targetId"], session
                )
                self._frames[params["sessionId"]] = frame
                self.home_of[str(frame.frame_id)] = session
                # Only then the browser tells of a crash that was before this
                self.tell("Inspector.enable", {}, frame)
                frame.reviving = asyncio.create_task(self._revive(frame))
        elif method == "Target.detachedFromTarget":
            if frame_gone := self._frames.get(params["sessionId"]):
                self._forget(frame_gone)
                # An event that the frame had and did not answer yet is never answered
                self._stop_waiting_for_input()
        elif method == "Inspector.targetCrashed" and session is not self.page:
            session.is_ready = False
            if session.reviving:  # wakes a read that waits for it
                session.reviving.cancel()
                session.reviving = None
            self._silence(session)
            # Not the mouse and key events: nothing says whether this frame had them
            self._give_up([p for p in self._pending.values() if p.session is session], _SILENT)
        elif method == "Page.frameAttached":
            self.home_of[params["frameId"]] = session
        elif method == "Page.frameDetached" and params.get("reason") == "remove":
            self.home_of.pop(params["frameId"], None)

    def _stop_waiting_for_input(self, kind: str = "Input.") -> None:
        """Take the mouse and key events that were sent for done."""
        for pending in self._pending.values():
            if pending.method.startswith(kind) and not pending.answer.done():
                pending.answer.set_result({})

    def _forget(self, session: CdpSession) -> None:
        """Drop a session that ended, with those of the frames inside it."""
        del self._frames[str(session.id)]
        if session.reviving:
            session.reviving.cancel()
        self._give_up(
            [p for p in self._pending.values() if p.session is session], _GONE
        )
        self.home_of = {f: home for f, home in self.home_of.items() if home is not session}
        for inner in [s for s in self._frames.values() if s.parent is session]:
            self._forget(inner)

    @staticmethod
    def _give_up(due: list[_Pending], reason: str) -> None:
        for pending in due:
            if not pending.answer.done():
                pending.answer.set_exception(RuntimeError(reason))


def _message(
    message_id: int, method: str, params: dict[str, Any] | None, session: CdpSession
) -> dict[str, Any]:
    message: dict[str, Any] = {"id": message_id, "method": method}
    if params:
        message["params"] = params
    if session.id is not None:
        message["sessionId"] = session.id
    return message
