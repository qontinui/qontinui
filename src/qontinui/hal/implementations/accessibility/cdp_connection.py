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
    setting_up: "asyncio.Task[None] | None" = field(default=None, repr=False)


@dataclass
class _Pending:
    answer: "asyncio.Future[dict[str, Any]]"
    session: CdpSession
    is_input: bool


class CdpConnection:
    """The socket of one page, the sessions on it, and the answers that are due."""

    def __init__(self, socket: Any) -> None:
        """Take over an open aiohttp WebSocket. Needs start() before the first command."""
        self._socket = socket
        self._receiving: asyncio.Task[None] | None = None
        self._last_id = 0
        self._pending: dict[int, _Pending] = {}
        # Chromium tells the page's session about a dialog of any of its frames
        self._dialog_is_open = False
        self.page = CdpSession()
        self._frames: dict[str, CdpSession] = {}

    async def start(self) -> None:
        """Begin to receive, and set the page up.

        Raises:
            RuntimeError: If the page does not answer
        """
        self._receiving = asyncio.create_task(self._receive())
        await self._set_up(self.page)

    async def close(self) -> None:
        """Close the socket and give up all that is still going on."""
        tasks = [s.setting_up for s in self._frames.values() if s.setting_up]
        if self._receiving:
            tasks.append(self._receiving)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._frames.clear()
        await self._socket.close()

    @property
    def is_open(self) -> bool:
        """Whether the browser can still be asked."""
        lost = self._receiving is not None and self._receiving.done()
        return not (lost or self._socket.closed)

    @property
    def frame_sessions(self) -> list[CdpSession]:
        """The sessions of all frames of other sites, ready or not."""
        return list(self._frames.values())

    def children_of(self, session: CdpSession) -> list[CdpSession]:
        """Get the ready sessions of the frames of other sites inside a session."""
        return [s for s in self._frames.values() if s.parent is session and s.is_ready]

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
        raise RuntimeError("The frame is gone, or now shows another site")

    async def wait_for_frames(self, timeout: float) -> None:
        """Wait until every frame of another site can be asked.

        A frame that does not answer in time is left out until a later call.
        """
        try:
            async with asyncio.timeout(timeout):
                tried: set[CdpSession] = set()
                # Setting one up can bring the frames inside it
                while waiting := [
                    s
                    for s in self._frames.values()
                    if not s.is_ready and (s not in tried or s.setting_up)
                ]:
                    tried.update(waiting)
                    await asyncio.wait([self._begin_set_up(s) for s in waiting])
        except TimeoutError:
            logger.debug("Some frames of other sites do not answer")

    async def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        session: CdpSession | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Send a command and wait for its answer.

        Args:
            method: CDP method name
            params: Method parameters
            session: Which process to ask; None for the page's own
            timeout: How long to wait for the answer

        Raises:
            CdpError: If the browser answers with an error
            RuntimeError: If there is no answer to be had
        """
        session = session or self.page
        if not self.is_open:
            raise RuntimeError("Not connected to CDP")
        if session.id is not None and session.id not in self._frames:
            raise RuntimeError("The frame is gone, or now shows another site")
        if self._dialog_is_open:
            if (params or {}).get("type") in ("mouseReleased", "keyUp"):
                return {}  # the press before it was already acted on
            raise RuntimeError("The page waits for an open dialog, such as an alert")

        self._last_id += 1
        message_id = self._last_id
        message: dict[str, Any] = {"id": message_id, "method": method}
        if params:
            message["params"] = params
        if session.id is not None:
            message["sessionId"] = session.id
        answer: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[message_id] = _Pending(
            answer, session, method.startswith("Input.")
        )
        try:
            await self._socket.send_json(message)
            async with asyncio.timeout(timeout):
                return await answer
        except TimeoutError as e:
            raise RuntimeError(f"CDP command timeout: {method}") from e
        finally:
            del self._pending[message_id]

    def _begin_set_up(self, session: CdpSession) -> "asyncio.Task[None]":
        if session.setting_up is None:
            session.setting_up = asyncio.create_task(self._set_up_frame(session))
        return session.setting_up

    async def _set_up_frame(self, session: CdpSession) -> None:
        try:
            await self._set_up(session)
        except RuntimeError as e:
            logger.debug(f"Frame {session.frame_id} could not be set up: {e}")
        finally:
            session.setting_up = None

    async def _set_up(self, session: CdpSession) -> None:
        for domain in ("Accessibility", "DOM", "Page"):
            await self.send(f"{domain}.enable", session=session)
        await self.send("Target.setAutoAttach", _ATTACH_FRAMES, session=session)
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
            self._give_up(list(self._pending.values()), "The CDP connection was lost")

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
            for pending in self._pending.values():
                if pending.is_input and not pending.answer.done():
                    pending.answer.set_result({})
        elif method == "Page.javascriptDialogClosed":
            self._dialog_is_open = False
        elif method == "Target.attachedToTarget":
            if params["targetInfo"]["type"] == "iframe":
                frame = CdpSession(
                    params["sessionId"], params["targetInfo"]["targetId"], session
                )
                self._frames[params["sessionId"]] = frame
                self._begin_set_up(frame)
        elif method == "Target.detachedFromTarget":
            if frame_gone := self._frames.get(params["sessionId"]):
                self._forget(frame_gone)

    def _forget(self, session: CdpSession) -> None:
        """Drop a session that ended, with those of the frames inside it."""
        del self._frames[str(session.id)]
        self._give_up(
            [p for p in self._pending.values() if p.session is session],
            "The frame is gone, or now shows another site",
        )
        for inner in [s for s in self._frames.values() if s.parent is session]:
            self._forget(inner)

    @staticmethod
    def _give_up(due: list[_Pending], reason: str) -> None:
        for pending in due:
            if not pending.answer.done():
                pending.answer.set_exception(RuntimeError(reason))
