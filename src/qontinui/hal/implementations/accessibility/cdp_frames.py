"""The frames of a browser page as one tree, over all the processes that show them.

Each process numbers its DOM nodes by itself, and measures positions from the corner of
its own topmost frame. Here a node also carries the process it belongs to, and a position
is converted to one of the page.
"""

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, NamedTuple

from qontinui.hal.implementations.accessibility.cdp_connection import (
    CdpConnection,
    CdpError,
    CdpSession,
)

Point = tuple[float, float]

# How long it may take, after the frames were read, to look whether the unread ones are shown
_FRAMES_SHOWN_S = 1.0
# How old what was read may get while something else is read, before it is read again
_OLD_S = 0.5
# How often, and how far apart, to look whether scrolling has ended
_SCROLL_CHECKS = 20
_SCROLL_CHECK_S = 0.05

# When frames of other sites must have answered; None for no common limit. Each task
# that reads one has its own.
_until: ContextVar[float | None] = ContextVar("until", default=None)


class DomNode(NamedTuple):
    """A DOM node, named so that it cannot be mistaken for one of another process."""

    number: int
    # The frame at the top of the node's process; None for the process of the page.
    # The frame keeps its id when the connection is made anew.
    root: str | None = None

    def __str__(self) -> str:
        return str(self.number) if self.root is None else f"{self.number}@{self.root}"

    @classmethod
    def parse(cls, name: str) -> "DomNode":
        """Get the node that str() gave this name.

        Raises:
            ValueError: If the name is not one of a DOM node
        """
        number, separator, root = name.partition("@")
        if separator and not root:
            raise ValueError(f"Not the name of a DOM node: {name!r}")
        return cls(int(number), root or None)


class Document(NamedTuple):
    """What a frame shows until it goes to another page."""

    frame_id: str
    loader_id: str


@dataclass(frozen=True)
class Frame:
    """A frame of the page."""

    document: Document
    # As in DomNode
    root: str | None
    # The <iframe> element that shows the frame; None for the page
    owner: DomNode | None


@dataclass(frozen=True)
class FrameTree:
    """What a frame shows, as Chromium lists it."""

    frame: Frame
    ax_nodes: list[dict[str, Any]]


class _OwnerBox:
    """The box of an <iframe> element, which converts positions inside its frame.

    Holds for a frame that is moved, scaled, turned or skewed, but not for perspective.
    """

    def __init__(self, model: dict[str, Any]) -> None:
        border, content = model["border"], model["content"]
        width, height = model["width"], model["height"]
        self._corner: Point = (content[0], content[1])
        # One pixel to the right and one down, as the parent frame shows them
        self._right = (border[2] - border[0]) / width, (border[3] - border[1]) / width
        self._down = (border[6] - border[0]) / height, (border[7] - border[1]) / height
        # From the outer corner of the element to that of its frame
        dx, dy = content[0] - border[0], content[1] - border[1]
        area = self._right[0] * self._down[1] - self._right[1] * self._down[0]
        self._offset: Point = (
            (dx * self._down[1] - dy * self._down[0]) / area,
            (dy * self._right[0] - dx * self._right[1]) / area,
        )

    def out(self, point: Point) -> Point:
        """Convert a point of the frame to one of the parent's process."""
        x, y = point
        return (
            self._corner[0] + x * self._right[0] + y * self._down[0],
            self._corner[1] + x * self._right[1] + y * self._down[1],
        )

    def area_at(self, point: Point) -> dict[str, float]:
        """Get a small area at a point of the frame, relative to the element."""
        return {
            "x": self._offset[0] + point[0],
            "y": self._offset[1] + point[1],
            "width": 1,
            "height": 1,
        }


class PageFrames:
    """The frames of the page of a connection."""

    def __init__(self, connection: CdpConnection) -> None:
        self._connection = connection
        # The document each node was read from. A later document may use the same
        # number for another element.
        self.document_of: dict[DomNode, Document] = {}
        # Elements whose frame was not read, or changed while it was, at the last read()
        self.unread: set[DomNode] = set()
        # Whether frames may be missing whose element is not known
        self.is_incomplete = False
        # When each process was read last: from, to
        self._read_at: dict[CdpSession, tuple[float, float]] = {}

    async def read(self, depth: int | None = None) -> list[FrameTree]:
        """Read the page and its frames, each after the one it is inside.

        What is read quickly is read last, so that it is not old when a slow frame, or
        one that does not answer, was waited for.

        Args:
            depth: How deep to read each frame; None for all of it

        Raises:
            RuntimeError: If the page itself does not answer
        """
        self.document_of.clear()
        self.unread = set()
        self.is_incomplete = False
        self._read_at.clear()
        page = self._connection.page
        trees = await self._read_other_processes(depth)
        trees[page] = await self._read_process(page, depth)
        old = {session for session in self._read_at if self._is_old(session)}
        for session in old:
            del trees[session]
        trees |= await self._read_other_processes(depth, old)
        with self._answers_within(_FRAMES_SHOWN_S):
            await self._note_unread(trees)
        return self._in_order(trees)

    async def read_again(self, depth: int | None = None) -> list[FrameTree]:
        """Read what became old while other frames were waited for, the page last.

        Nothing is read of a page without frames of other sites.

        Returns:
            The trees that were read, each after the one it is inside

        Raises:
            RuntimeError: If one of them cannot be read
        """
        self.unread = set()
        page = self._connection.page
        if not self._connection.frame_sessions:
            return []
        old = {s for s in self._read_at if s is not page and self._is_old(s)}
        trees = await self._read_other_processes(depth, old)
        if any(s in old and s not in trees for s in self._connection.frame_sessions):
            raise RuntimeError("A frame could not be read again")
        if self._is_old(page):
            trees[page] = await self._read_process(page, depth)
        in_order = (page, *self._connection.frame_sessions)
        return [tree for session in in_order for tree in trees.get(session, [])]

    def _is_old(self, session: CdpSession) -> bool:
        began, ended = self._read_at[session]
        age = asyncio.get_running_loop().time() - ended
        return age > max(_OLD_S, ended - began)

    async def _read_other_processes(
        self, depth: int | None, only: set[CdpSession] | None = None
    ) -> dict[CdpSession, list[FrameTree]]:
        """Read the frames of other sites that answer, at the same time."""
        start = asyncio.get_running_loop().time()
        reading: dict[CdpSession, asyncio.Task[list[FrameTree]]] = {}
        try:
            while True:
                # Setting one up can bring the frames inside it
                for session in self._connection.frame_sessions:
                    if only is not None and session not in only:
                        continue
                    if session not in reading and session.is_answering:
                        reading[session] = asyncio.create_task(
                            self._read_frame(session, depth, start)
                        )
                if not (waiting := [t for t in reading.values() if not t.done()]):
                    break
                await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in reading.values():
                task.cancel()
        answers = await asyncio.gather(*reading.values(), return_exceptions=True)
        trees: dict[CdpSession, list[FrameTree]] = {}
        for session, answer in zip(reading, answers, strict=True):
            if isinstance(answer, list):
                trees[session] = answer
            elif not isinstance(answer, RuntimeError):
                raise answer
        return trees

    async def _read_frame(
        self, session: CdpSession, depth: int | None, start: float
    ) -> list[FrameTree]:
        _until.set(start + session.read_limit)
        await self._connection.wait_until_ready(session, self._time_left())
        try:
            trees = await self._read_process(session, depth)
        except RuntimeError:
            left = self._time_left()
            if session.is_answering and left is not None and left <= 0:
                session.allow_for(session.read_limit)  # it answered at the last moment
            raise
        began, ended = self._read_at[session]
        session.allow_for(ended - began)
        return trees

    async def _read_process(
        self, session: CdpSession, depth: int | None
    ) -> list[FrameTree]:
        """Read the frames of one process, and note those that change meanwhile."""
        began = asyncio.get_running_loop().time()
        before = await self._documents_in(session)
        trees: list[FrameTree] = []
        for document in before.values():
            is_page = session is self._connection.page and not trees
            try:
                owner = (
                    None if is_page else await self._owner_of(document.frame_id, session)
                )
            except CdpError:
                continue  # removed meanwhile
            params: dict[str, Any] = {"frameId": document.frame_id}
            if depth:
                params["depth"] = depth
            try:
                answer = await self._send("Accessibility.getFullAXTree", params, session)
                if not answer.get("nodes"):
                    raise CdpError("No accessibility nodes returned")
            except CdpError:
                if owner is None:
                    raise
                self.unread.add(owner)
                continue
            frame = Frame(document, session.frame_id, owner)
            trees.append(FrameTree(frame, answer["nodes"]))
        after = await self._documents_in(session)
        if session is self._connection.page:
            del after[next(iter(after))]
        for frame_id, document in after.items():
            if before.get(frame_id) != document:
                try:
                    self.unread.add(await self._owner_of(frame_id, session))
                except CdpError:
                    continue  # removed meanwhile
        if not trees:
            raise CdpError("The frame was replaced while it was read")
        self._read_at[session] = began, asyncio.get_running_loop().time()
        return trees

    async def world_of(self, document: Document, session: CdpSession) -> int:
        """Get where scripts run on a document unseen by the page and out of its reach.

        Raises:
            RuntimeError: If the frame is gone
        """
        answer = await self._send(
            "Page.createIsolatedWorld",  # or gets the one of that name
            {"frameId": document.frame_id, "worldName": "qontinui"},
            session,
        )
        return int(answer["executionContextId"])

    def session_showing(self, frame_id: str, around: CdpSession) -> CdpSession:
        """Get the process that shows a frame: one of its own, or that around it."""
        try:
            return self._connection.session_of(frame_id)
        except RuntimeError:
            return around

    async def _note_unread(self, trees: dict[CdpSession, list[FrameTree]]) -> None:
        """Note the elements of known frames that were not read."""
        read = {tree.frame.document.frame_id for of_one in trees.values() for tree in of_one}
        for session in self._connection.frame_sessions:
            assert session.frame_id is not None
            if self._is_moving(session, trees):
                await self._note(session.frame_id, session.parent, trees)
        for frame_id, home in list(self._connection.home_of.items()):
            if frame_id not in read:
                await self._note(frame_id, home, trees)

    async def _note(
        self,
        frame_id: str,
        home: CdpSession | None,
        trees: dict[CdpSession, list[FrameTree]],
    ) -> None:
        """Note the element of a frame, if a process still has it."""
        if home is None or home not in trees:
            return  # inside a frame that was not read, and counts with it
        try:
            self.unread.add(await self._owner_in(home, frame_id))
        except CdpError:
            self._connection.home_of.pop(frame_id, None)  # removed
        except RuntimeError:
            self.is_incomplete = True

    @staticmethod
    def _is_moving(
        session: CdpSession, trees: dict[CdpSession, list[FrameTree]]
    ) -> bool:
        """Whether a frame gets a process of its own, while its old one still shows it."""
        assert session.parent is not None
        return any(
            tree.frame.document.frame_id == session.frame_id
            for tree in trees.get(session.parent, [])
        )

    def _in_order(
        self, trees: dict[CdpSession, list[FrameTree]]
    ) -> list[FrameTree]:
        """Put the frames after those around them, without what no one shows yet."""
        ordered: list[FrameTree] = []
        sessions = [self._connection.page]
        for session in sessions:
            ordered.extend(trees[session])
            sessions.extend(
                inner
                for inner in trees
                if inner.parent is session and not self._is_moving(inner, trees)
            )
        return ordered

    async def are_shown(self, owners: set[DomNode]) -> bool:
        """Check whether any of these <iframe> elements is shown."""
        with self._answers_within(_FRAMES_SHOWN_S):
            return any(await asyncio.gather(*(self.is_shown(owner) for owner in owners)))

    @contextmanager
    def _answers_within(self, seconds: float) -> Iterator[None]:
        """Let frames of other sites answer for this long, all together."""
        before = _until.set(asyncio.get_running_loop().time() + seconds)
        try:
            yield
        finally:
            _until.reset(before)

    @staticmethod
    def _time_left() -> float | None:
        until = _until.get()
        return None if until is None else until - asyncio.get_running_loop().time()

    async def _send(
        self, method: str, params: dict[str, Any] | None, session: CdpSession
    ) -> dict[str, Any]:
        left = None if session is self._connection.page else self._time_left()
        if left is not None and left <= 0:
            raise RuntimeError("No time is left to ask the frame")
        return await self._connection.send(method, params, session=session, timeout=left)

    async def owners_to(self, node: DomNode) -> list[DomNode] | None:
        """Get the <iframe> elements from the page down to the frame of a node.

        Returns:
            The elements, or None when a frame has left the document it showed when the
            node, or an element on the way, was read

        Raises:
            RuntimeError: If a frame on the way is gone
        """
        owners: list[DomNode] = []
        while True:
            document = self.document_of.get(node)
            session = self._connection.session_of(node.root)
            path = _path_to(document, await self._tree_of(session))
            if path is None:
                return None
            owners[:0] = [await self._owner_of(frame, session) for frame in path[1:]]
            if session.parent is None:
                return owners
            node = await self._owner_of(path[0], session)
            owners.insert(0, node)

    async def is_shown(self, owner: DomNode) -> bool:
        """Check whether an <iframe> element takes up space, as do those around it.

        An element that could not be asked about counts as shown.
        """
        try:
            if await self._box_of(owner) is None:
                return False
            for node in await self.owners_to(owner) or []:
                if await self._box_of(node) is None:
                    return False
        except CdpError:
            return False  # not displayed, or no longer in the page
        except RuntimeError:
            return True
        return True

    async def to_page(self, points: list[Point], root: str | None) -> list[Point]:
        """Convert positions in a process to positions in the page.

        Raises:
            RuntimeError: If a frame on the way is not shown
        """
        async for _, box in self._boxes_from(root):
            points = [box.out(point) for point in points]
        return points

    async def scroll_to(self, point: Point, root: str | None) -> Point:
        """Scroll a position in a process into view, and convert it to one in the page.

        Raises:
            RuntimeError: If a frame on the way is not shown
        """
        if root is None:
            return point
        inside = point
        async for owner, box in self._boxes_from(root):
            await self._send(
                "DOM.scrollIntoViewIfNeeded",
                {"backendNodeId": owner.number, "rect": box.area_at(inside)},
                self._connection.session_of(owner.root),
            )
            inside = (await self._shown_box_of(owner)).out(inside)
        # Scrolling inside a frame also scrolls the frames around it, a moment later
        [now] = await self.to_page([point], root)
        for _ in range(_SCROLL_CHECKS):
            await asyncio.sleep(_SCROLL_CHECK_S)
            before, [now] = now, await self.to_page([point], root)
            if now == before:
                break
        return now

    async def _boxes_from(
        self, root: str | None
    ) -> AsyncIterator[tuple[DomNode, _OwnerBox]]:
        """Go from a process up to the page, over the elements that lead to the next."""
        while root is not None:
            owner = await self._owner_of(root, self._connection.session_of(root))
            yield owner, await self._shown_box_of(owner)
            root = owner.root

    async def _shown_box_of(self, owner: DomNode) -> _OwnerBox:
        box = await self._box_of(owner)
        if box is None:
            raise RuntimeError("A frame around the element is not shown")
        return box

    async def _box_of(self, owner: DomNode) -> _OwnerBox | None:
        answer = await self._send(
            "DOM.getBoxModel",
            {"backendNodeId": owner.number},
            self._connection.session_of(owner.root),
        )
        model = answer["model"]
        # The size is in whole pixels, so it can be 0 where the area is not
        has_size = model["width"] and model["height"] and _area(model["content"])
        return _OwnerBox(model) if has_size else None

    async def _tree_of(self, session: CdpSession) -> dict[str, Any]:
        """Get the frames of one process; those of other processes are not in it."""
        answer = await self._send("Page.getFrameTree", None, session)
        tree: dict[str, Any] = answer["frameTree"]
        return tree

    async def _documents_in(self, session: CdpSession) -> dict[str, Document]:
        """Get what each frame of one process shows, each after the one it is inside."""
        documents: dict[str, Document] = {}
        waiting = [await self._tree_of(session)]
        for entry in waiting:
            document = _document(entry)
            documents[document.frame_id] = document
            for inner in entry.get("childFrames", []):
                self._connection.home_of[inner["frame"]["id"]] = session
                waiting.append(inner)
        return documents

    async def _owner_of(self, frame_id: str, session: CdpSession) -> DomNode:
        """Get the element that shows a frame.

        For the frame at the top of a process only the process around it knows.
        """
        if frame_id == session.frame_id:
            assert session.parent is not None
            session = session.parent
        return await self._owner_in(session, frame_id)

    async def _owner_in(self, session: CdpSession, frame_id: str) -> DomNode:
        answer = await self._send("DOM.getFrameOwner", {"frameId": frame_id}, session)
        return DomNode(answer["backendNodeId"], session.frame_id)


def _document(entry: dict[str, Any]) -> Document:
    return Document(entry["frame"]["id"], entry["frame"]["loaderId"])


def _path_to(document: Document | None, tree: dict[str, Any]) -> list[str] | None:
    """Get the ids of the frames from the top of a process down to a document."""
    waiting: list[tuple[dict[str, Any], list[str]]] = [(tree, [])]
    while waiting:
        entry, above = waiting.pop()
        path = [*above, entry["frame"]["id"]]
        if _document(entry) == document:
            return path
        waiting.extend((child, path) for child in entry.get("childFrames", []))
    return None


def _area(quad: list[float]) -> float:
    x1, y1, x2, y2, _, _, x4, y4 = quad
    return abs((x2 - x1) * (y4 - y1) - (y2 - y1) * (x4 - x1))
