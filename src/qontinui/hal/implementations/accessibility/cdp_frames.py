"""The frames of a browser page as one tree, over all the processes that show them.

Each process numbers its DOM nodes by itself, and measures positions from the corner of
its own topmost frame. Here a node also carries the process it belongs to, and a position
is converted to one of the page.
"""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, NamedTuple

from qontinui.hal.implementations.accessibility.cdp_connection import (
    CdpConnection,
    CdpError,
    CdpSession,
)

Point = tuple[float, float]

# How long to wait for frames of other sites that were just added
_FRAMES_READY_S = 10.0
# How often, and how far apart, to look whether scrolling has ended
_SCROLL_CHECKS = 20
_SCROLL_CHECK_S = 0.05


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

    def around(self, point: Point) -> dict[str, float]:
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
        # Elements whose frame did not answer at the last read()
        self.unread: set[DomNode] = set()

    async def read(self) -> list[Frame]:
        """Get the frames that can be asked now, each after the one it is inside.

        Raises:
            RuntimeError: If the page itself does not answer
        """
        await self._connection.wait_for_frames(_FRAMES_READY_S)
        frames: list[Frame] = []
        sessions = [self._connection.page]
        did_not_answer: list[CdpSession] = []
        for session in sessions:
            try:
                frames.extend(await self._read_process(session))
            except RuntimeError:
                if session.frame_id is None:
                    raise
                did_not_answer.append(session)
                continue
            sessions.extend(self._connection.children_of(session))
        did_not_answer += [
            s for s in self._connection.frame_sessions if s not in sessions
        ]
        self.unread = set()
        for session in did_not_answer:
            assert session.frame_id is not None
            try:
                self.unread.add(await self._owner_of(session.frame_id, session))
            except RuntimeError:
                continue  # removed meanwhile, or inside one that did not answer
        return frames

    async def _read_process(self, session: CdpSession) -> list[Frame]:
        frames: list[Frame] = []
        tree = await self._tree_of(session)
        waiting = [tree]
        while waiting:
            entry = waiting.pop(0)
            document = _document(entry)
            owner = None
            if entry is not tree or session.frame_id is not None:
                try:
                    owner = await self._owner_of(document.frame_id, session)
                except CdpError:
                    continue  # removed meanwhile
            frames.append(Frame(document, session.frame_id, owner))
            waiting.extend(entry.get("childFrames", []))
        return frames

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
            owners = await self.owners_to(owner)
            if owners is None:
                return True
            for node in [*owners, owner]:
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
            await self._connection.send(
                "DOM.scrollIntoViewIfNeeded",
                {"backendNodeId": owner.number, "rect": box.around(inside)},
                session=self._connection.session_of(owner.root),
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
        answer = await self._connection.send(
            "DOM.getBoxModel",
            {"backendNodeId": owner.number},
            session=self._connection.session_of(owner.root),
        )
        model = answer["model"]
        return _OwnerBox(model) if _area(model["content"]) else None

    async def _tree_of(self, session: CdpSession) -> dict[str, Any]:
        """Get the frames of one process; those of other processes are not in it."""
        answer = await self._connection.send("Page.getFrameTree", session=session)
        tree: dict[str, Any] = answer["frameTree"]
        return tree

    async def _owner_of(self, frame_id: str, session: CdpSession) -> DomNode:
        """Get the element that shows a frame.

        For the frame at the top of a process only the process around it knows.
        """
        if frame_id == session.frame_id:
            assert session.parent is not None
            session = session.parent
        answer = await self._connection.send(
            "DOM.getFrameOwner", {"frameId": frame_id}, session=session
        )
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
