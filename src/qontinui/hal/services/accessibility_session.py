"""The accessibility captures of one execution context.

Every action runs in an event loop of its own, while a capture's connection
belongs to the loop that opened it and a ``ref`` to the snapshot that made it.
The session therefore keeps its captures on one background thread with one loop.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import sys
import threading
import uuid
import weakref
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

from qontinui_schemas.accessibility import (
    AccessibilityBounds,
    AccessibilityCaptureOptions,
    AccessibilityNode,
    AccessibilityRole,
    AccessibilitySnapshot,
)

from ..interfaces.accessibility_capture import ConnectionLostError
from .chosen_tabs import ChosenTabs, TabKey

if TYPE_CHECKING:
    from ...config.models.targets import AccessibilityTarget
    from ..config import HALConfig
    from ..interfaces.accessibility_capture import IAccessibilityCapture

logger = logging.getLogger(__name__)

T = TypeVar("T")

_CLOSE_TIMEOUT_S = 5.0
_TIMEOUT_S = 60.0
# To check the focus and send one character, on top of the delay before it
_TYPING_S = 0.1

# Backends name the same control differently.
_SAME_ROLES = (
    {AccessibilityRole.TEXTBOX, AccessibilityRole.EDIT},
    {AccessibilityRole.LINK, AccessibilityRole.HYPERLINK},
)

_TEXT_FIELD_ROLES = {
    AccessibilityRole.TEXTBOX,
    AccessibilityRole.EDIT,
    AccessibilityRole.SEARCHBOX,
}

# Can take the focus, but what is meant is a control in them
_CONTAINER_ROLES = {
    AccessibilityRole.ALERTDIALOG,
    AccessibilityRole.APPLICATION,
    AccessibilityRole.DIALOG,
    AccessibilityRole.FORM,
    AccessibilityRole.GROUP,
    AccessibilityRole.MAIN,
    AccessibilityRole.NAVIGATION,
    AccessibilityRole.PANE,
    AccessibilityRole.REGION,
    AccessibilityRole.TABPANEL,
    AccessibilityRole.WINDOW,
}

# How long to pause after a click, by role, in seconds
_CLICK_WAIT_S = {
    AccessibilityRole.BUTTON: 0.09,
    AccessibilityRole.MENUITEM: 0.1,
    AccessibilityRole.TREEITEM: 0.1,
    AccessibilityRole.TAB: 0.05,
    AccessibilityRole.COMBOBOX: 0.15,
    AccessibilityRole.CHECKBOX: 0.05,
    AccessibilityRole.SLIDER: 0.1,
    AccessibilityRole.TEXTBOX: 0.03,
}
_DEFAULT_CLICK_WAIT_S = 0.05
# By QONTINUI_ACTION_SPEED_PROFILE
_WAIT_FACTORS = {"fast": 0.5, "default": 1.0, "slow": 3.0}


class TreeUnsettledError(RuntimeError):
    """The tree cannot tell whether an element is shown; a later one may."""


@dataclass(frozen=True)
class ElementRef:
    """An element of one snapshot; a ``ref`` means nothing in another.

    Attributes:
        identity: Finds the element in later snapshots; None where the backend
            has no such name for it
        target: What was asked for when it was found
        is_only_match: Whether nothing else matched that but parts of the element, so
            that the target alone tells which element is meant
    """

    ref: str
    snapshot: str
    identity: str | None = None
    role: str = ""
    name: str | None = None
    target: AccessibilityTarget | None = None
    is_only_match: bool = False


@dataclass(frozen=True)
class ActionResult:
    """Outcome of a click that was sent to an element.

    Attributes:
        success: Whether the click was made
        wait_after_s: How long to pause after it, in seconds
        message: Why it was not made
    """

    success: bool
    wait_after_s: float = 0.0
    message: str = ""


@dataclass(frozen=True)
class FoundElement:
    """An element that matched a target, with its position."""

    element: ElementRef
    bounds: AccessibilityBounds


@dataclass(frozen=True)
class FoundElements:
    """The elements that matched a target.

    They are in tree order, but controls come first when the target has no role.

    Attributes:
        in_page: The positions are relative to a browser page, whose place on
            the screen is not known. Otherwise they are screen positions.
    """

    elements: tuple[FoundElement, ...]
    in_page: bool


@dataclass
class _Source:
    """One capture and the last snapshot it took."""

    capture: IAccessibilityCapture
    snapshot: AccessibilitySnapshot | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    captures: int = 0
    was_connected: bool = False

    @property
    def snapshot_id(self) -> str:
        return f"{self.id}:{self.captures}"

    @property
    def in_page(self) -> bool:
        return self.capture.get_backend_name() == "cdp"


class _InlineExecutor(ThreadPoolExecutor):
    """Runs work on the calling thread.

    UI Automation objects belong to the thread that initialised them, and the
    captures hand their blocking calls to the loop's default executor.
    """

    def submit(self, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> Future[T]:
        future: Future[T] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as e:
            future.set_exception(e)
        return future


class AccessibilitySession:
    """Finds, clicks and types into accessibility elements for one executor.

    Nothing starts until an element is looked for.
    """

    def __init__(self, tabs: ChosenTabs | None = None) -> None:
        """Initialize the session.

        Args:
            tabs: The browser tabs that are in use, which the session follows and adds
                to. Captures outside the session stay in the same tabs through it
        """
        self.tabs = ChosenTabs() if tabs is None else tabs
        # The tab an action looked in first, by the id of its target. Every action
        # validates its target into an object of its own, which its attempts share
        self._first_tabs: dict[int, str] = {}
        self._sources: dict[TabKey, _Source] = {}
        # Whether the backend chosen last reads a page, kept when it is dropped
        self._in_page: dict[TabKey, bool] = {}
        self._start_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        # One operation at a time; only ever awaited on the session's loop
        self._lock = asyncio.Lock()
        # Those whose callers have no result yet
        self._operations: set[Future[Any]] = set()
        # COM is released on the thread that initialised it, so not by __del__
        self._uia_initializers: list[Any] = []
        self._shut_down: Callable[[], Any] | None = None

    async def find(
        self, target: AccessibilityTarget, *, vanishing: bool = False
    ) -> FoundElements:
        """Find the elements a target selects among those that are shown.

        Args:
            target: Target configuration. One object stands for one action: its looks
                and attempts share it, and with it their browser tab
            vanishing: The caller waits for the element to disappear, so an
                earlier snapshot cannot answer

        Returns:
            The matching elements; none means that the tree was read, with every
            frame that a page shows, and holds none

        Raises:
            ValueError: If the target cannot be looked for
            TreeUnsettledError: If a later snapshot may answer
            RuntimeError: If the accessibility tree cannot be read
        """
        _refuse_mock_run()
        if vanishing and target.ref:
            raise ValueError(
                "A ref belongs to an earlier snapshot, which cannot show that the "
                "element has gone; use a role or a name"
            )
        roles = _wanted_roles(target.role)
        config = _capture_config(target)
        fresh = vanishing or (target.capture_first and not target.ref)
        return await self._run(lambda: self._find(target, roles, config, fresh, vanishing))

    def is_in_page(self, target: AccessibilityTarget) -> bool:
        """Tell whether a target that was looked for means a browser page element."""
        config = _capture_config(target)
        in_page = config.accessibility_backend.lower() == "cdp"
        return self._in_page.get(_source_key(config), in_page)

    async def click(self, element: ElementRef) -> ActionResult | None:
        """Click an element through its capture.

        Returns:
            What the click did, or None when nothing was sent: the connection is
            lost, or the capture cannot tell what the element became after a
            newer snapshot

        Raises:
            RuntimeError: If the element is disabled, or is gone from the newer
                snapshot, or that one could not be read
        """
        _refuse_mock_run()
        if self._loop is None:
            return None
        return await self._run(lambda: self._click(element))

    async def point(self, element: ElementRef) -> tuple[int, int] | None:
        """Get where on the screen the mouse reaches an element now.

        Returns:
            The point, or None under the conditions in which click() sends nothing

        Raises:
            RuntimeError: If the element is gone, hidden or covered
        """
        _refuse_mock_run()
        if self._loop is None:
            return None
        return await self._run(lambda: self._point(element))

    async def type_text(
        self,
        element: ElementRef,
        text: str,
        *,
        clear_first: bool = False,
        delay_s: float = 0.0,
        press_enter: bool = False,
    ) -> None:
        """Type into a text field through its capture.

        Raises:
            RuntimeError: If the element is not an editable text field of the
                current snapshot, if other clients share the connection, or if the
                capture did not type
        """
        _refuse_mock_run()
        await self._run(
            lambda: self._type_text(element, text, clear_first, delay_s, press_enter),
            limit_s=_TIMEOUT_S + len(text) * (delay_s + _TYPING_S),
        )

    def close(self) -> None:
        """Disconnect every capture and stop the thread. Safe to call again."""
        with self._start_lock:
            self._closed = True
            shut_down = self._shut_down
        if shut_down is not None:
            shut_down()

    # Everything below runs on the session's thread, except _run and _start

    async def _run(
        self,
        operation: Callable[[], Coroutine[Any, Any, T]],
        limit_s: float | None = None,
    ) -> T:
        # Under the lock, so close() queues its disconnect behind the operation
        with self._start_lock:
            if self._closed:
                raise RuntimeError("The accessibility session is closed")
            future = asyncio.run_coroutine_threadsafe(operation(), self._start())
            self._operations.add(future)
        future.add_done_callback(self._operations.discard)
        limit_s = limit_s or _TIMEOUT_S
        try:
            async with asyncio.timeout(limit_s):
                return await asyncio.wrap_future(future)
        except TimeoutError:
            raise RuntimeError(
                f"Accessibility did not answer in {limit_s:.0f} seconds"
            ) from None

    def _start(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            loop = asyncio.new_event_loop()
            loop.set_default_executor(_InlineExecutor())
            thread = threading.Thread(
                target=_serve, args=(loop,), name="accessibility", daemon=True
            )
            thread.start()
            self._loop = loop
            # Also runs when the session is dropped or the interpreter exits
            self._shut_down = weakref.finalize(
                self,
                _shut_down,
                loop,
                thread,
                self._lock,
                self._operations,
                self._sources,
                self._uia_initializers,
            )
        return self._loop

    async def _find(
        self,
        target: AccessibilityTarget,
        roles: set[AccessibilityRole] | None,
        config: HALConfig,
        fresh: bool,
        vanishing: bool,
    ) -> FoundElements:
        async with self._lock:
            if fresh:
                source = await self._capture(config, target, vanishing)
            else:
                known = self._sources.get(_source_key(config))
                if known is None or known.snapshot is None:
                    raise RuntimeError(
                        "There is no accessibility snapshot to look in yet; "
                        "find an element by role or name first"
                    )
                source = known
            assert source.snapshot is not None
            matching = [
                node
                for node in _walk(source.snapshot.root)
                if _matches(node, target, roles)
            ]
            only_match = _only_match(matching)
            if roles is None:
                # "Save" means the button, not a heading or dialog around it
                matching.sort(key=_rank)
            places = await asyncio.gather(*(self._bounds(source, n) for n in matching))
            found = [
                FoundElement(
                    ElementRef(
                        node.ref,
                        source.snapshot_id,
                        await source.capture.get_identity_by_ref(node.ref),
                        node.role.value,
                        node.name,
                        target,
                        node is only_match,
                    ),
                    bounds,
                )
                for node, bounds in zip(matching, places, strict=True)
                if bounds is not None
            ]
            # Trees hold collapsed elements beside the shown ones. When no match
            # has a position, "not found" would tell VANISH that it is gone.
            if matching and not found:
                raise TreeUnsettledError(
                    f"The {matching[0].role.value} '{matching[0].name or ''}' "
                    "matches, but its position is not known"
                )
            if not matching and source.capture.is_partial:
                raise TreeUnsettledError(
                    "No element matches, but part of the accessibility tree could "
                    "not be read"
                )
            if vanishing and not matching:
                try:
                    again = await source.capture.read_again()
                except RuntimeError as e:
                    raise TreeUnsettledError(
                        f"The tree could not be read again: {e}"
                    ) from e
                if any(_matches(n, target, roles) for tree in again for n in _walk(tree)):
                    raise TreeUnsettledError(
                        "An element that matches came while the tree was read"
                    )
            return FoundElements(tuple(found), source.in_page)

    async def _capture(
        self, config: HALConfig, target: AccessibilityTarget, vanishing: bool
    ) -> _Source:
        key = _source_key(config)
        source = self._sources.get(key)
        if source is None:
            capture = await _create_capture(config)
            if capture is None:
                raise RuntimeError("Accessibility is turned off in the configuration")
            capture.saves_refs = False  # a ref ends with its snapshot here
            source = self._sources[key] = _Source(capture)
            self._in_page[key] = source.in_page

        capture = source.capture
        # A capture that fails half-way leaves no snapshot its refs belong to
        source.snapshot = None
        options = AccessibilityCaptureOptions(include_screenshot=False)
        # Another client may have pointed a shared connection at a single window
        was_connected = capture.is_connected() and not capture.is_shared
        tab_id = getattr(capture, "tab_id", None)
        # Another action may have moved the connection to another tab since
        if was_connected and self._first_tab(config, target, vanishing) in (None, tab_id):
            self._note_first_tab(target, tab_id)
        else:
            was_connected = False
            try:
                await self._connect(source, config, target, vanishing)
            except Exception:
                # The next attempt may choose another backend, for "auto". A page that
                # was connected to stays meant
                if not (source.in_page and source.was_connected):
                    del self._sources[key]
                    await _leave(capture)
                raise
        try:
            snapshot = await capture.capture_tree(options)
        except Exception as e:
            if isinstance(e, RuntimeError) and capture.is_connected():
                # As while a page is replaced by the next one
                raise TreeUnsettledError(
                    f"The accessibility tree could not be read: {e}"
                ) from e
            # A connection can turn out to be lost only when it is used
            if not was_connected or capture.is_connected():
                raise
            await self._connect(source, config, target, vanishing)
            snapshot = await capture.capture_tree(options)
        if not snapshot.root.children:
            raise TreeUnsettledError("The accessibility tree is empty")
        source.snapshot = snapshot
        source.captures += 1
        return source

    async def _connect(
        self,
        source: _Source,
        config: HALConfig,
        target: AccessibilityTarget,
        vanishing: bool,
    ) -> None:
        from ..implementations.accessibility.cdp_capture import CDPAccessibilityCapture
        from ..implementations.accessibility.cdp_pages import (
            ClosedTabError,
            NoMatchingTabError,
        )

        capture = source.capture
        self._initialise_uia(capture)
        browser = capture if isinstance(capture, CDPAccessibilityCapture) else None
        key = _source_key(config)
        first_id = known_id = None
        if browser:
            may_move = _may_move(config, vanishing)
            first_id = self._first_tab(config, target, vanishing)
            browser.tab_id = known_id = first_id or self.tabs.get(key)
            is_next = first_id is None and self.tabs.was_closed(key)
            browser.may_replace_tab = may_move or (is_next and not vanishing)
            if not browser.may_replace_tab:
                self._note_first_tab(target, known_id)
        try:
            is_connected = await capture.connect(
                host=config.accessibility_cdp_host, port=config.accessibility_cdp_port
            )
        except NoMatchingTabError as e:
            raise TreeUnsettledError(str(e)) from e  # the tab may be opening
        except ClosedTabError:
            if known_id and not vanishing:
                self.tabs.note_closed(key, known_id)
            raise
        if not is_connected:
            raise RuntimeError(
                f"Could not connect to accessibility backend "
                f"'{capture.get_backend_name()}'"
            )
        source.was_connected = True
        if browser and browser.tab_id:
            self._note_first_tab(target, browser.tab_id)
            self.tabs.set(key, browser.tab_id)

    def _first_tab(
        self, config: HALConfig, target: AccessibilityTarget, vanishing: bool
    ) -> str | None:
        """Get the tab that an action has to stay in, or None."""
        return None if _may_move(config, vanishing) else self._first_tabs.get(id(target))

    def _note_first_tab(self, target: AccessibilityTarget, tab_id: str | None) -> None:
        if tab_id and id(target) not in self._first_tabs:
            self._first_tabs[id(target)] = tab_id
            weakref.finalize(target, self._first_tabs.pop, id(target), None)

    def _initialise_uia(self, capture: IAccessibilityCapture) -> None:
        if (
            sys.platform != "win32"
            or self._uia_initializers
            or capture.get_backend_name() != "uia"
        ):
            return
        try:
            import uiautomation
        except ImportError:
            return  # connect() reports it
        self._uia_initializers.append(uiautomation.UIAutomationInitializerInThread())

    async def _bounds(
        self, source: _Source, node: AccessibilityNode
    ) -> AccessibilityBounds | None:
        bounds = node.bounds
        if bounds is None:
            bounds = await source.capture.get_bounds_by_ref(node.ref)
        if bounds is None or bounds.width <= 0 or bounds.height <= 0:
            return None
        return bounds

    async def _current(
        self, element: ElementRef
    ) -> tuple[_Source, AccessibilityNode] | None:
        """Get an element whose capture is connected and still knows it."""
        for source in self._sources.values():
            if not source.capture.is_connected():
                continue
            if source.snapshot is None:
                if element.snapshot.startswith(source.id):
                    raise RuntimeError(
                        "The accessibility tree could not be read since the element "
                        "was found; find it again"
                    )
                continue
            if source.snapshot_id == element.snapshot:
                node = await source.capture.get_node_by_ref(element.ref)
                return None if node is None else (source, node)
            if element.snapshot.startswith(source.id):
                for node in _walk(source.snapshot.root):
                    if element.identity is None:
                        # It may be this one, or another of the same name
                        looks_like = (node.role.value, node.name)
                        shown = not node.state.is_hidden
                        if shown and looks_like == (element.role, element.name):
                            return None
                        continue
                    known_as = await source.capture.get_identity_by_ref(node.ref)
                    if known_as == element.identity:
                        return source, node
                raise RuntimeError(
                    "The element that was found or clicked last is gone; click the "
                    "one that is meant"
                )
        return None

    async def _usable(
        self, element: ElementRef
    ) -> tuple[_Source, AccessibilityNode] | None:
        """Like _current, for a capture that acts on the element that is meant."""
        current = await self._current(element)
        # A shared connection resolves a ref in its latest snapshot, which another
        # client may have replaced
        if current is None or current[0].capture.is_shared:
            return None
        return current

    async def _point(self, element: ElementRef) -> tuple[int, int] | None:
        async with self._lock:
            current = await self._usable(element)
            if current is None:
                return None
            source, node = current
            return await source.capture.get_point_by_ref(node.ref)

    async def _click(self, element: ElementRef) -> ActionResult | None:
        async with self._lock:
            current = await self._usable(element)
            if current is None:
                return None
            source, node = current
            if node.state.is_disabled:
                raise RuntimeError(
                    f"The {node.role.value} '{node.name or ''}' was disabled when it "
                    "was found; find it again if that has changed"
                )

            source.capture.is_meant = _criteria(element)
            try:
                clicked = await source.capture.click_by_ref(node.ref)
            except ConnectionLostError:
                # Nothing was clicked, so the caller may click in another way
                return None
            except Exception as e:
                logger.warning("The click on %s failed: %s", node.ref, e)
                return ActionResult(False, message=str(e))
            finally:
                source.capture.is_meant = None
            if not clicked:
                return ActionResult(
                    False, message=f"click_by_ref returned False for {node.ref}"
                )
            profile = os.environ.get("QONTINUI_ACTION_SPEED_PROFILE", "default")
            wait = _CLICK_WAIT_S.get(node.role, _DEFAULT_CLICK_WAIT_S)
            return ActionResult(True, wait * _WAIT_FACTORS.get(profile, 1.0))

    async def _type_text(
        self,
        element: ElementRef,
        text: str,
        clear_first: bool,
        delay_s: float,
        press_enter: bool,
    ) -> None:
        async with self._lock:
            current = await self._usable(element)
            if current is None:
                raise RuntimeError(
                    "The element to type into is no longer in the current "
                    "accessibility snapshot, or other clients share the connection "
                    "to it; find it again"
                )
            source, node = current
            if not _is_text_field(node):
                raise RuntimeError(
                    f"Cannot type into the {node.role.value} '{node.name or ''}'; "
                    "name the field to type into as clickTarget"
                )
            capture = source.capture
            first, rest = (text[:1], text[1:]) if delay_s else (text, "")
            typed = await capture.type_by_ref(node.ref, first, clear_first=clear_first)
            for character in rest:
                if not typed:
                    break
                await asyncio.sleep(delay_s)
                if self._closed:
                    raise RuntimeError("The accessibility session was closed")
                # The page may have moved the focus on, as for a one-digit field
                typed = await capture.insert_text(character)
            if not typed:
                raise RuntimeError("The text could not be typed into the element")
            if press_enter and not await capture.press_enter():
                raise RuntimeError("Enter was not pressed")


def _serve(loop: asyncio.AbstractEventLoop) -> None:
    asyncio.set_event_loop(loop)
    try:
        loop.run_forever()
    finally:
        loop.close()


async def _leave(capture: IAccessibilityCapture) -> None:
    try:
        await capture.disconnect()
    except Exception:
        logger.warning("Accessibility disconnect failed", exc_info=True)


def _shut_down(
    loop: asyncio.AbstractEventLoop,
    thread: threading.Thread,
    lock: asyncio.Lock,
    operations: set[Future[Any]],
    sources: dict[TabKey, _Source],
    uia_initializers: list[Any],
) -> None:
    async def disconnect_all() -> None:
        try:
            # A stopped loop would not hand their results to the callers
            pending = [asyncio.wrap_future(future) for future in list(operations)]
            await asyncio.gather(*pending, return_exceptions=True)
            async with lock:  # one that was given up may still be in progress
                # Together, as each may have to wait for a runner that hangs
                await asyncio.gather(*(_leave(s.capture) for s in sources.values()))
                for initializer in uia_initializers:
                    initializer.Uninitialize()
        finally:
            loop.stop()

    asyncio.run_coroutine_threadsafe(disconnect_all(), loop)
    if threading.current_thread() is not thread:
        thread.join(_CLOSE_TIMEOUT_S)
        if thread.is_alive():
            logger.warning("Accessibility is still busy; it disconnects when done")


def _refuse_mock_run() -> None:
    from ...config.execution_mode import get_execution_mode
    from ...config.framework_settings import FrameworkSettings
    from ...mock.mock_mode_manager import MockModeManager

    if (
        get_execution_mode().is_mock()
        or FrameworkSettings.get_instance().core.mock
        or MockModeManager.is_mock_mode()
    ):
        raise RuntimeError(
            "A mock run cannot use accessibility targets: they act on the real screen"
        )


def _capture_config(target: AccessibilityTarget) -> HALConfig:
    """Choose the backend: the target's page when it names one, else the HAL's."""
    from ..config import get_config

    config = get_config()
    written = target.model_fields_set
    if not written & {"cdp_host", "cdp_port"} and target.cdp_page_url is None:
        return config
    changes: dict[str, Any] = {"accessibility_backend": "cdp"}
    if "cdp_host" in written:
        changes["accessibility_cdp_host"] = target.cdp_host
    if "cdp_port" in written:
        changes["accessibility_cdp_port"] = target.cdp_port
    if target.cdp_page_url is not None:
        changes["accessibility_cdp_page_url"] = target.cdp_page_url
    return dataclasses.replace(config, **changes)


def _may_move(config: HALConfig, vanishing: bool) -> bool:
    """Tell whether an action may go on in another tab when its first one is closed.

    An address tells which tab takes its place. Without one the action stays, whatever
    other actions chose meanwhile. So does VANISH, for which another tab proves nothing.
    """
    return config.accessibility_cdp_page_url is not None and not vanishing


def _source_key(config: HALConfig) -> TabKey:
    return (
        config.accessibility_backend.lower(),
        config.accessibility_cdp_host,
        config.accessibility_cdp_port,
        config.accessibility_cdp_page_url,
    )


async def _create_capture(config: HALConfig) -> IAccessibilityCapture | None:
    from .. import initialization

    # On a thread of its own: inside a running loop the factory cannot ask
    # whether the runner is available, and never picks it
    with ThreadPoolExecutor(max_workers=1) as pool:
        return await asyncio.get_running_loop().run_in_executor(
            pool, initialization._create_accessibility_capture, config
        )


def _wanted_roles(role: str | list[str] | None) -> set[AccessibilityRole] | None:
    if not role:
        return None
    wanted: set[AccessibilityRole] = set()
    for name in [role] if isinstance(role, str) else role:
        try:
            found = AccessibilityRole(name.strip().lower())
        except ValueError:
            raise ValueError(f"Unknown accessibility role '{name}'") from None
        wanted.add(found)
        for same in _SAME_ROLES:
            if found in same:
                wanted |= same
    return wanted


def _walk(node: AccessibilityNode) -> Iterator[AccessibilityNode]:
    yield node
    for child in node.children:
        yield from _walk(child)


def _matches(
    node: AccessibilityNode,
    target: AccessibilityTarget,
    roles: set[AccessibilityRole] | None,
) -> bool:
    # Scrolled out of view or minimized: a click would hit something else
    if node.state.is_hidden:
        return False
    if target.ref and node.ref != target.ref:
        return False
    if roles is not None and node.role not in roles:
        return False
    # A page is named after its title, which is often the name of a button in it
    if (
        roles is None
        and not target.ref
        and node.role is AccessibilityRole.DOCUMENT
        and not node.state.is_editable
    ):
        return False
    if target.name and node.name != target.name:
        return False
    if target.name_contains and target.name_contains not in (node.name or ""):
        return False
    return target.is_interactive is None or node.is_interactive == target.is_interactive


def _only_match(matching: list[AccessibilityNode]) -> AccessibilityNode | None:
    """Get the element that a lookup matched, or None when it matched several.

    What is inside a control and no control itself, such as its text, counts as a part of
    it. A part is never the only match: the page can handle a click on each part.
    """
    parts = {
        id(part)
        for control in matching
        if control.is_interactive
        for part in _walk(control)
        if part is not control and not part.is_interactive
    }
    others = [node for node in matching if id(node) not in parts]
    return others[0] if len(others) == 1 else None


def _criteria(element: ElementRef) -> Callable[[AccessibilityNode], bool] | None:
    """Get what tells whether an element is still the one that was asked for.

    It must match its target. One of several matches must have kept its role and name
    too: a page that uses its elements again for other items can give it that of another.
    None, for the role and name alone, when the target does not say or picked by ref.
    """
    target = element.target
    if target is None or target.ref:
        return None
    roles = _wanted_roles(target.role)
    kept = element.role, element.name
    return lambda node: _matches(node, target, roles) and (
        element.is_only_match or (node.role.value, node.name) == kept
    )


def _rank(node: AccessibilityNode) -> int:
    """Order controls before disabled ones, and those before anything else."""
    if node.role in _CONTAINER_ROLES:
        return 2
    # A browser page does not call a disabled control interactive
    if node.state.is_disabled:
        return 1
    return 0 if node.is_interactive else 2


def _is_text_field(node: AccessibilityNode) -> bool:
    if node.state.is_disabled or node.state.is_readonly:
        return False
    return node.role in _TEXT_FIELD_ROLES or node.state.is_editable
