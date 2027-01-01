"""The visual search navigation runs before it moves, and what it does with the answer."""

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from qontinui import navigation_api, navigation_visibility, registry
from qontinui.action_executors.find_state import FindStateExecutor
from qontinui.action_executors.navigation import NavigationActionExecutor
from qontinui.actions.data_operations import VariableContext
from qontinui.actions.find import FindAction, FindResult
from qontinui.config import Action, get_typed_config
from qontinui.config.state_loader import load_states_from_config
from qontinui.exceptions import ActionExecutionError
from qontinui.find.screenshot import PureActionsScreenshotProvider
from qontinui.json_executor.config_parser import State as ConfigState
from qontinui.model.element import Image
from qontinui.model.state.state_image import StateImage
from qontinui.model.state.state_service import StateService


@pytest.fixture(autouse=True)
def _reset_navigation():
    navigation_api.reset_for_tests()
    registry.clear_all()
    yield
    navigation_api.reset_for_tests()
    registry.clear_all()


class _Screen:
    """Stands in for the find: images in `visible` are found, `errors` fail."""

    def __init__(self) -> None:
        self.visible: set[str] = set()
        self.errors: dict[str, str] = {}
        self.searched: list[str] = []
        self.monitors: set[int | None] = set()
        self.similarities: list[float] = []

    def _look(self, name: str, options: Any) -> FindResult:
        self.searched.append(name)
        self.monitors.add(getattr(options, "monitor_index", None))
        self.similarities.append(getattr(options, "similarity", 0.0))
        kind = self.errors.get(name)
        if kind == "raise":
            raise RuntimeError("capture broke")
        if kind == "timeout":
            raise TimeoutError
        if kind == "debug_data":
            return FindResult(pattern_name=name, debug_data={"error": "capture broke"})
        return FindResult(pattern_name=name, found=name in self.visible)


@pytest.fixture
def screen(monkeypatch: pytest.MonkeyPatch) -> _Screen:
    screen = _Screen()

    async def find(_self: Any, pattern: Any, options: Any = None, *_: Any) -> Any:
        if isinstance(pattern, list):
            return [screen._look(p.name, options) for p in pattern]
        return screen._look(pattern.name, options)

    monkeypatch.setattr(FindAction, "find", find)
    return screen


class _Workflows:
    def __init__(self) -> None:
        self.ran: list[str] = []

    def execute_workflow(
        self, workflow_id: str, context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.ran.append(workflow_id)
        return {"success": True}


def _register(image_id: str) -> None:
    pixels = np.zeros((4, 4, 3), dtype=np.uint8)
    registry.register_image(image_id, Image.from_numpy(pixels, name=image_id))


def _state(name: str, *images: list[str], initial: bool = False) -> dict[str, Any]:
    """A state with one StateImage per list of pattern image ids."""
    for patterns in images:
        for image_id in patterns:
            _register(image_id)
    return {
        "id": f"id-{name}",
        "name": name,
        "isInitial": initial,
        "stateImages": [
            {
                "id": f"si-{name}-{index}",
                "name": f"si-{name}-{index}",
                "patterns": [{"imageId": image_id} for image_id in patterns],
            }
            for index, patterns in enumerate(images)
        ],
    }


def _transition(name: str, source: str, target: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": name,
        "fromState": f"id-{source}",
        "toState": f"id-{target}",
        "inlineWorkflows": [{"id": name, "actions": [{"type": "WAIT"}]}],
        **extra,
    }


def _load(states: list[dict[str, Any]], transitions: list[dict[str, Any]]) -> _Workflows:
    navigation_api.load_configuration({"states": states, "transitions": transitions})
    workflows = _Workflows()
    navigation_api.set_workflow_executor(workflows)
    return workflows


def _a_to_b(*b_images: list[str], **extra: Any) -> _Workflows:
    """An imageless initial state A and a transition to B."""
    return _load(
        [_state("A", initial=True), _state("B", *(b_images or (["b"],)))],
        [_transition("a-b", "A", "B", **extra)],
    )


def _active() -> set[str]:
    return set(navigation_api.get_active_states())


@pytest.mark.timeout(120)
async def test_open_states_from_a_running_loop_does_not_block(screen: _Screen):
    workflows = _a_to_b()

    started = time.monotonic()
    assert navigation_api.open_states(["B"])

    assert time.monotonic() - started < 20
    assert screen.searched == ["b"]
    assert workflows.ran == ["a-b"]


async def test_open_states_async_searches_on_the_running_loop(screen: _Screen):
    screen.visible = {"b"}
    workflows = _a_to_b()

    assert await navigation_api.open_states_async(["B"], monitor_index=2)

    assert screen.monitors == {2}
    assert workflows.ran == []


@pytest.mark.parametrize("error", ["raise", "timeout", "debug_data"])
def test_search_error_fails_navigation_and_runs_no_transition(screen: _Screen, error: str):
    screen.errors = {"b": error}
    workflows = _a_to_b()

    with pytest.raises(Exception, match="'B'") as raised:
        navigation_api.open_states(["B"])

    assert type(raised.value).__name__ == "VisualSearchError"
    assert workflows.ran == []
    assert _active() == {"A"}


def test_pattern_that_cannot_be_built_fails_navigation(
    screen: _Screen, monkeypatch: pytest.MonkeyPatch
):
    workflows = _a_to_b()

    def broken(_self: Any, _image: Any) -> Any:
        raise ValueError("bad mask")

    monkeypatch.setattr(StateImage, "to_pattern", broken)

    with pytest.raises(Exception, match="bad mask"):
        navigation_api.open_states(["B"])

    assert workflows.ran == []


def test_state_found_despite_an_errored_search_is_decided(screen: _Screen):
    screen.errors = {"b-broken": "raise"}
    screen.visible = {"b"}
    workflows = _a_to_b(["b-broken"], ["b"])

    assert navigation_api.open_state("B")

    assert workflows.ran == []


def test_visible_target_is_remembered_active(screen: _Screen):
    screen.visible = {"b"}
    workflows = _a_to_b()

    assert navigation_api.open_state("B")

    assert workflows.ran == []
    assert _active() == {"A", "B"}


def test_second_pattern_of_a_state_image_is_enough(screen: _Screen):
    screen.visible = {"b-dark"}
    workflows = _a_to_b(["b-light", "b-dark"])

    assert navigation_api.open_state("B")

    assert workflows.ran == []


def test_pattern_registered_for_a_state_image_is_searched(screen: _Screen):
    screen.visible = {"b-hover"}
    states = [_state("A", initial=True), _state("B", ["b"])]
    _register("b-hover")
    registry.register_state_image_patterns("si-B-0", ["b", "b-hover"])
    workflows = _load(states, [_transition("a-b", "A", "B")])

    assert navigation_api.open_state("B")

    assert workflows.ran == []


def test_target_no_longer_on_screen_is_navigated_to_again(screen: _Screen):
    workflows = _a_to_b(staysVisible=True)
    assert navigation_api.open_state("B")
    assert _active() == {"A", "B"}

    # The screen leaves B without any transition
    assert navigation_api.open_state("B")

    assert workflows.ran == ["a-b", "a-b"]


def test_integer_state_identifier_is_accepted(screen: _Screen):
    workflows = _a_to_b()
    state_id = navigation_api._state_service.get_state_by_name("B").id

    assert navigation_api.open_states([state_id])

    assert workflows.ran == ["a-b"]
    assert not navigation_api.open_states([999])


def test_set_active_states_replaces_the_active_set(screen: _Screen):
    _a_to_b()
    b_id = navigation_api._state_service.get_state_by_name("B").id

    navigation_api.set_active_states(["id-B"])
    assert _active() == {"B"}

    navigation_api.set_active_states([b_id])
    assert _active() == {"B"}

    with pytest.raises(ValueError, match="nope"):
        navigation_api.set_active_states(["id-A", "nope"])
    assert _active() == {"B"}


def test_set_active_states_needs_a_loaded_configuration():
    with pytest.raises(RuntimeError):
        navigation_api.set_active_states([])


def _state_b(**settings: Any) -> ConfigState:
    patterns = [{"imageId": "b"}]
    state_image = {"id": "si-B-0", "name": "si-B-0", "patterns": patterns, **settings}
    return ConfigState(id="id-B", name="B", stateImages=[state_image])


def _context(monitor_index: int | None = None, state_b: ConfigState | None = None) -> Any:
    """An execution context over the config model of states A and B."""
    state_b = state_b or _state_b()
    events: list[tuple[bool, dict]] = []
    return SimpleNamespace(
        config=SimpleNamespace(state_map={"id-B": state_b}, states=[state_b]),
        state_executor=object(),
        monitor_index=monitor_index,
        variable_context=None,
        matches_found=0,
        events=events,
        emit_action_event=lambda _type, _id, ok, data: events.append((ok, data)),
    )


def _action(action_type: str) -> Action:
    return Action(id="act", type=action_type, config={"stateIds": ["id-B"]})


async def _run(executor_class: Any, action_type: str, context: Any) -> bool:
    action = _action(action_type)
    return await executor_class(context).execute(action, get_typed_config(action))


async def test_go_to_state_action_works_on_the_config_model(screen: _Screen):
    workflows = _a_to_b()
    context = _context(monitor_index=1)

    assert await _run(NavigationActionExecutor, "GO_TO_STATE", context)

    assert workflows.ran == ["a-b"]
    assert screen.monitors == {1}


def test_an_image_is_searched_on_its_own_monitor(screen: _Screen):
    state_b = _state("B", ["b"])
    state_b["stateImages"][0]["monitors"] = [1]
    screen.visible = {"b"}
    workflows = _load([_state("A", initial=True), state_b], [_transition("a-b", "A", "B")])

    assert navigation_api.open_states(["B"], monitor_index=0)

    assert screen.monitors == {1}
    assert workflows.ran == []


def test_a_legacy_image_is_searched_on_the_monitor_it_is_registered_with(
    screen: _Screen,
):
    pixels = np.zeros((4, 4, 3), dtype=np.uint8)
    registry.register_image("b", Image.from_numpy(pixels, name="b"), monitors=[1])
    state_b = {"id": "id-B", "name": "B", "identifyingImages": ["b"]}
    screen.visible = {"b"}
    _load([_state("A", initial=True), state_b], [_transition("a-b", "A", "B")])

    assert navigation_api.open_states(["B"], monitor_index=0)

    assert screen.monitors == {1}


async def test_go_to_state_action_reports_the_search_error(screen: _Screen):
    screen.errors = {"b": "raise"}
    workflows = _a_to_b()
    context = _context()

    with pytest.raises(ActionExecutionError, match="capture broke"):
        await _run(NavigationActionExecutor, "GO_TO_STATE", context)

    assert workflows.ran == []


@pytest.mark.parametrize("visible, expected", [({"b"}, True), (set(), False)])
async def test_find_state_action_works_on_the_config_model(
    screen: _Screen, visible: set[str], expected: bool
):
    _register("b")
    screen.visible = visible
    context = _context()

    assert await _run(FindStateExecutor, "FIND_STATE", context) is expected

    assert screen.searched == ["b"]


async def test_a_state_outside_its_configured_region_is_not_visible(
    monkeypatch: pytest.MonkeyPatch,
):
    await _check_visibility_in_region(monkeypatch, x=0, visible=False)


async def test_a_state_inside_its_configured_region_is_visible(
    monkeypatch: pytest.MonkeyPatch,
):
    await _check_visibility_in_region(monkeypatch, x=80, visible=True)


async def _check_visibility_in_region(
    monkeypatch: pytest.MonkeyPatch, x: int, visible: bool
):
    """The real matcher, on a screen that shows the image at (100, 20)."""
    pixels = np.random.default_rng(0).integers(0, 256, (80, 200, 3), dtype=np.uint8)
    monkeypatch.setattr("qontinui.hal.factory.HALFactory.get_screen_capture", lambda: None)
    monkeypatch.setattr(
        PureActionsScreenshotProvider, "capture", lambda _self, monitor=None: pixels
    )
    monkeypatch.setattr(
        PureActionsScreenshotProvider, "frame_origin", lambda _self, monitor=None: (0, 0)
    )
    image = Image.from_numpy(pixels[20:44, 100:130].copy(), name="b")
    registry.register_image("b", image)
    region = {"id": "r", "name": "r", "x": x, "y": 0, "width": 80, "height": 80}
    state_b = _state_b(searchRegions=[region])

    assert await _run(FindStateExecutor, "FIND_STATE", _context(state_b=state_b)) is visible

    navigation_api.reset_for_tests()
    state = state_b.model_dump(by_alias=True)
    workflows = _load([_state("A", initial=True), state], [_transition("a-b", "A", "B")])
    registry.register_image("b", image)
    assert navigation_api.open_states(["B"])
    assert workflows.ran == ([] if visible else ["a-b"])


@pytest.mark.parametrize("visible, active", [({"b"}, ["id-B"]), (set(), [])])
async def test_find_state_action_stores_the_active_states(
    screen: _Screen, visible: set[str], active: list[str]
):
    _register("b")
    screen.visible = visible
    context = _context()
    context.variable_context = VariableContext({"active": ["from an earlier search"]})
    config = {"stateIds": ["id-B"], "outputVariable": "active"}
    action = Action(id="act", type="FIND_STATE", config=config)

    await FindStateExecutor(context).execute(action, get_typed_config(action))

    assert context.variable_context.get("active") == active


async def test_find_state_action_does_not_read_an_error_as_absent(screen: _Screen):
    _register("b")
    screen.errors = {"b": "debug_data"}

    with pytest.raises(ActionExecutionError, match="capture broke"):
        await _run(FindStateExecutor, "FIND_STATE", _context())


def _a_b_c() -> _Workflows:
    """A imageless and initial; B and C have images; the default staysVisible."""
    return _load(
        [_state("A", initial=True), _state("B", ["b"]), _state("C", ["c"])],
        [_transition("a-b", "A", "B"), _transition("c-b", "C", "B")],
    )


def test_left_screen_is_recovered_from_what_is_visible(screen: _Screen):
    workflows = _a_b_c()
    assert navigation_api.open_state("B")
    assert _active() == {"B"}

    # The screen goes from B to C without any transition
    screen.visible = {"c"}
    assert navigation_api.open_state("B")

    assert workflows.ran == ["a-b", "c-b"]
    assert _active() == {"B"}


def test_unknown_position_fails_and_says_so(screen: _Screen):
    workflows = _a_b_c()
    assert navigation_api.open_state("B")

    # The screen leaves B and shows no state at all
    with pytest.raises(Exception, match="No state is remembered as active"):
        navigation_api.open_state("B")
    assert workflows.ran == ["a-b"]
    assert _active() == set()

    screen.visible = {"c"}
    assert navigation_api.open_state("B")
    assert workflows.ran == ["a-b", "c-b"]


def _with_unregistered_variation(screen: _Screen) -> list[dict[str, Any]]:
    states = [_state("A", initial=True), _state("B", ["b"])]
    states[1]["stateImages"][0]["patterns"].append({"imageId": "b-dark"})
    return states


def test_unregistered_variation_leaves_a_state_undecided(screen: _Screen):
    workflows = _load(_with_unregistered_variation(screen), [_transition("a-b", "A", "B")])

    with pytest.raises(Exception, match="b-dark"):
        navigation_api.open_state("B")

    assert workflows.ran == []
    assert _active() == {"A"}

    screen.visible = {"b"}
    assert navigation_api.open_state("B")
    assert workflows.ran == []


def test_state_whose_every_image_is_unregistered_is_undecided(screen: _Screen):
    states = [_state("A", initial=True), _state("B", ["b"])]
    states[1]["stateImages"][0]["patterns"] = [{"imageId": "nowhere"}]
    registry.clear_images()
    workflows = _load(states, [_transition("a-b", "A", "B")])

    with pytest.raises(Exception, match="nowhere"):
        navigation_api.open_state("B")

    assert workflows.ran == []


async def test_find_state_does_not_read_an_unregistered_variation_as_absent(
    screen: _Screen,
):
    _register("b")
    context = _context()
    image = context.config.state_map["id-B"].identifying_images[0]
    image.patterns.append(image.patterns[0].model_copy(update={"image_id": "b-dark"}))

    with pytest.raises(ActionExecutionError, match="b-dark"):
        await _run(FindStateExecutor, "FIND_STATE", context)

    screen.visible = {"b"}
    assert await _run(FindStateExecutor, "FIND_STATE", context)


def test_search_timeout_bounds_sync_open_states(
    monkeypatch: pytest.MonkeyPatch,
):
    release = threading.Event()

    async def hang(_self: Any, *_: Any) -> Any:
        await asyncio.to_thread(release.wait, 60)
        return FindResult()

    monkeypatch.setattr(FindAction, "find", hang)
    monkeypatch.setattr(navigation_visibility, "SEARCH_TIMEOUT_SECONDS", 0.2)
    _a_to_b()

    started = time.monotonic()
    try:
        with pytest.raises(Exception, match="TimeoutError"):
            navigation_api.open_states(["B"])
        assert time.monotonic() - started < 30
    finally:
        release.set()


@pytest.mark.parametrize(
    "threshold, similarity, expected",
    [
        (None, None, 0.85),
        (0.93, None, 0.93),
        (0.93, 0.6, 0.6),
        (0.93, 0.0, 0.0),
        (None, 1.5, 1.0),
        (None, -0.5, 0.0),
        (1.5, None, 1.0),
        (-0.5, None, 0.0),
    ],
    ids=[
        "default",
        "state-image",
        "pattern",
        "pattern-zero",
        "pattern-above-one",
        "pattern-below-zero",
        "state-image-above-one",
        "state-image-below-zero",
    ],
)
async def test_find_state_and_navigation_search_at_the_same_similarity(
    screen: _Screen,
    threshold: float | None,
    similarity: float | None,
    expected: float,
):
    state = _state("B", ["b"])
    if threshold is not None:
        state["stateImages"][0]["threshold"] = threshold
    if similarity is not None:
        state["stateImages"][0]["patterns"][0]["similarity"] = similarity
    _load([_state("A", initial=True), state], [_transition("a-b", "A", "B")])
    screen.visible = {"b"}
    context = _context()
    context.config.state_map["id-B"] = ConfigState(**state)

    assert navigation_api.open_state("B")
    assert await _run(FindStateExecutor, "FIND_STATE", context)

    assert screen.similarities == [expected] * 2


def _similarity_by_image(screen: _Screen) -> dict[str, float]:
    return dict(zip(screen.searched, screen.similarities, strict=True))


async def test_a_patterns_own_similarity_is_used_by_navigation(screen: _Screen):
    state = _state("B", ["b-light", "b-dark", "b-hover"])
    state["stateImages"][0]["threshold"] = 0.8
    patterns = state["stateImages"][0]["patterns"]
    patterns[0]["similarity"] = 0.95
    patterns[1]["similarity"] = 0.6
    patterns.append({"imageId": "b-light", "similarity": 0.1})
    _load([_state("A", initial=True), state], [_transition("a-b", "A", "B")])

    assert await navigation_api.open_states_async(["B"])

    assert _similarity_by_image(screen) == {
        "b-light": 0.95,
        "b-dark": 0.6,
        "b-hover": 0.8,
    }


async def test_a_stand_in_image_takes_the_first_patterns_similarity(screen: _Screen):
    state = _state("B", ["b"])
    state["stateImages"][0]["patterns"] = [{"imageId": "nowhere", "similarity": 0.95}]
    _register("si-B-0")
    _load([_state("A", initial=True), state], [_transition("a-b", "A", "B")])
    context = _context()
    context.config.state_map["id-B"] = ConfigState(**state)
    screen.visible = {"si-B-0"}

    assert navigation_api.open_state("B")
    assert await _run(FindStateExecutor, "FIND_STATE", context)

    assert screen.similarities == [0.95] * 2


def test_similarity_that_is_no_number_is_refused(screen: _Screen):
    state = _state("B", ["b"])
    state["stateImages"][0]["patterns"][0]["similarity"] = "high"

    with pytest.raises(Exception, match="similarity of image 'b' is not a number"):
        _load([state], [])


@pytest.mark.parametrize("similarity", [None, 0.9])
def test_a_registered_value_that_is_no_image_is_reported_by_the_search(
    screen: _Screen, similarity: float | None
):
    state = _state("B", ["b"])
    state["stateImages"][0]["patterns"][0]["similarity"] = similarity
    registry.register_image("b", "b.png")  # type: ignore[arg-type]
    _load([state], [])

    with pytest.raises(Exception, match="could not build a pattern"):
        navigation_api.open_state("B")


def test_unknown_image_key_is_refused(screen: _Screen):
    state = {"id": "id-B", "name": "B", "identifying_images": ["b"]}

    (error,) = load_states_from_config({"states": [state]}, StateService())

    assert "'identifying_images'" in error and "'stateImages'" in error
    with pytest.raises(Exception, match="identifying_images"):
        _load([state], [])


@pytest.mark.parametrize("images", [{"id": "si"}, "b", None])
def test_non_list_state_images_is_refused(screen: _Screen, images: Any):
    state = {"id": "id-B", "name": "B", "stateImages": images}

    with pytest.raises(Exception, match="stateImages must be a list"):
        _load([state], [])


def _shared_bar(state: dict[str, Any], index: int = -1) -> dict[str, Any]:
    """Mark one of a state's StateImages as shared with other states."""
    state["stateImages"][index]["shared"] = True
    return state


@pytest.mark.parametrize("c_images", [(["bar"],), (["c"], ["bar"])], ids=["only", "beside-its-own"])
def test_shared_image_alone_does_not_activate_a_state(
    screen: _Screen, c_images: tuple[list[str], ...]
):
    workflows = _load(
        [
            _state("A", initial=True),
            _state("B", ["b"]),
            _shared_bar(_state("C", *c_images)),
        ],
        [_transition("a-b", "A", "B"), _transition("c-b", "C", "B")],
    )
    assert navigation_api.open_state("B")

    screen.visible = {"bar"}
    with pytest.raises(Exception, match="No state is remembered as active"):
        navigation_api.open_state("B")

    assert workflows.ran == ["a-b"]


def test_shared_image_does_not_confirm_a_target_that_has_its_own(screen: _Screen):
    screen.visible = {"bar"}
    workflows = _load(
        [_state("A", initial=True), _shared_bar(_state("B", ["b"], ["bar"]))],
        [_transition("a-b", "A", "B")],
    )

    assert navigation_api.open_state("B")

    assert workflows.ran == ["a-b"]


async def test_find_state_does_not_accept_a_shared_image_for_a_distinct_one(
    screen: _Screen,
):
    _register("b")
    _register("bar")
    screen.visible = {"bar"}
    context = _context()
    images = context.config.state_map["id-B"].identifying_images
    images.append(
        images[0].model_copy(
            update={
                "id": "si-bar",
                "shared": True,
                "patterns": [images[0].patterns[0].model_copy(update={"image_id": "bar"})],
            }
        )
    )

    assert not await _run(FindStateExecutor, "FIND_STATE", context)


def test_imageless_memory_does_not_outrank_another_state_on_screen(screen: _Screen):
    workflows = _load(
        [_state("A", initial=True), _state("B", ["b"]), _state("C", ["c"])],
        [
            _transition("a-b", "A", "B", staysVisible=True),
            _transition("c-b", "C", "B"),
        ],
    )
    assert navigation_api.open_state("B")
    assert _active() == {"A", "B"}

    screen.visible = {"c"}
    assert navigation_api.open_state("B")

    assert workflows.ran == ["a-b", "c-b"]


def _b_from_c_or_d() -> _Workflows:
    workflows = _load(
        [
            _state("A", initial=True),
            _state("B", ["b"]),
            _state("C", ["c"]),
            _state("D", ["d"]),
        ],
        [_transition("c-b", "C", "B"), _transition("d-b", "D", "B")],
    )
    navigation_api.set_active_states(["id-C"])
    return workflows


def test_remembered_state_that_left_the_screen_is_not_navigated_from(
    screen: _Screen,
):
    screen.visible = {"d"}
    workflows = _b_from_c_or_d()

    assert navigation_api.open_state("B")

    assert workflows.ran == ["d-b"]


def test_remembered_state_that_cannot_be_searched_fails_navigation(screen: _Screen):
    screen.errors = {"c": "raise"}
    workflows = _b_from_c_or_d()

    with pytest.raises(Exception, match="'C'"):
        navigation_api.open_state("B")

    assert workflows.ran == []


def test_pattern_without_an_image_id_is_skipped_when_others_resolve(screen: _Screen):
    states = [_state("A", initial=True), _state("B", ["b"])]
    states[1]["stateImages"][0]["patterns"].append({})
    workflows = _load(states, [_transition("a-b", "A", "B")])

    assert navigation_api.open_state("B")

    assert workflows.ran == ["a-b"]


def test_missing_image_is_never_named_none(screen: _Screen):
    states = [_state("A", initial=True), _state("B", ["b"])]
    states[1]["stateImages"] = [{"patterns": [{}]}]
    registry.clear_images()
    workflows = _load(states, [_transition("a-b", "A", "B")])

    with pytest.raises(Exception, match="unnamed") as raised:
        navigation_api.open_state("B")

    assert "'None'" not in str(raised.value)
    assert workflows.ran == []


async def test_find_state_skips_a_pattern_without_an_image_id(screen: _Screen):
    _register("b")
    context = _context()
    image = context.config.state_map["id-B"].identifying_images[0]
    image.patterns.append(image.patterns[0].model_copy(update={"image_id": None}))

    assert not await _run(FindStateExecutor, "FIND_STATE", context)


async def test_find_state_reads_the_image_key_the_loader_reads(screen: _Screen):
    _register("b")
    screen.visible = {"b"}
    state = _state("B", ["b"])
    state["stateImages"][0]["patterns"] = [{"image": "b"}]
    context = _context()
    context.config.state_map["id-B"] = ConfigState(**state)

    assert await _run(FindStateExecutor, "FIND_STATE", context)


def test_persistent_header_does_not_hide_where_the_screen_went(screen: _Screen):
    screen.visible = {"h", "d"}
    workflows = _load(
        [
            _state("A", initial=True),
            _state("B", ["b"]),
            _state("C", ["c"]),
            _state("D", ["d"]),
            _state("H", ["h"]),
        ],
        [_transition("c-b", "C", "B"), _transition("d-b", "D", "B")],
    )
    navigation_api.set_active_states(["id-H", "id-C"])

    assert navigation_api.open_state("B")

    assert workflows.ran == ["d-b"]


def test_state_on_screen_outranks_one_remembered_by_a_shared_image(screen: _Screen):
    screen.visible = {"d", "bar"}
    workflows = _load(
        [
            _state("A", initial=True),
            _state("B", ["b"]),
            _shared_bar(_state("C", ["bar"])),
            _state("D", ["d"]),
        ],
        # Only C leads to B, so believing C would send input
        [_transition("c-b", "C", "B")],
    )
    navigation_api.set_active_states(["id-C"])

    assert not navigation_api.open_state("B")

    assert workflows.ran == []
    assert _active() == {"D"}


@pytest.mark.parametrize("kind", ["imageless", "shared"])
def test_header_does_not_hide_the_state_shown_behind_an_unconfirmed_memory(
    screen: _Screen, kind: str
):
    """The header confirms itself only, not that C is still the screen shown."""
    screen.visible = {"h", "d", "bar"}
    c = _state("C") if kind == "imageless" else _shared_bar(_state("C", ["bar"]))
    workflows = _load(
        [_state("B", ["b"]), c, _state("D", ["d"]), _state("H", ["h"])],
        [_transition("c-b", "C", "B"), _transition("d-b", "D", "B")],
    )
    navigation_api.set_active_states(["id-H", "id-C"])

    assert navigation_api.open_state("B")

    assert workflows.ran == ["d-b"]


def _a_to_b_with_c_failing(screen: _Screen) -> _Workflows:
    screen.errors = {"c": "raise"}
    return _load(
        [
            _state("A", initial=True),
            _state("B", ["b"]),
            _state("C", ["c"]),
            _state("H", ["h"]),
        ],
        [_transition("a-b", "A", "B")],
    )


async def test_unconfirmed_memory_with_a_failed_search_runs_no_transition(
    screen: _Screen,
):
    workflows = _a_to_b_with_c_failing(screen)

    with pytest.raises(navigation_visibility.VisualSearchError, match="'C'"):
        await navigation_api.open_states_async(["B"])

    assert workflows.ran == []


def test_header_does_not_vouch_for_an_unconfirmed_memory_when_a_search_failed(
    screen: _Screen,
):
    screen.visible = {"h"}
    workflows = _a_to_b_with_c_failing(screen)
    navigation_api.set_active_states(["id-A", "id-H"])

    with pytest.raises(navigation_visibility.VisualSearchError, match="'C'"):
        navigation_api.open_state("B")

    assert workflows.ran == []


def test_imageless_start_with_nothing_else_on_screen_still_navigates(screen: _Screen):
    workflows = _a_b_c()

    assert navigation_api.open_state("B")

    assert set(screen.searched) == {"b", "c"}
    assert workflows.ran == ["a-b"]


def test_confirmed_target_needs_no_further_search(screen: _Screen):
    screen.visible = {"b"}
    screen.errors = {"c": "raise"}
    workflows = _a_b_c()

    assert navigation_api.open_state("B")

    assert screen.searched == ["b"]
    assert workflows.ran == []


def test_target_on_screen_needs_no_decided_search(screen: _Screen):
    """Nothing would run from the unconfirmed memory, so C does not matter."""
    screen.visible = {"t"}
    screen.errors = {"c": "raise"}
    workflows = _load(
        [
            _state("A", initial=True),
            _state("M", ["m"]),
            _state("T", ["t"]),
            _state("C", ["c"]),
        ],
        [_transition("a-t", "A", "T")],
    )
    navigation_api.set_active_states(["id-A", "id-M"])

    assert navigation_api.open_state("T")

    assert "c" in screen.searched
    assert workflows.ran == []


def test_state_found_elsewhere_outweighs_a_failed_search(screen: _Screen):
    screen.visible = {"d"}
    screen.errors = {"c": "raise"}
    workflows = _load(
        [
            _state("A", initial=True),
            _state("B", ["b"]),
            _state("C", ["c"]),
            _state("D", ["d"]),
        ],
        [_transition("d-b", "D", "B")],
    )

    assert navigation_api.open_state("B")

    assert workflows.ran == ["d-b"]


def test_confirmed_memory_needs_no_further_search(screen: _Screen):
    screen.visible = {"h"}
    workflows = _load(
        [_state("H", ["h"], initial=True), _state("B", ["b"]), _state("C", ["c"])],
        [_transition("h-b", "H", "B")],
    )
    navigation_api.set_active_states(["id-H"])

    assert navigation_api.open_state("B")

    assert set(screen.searched) == {"h", "b"}
    assert workflows.ran == ["h-b"]


def test_missing_memory_has_the_other_states_searched(screen: _Screen):
    """T is confirmed, but M is gone, so what else is shown must be recorded."""
    screen.visible = {"t", "d"}
    _load(
        [_state("M", ["m"]), _state("T", ["t"]), _state("D", ["d"])],
        [_transition("m-t", "M", "T")],
    )
    navigation_api.set_active_states(["id-M"])

    assert navigation_api.open_state("T")

    assert _active() == {"T", "D"}


def test_missing_memory_alone_does_not_ask_for_a_decided_search(screen: _Screen):
    """H is confirmed and M is refuted: no memory is left open, so H suffices."""
    screen.visible = {"h"}
    screen.errors = {"c": "raise"}
    workflows = _load(
        [
            _state("H", ["h"]),
            _state("M", ["m"]),
            _state("B", ["b"]),
            _state("C", ["c"]),
        ],
        [_transition("h-b", "H", "B")],
    )
    navigation_api.set_active_states(["id-H", "id-M"])

    assert navigation_api.open_state("B")

    assert workflows.ran == ["h-b"]


def test_one_visible_target_does_not_stand_in_for_an_empty_memory(screen: _Screen):
    screen.visible = {"h", "d"}
    workflows = _load(
        [_state("H", ["h"]), _state("B", ["b"]), _state("D", ["d"])],
        [_transition("d-b", "D", "B", staysVisible=True)],
    )
    navigation_api.set_active_states([])

    assert navigation_api.open_states(["H", "B"])

    assert workflows.ran == ["d-b"]


@pytest.mark.parametrize("similarity", [None, 0.9])
def test_image_without_pixels_fails_its_search_not_the_load(
    screen: _Screen, similarity: float | None
):
    state = _state("B", ["b"])
    registry.register_image("b", Image(name="b"))
    state["stateImages"][0]["patterns"][0]["similarity"] = similarity
    workflows = _load([_state("A", initial=True), state], [_transition("a-b", "A", "B")])

    with pytest.raises(navigation_visibility.VisualSearchError, match="pixel data"):
        navigation_api.open_state("B")

    assert workflows.ran == []


def test_remembered_imageless_target_needs_no_decided_search(screen: _Screen):
    screen.errors = {"c": "raise"}
    workflows = _a_to_b_with_c_failing(screen)

    assert navigation_api.open_state("A")

    assert workflows.ran == []


def test_confirmed_start_does_not_settle_an_unconfirmed_memory(screen: _Screen):
    """C may be what replaced A, so nothing runs, not even from H."""
    screen.visible = {"h"}
    screen.errors = {"c": "raise"}
    workflows = _load(
        [
            _state("A", initial=True),
            _state("B", ["b"]),
            _state("C", ["c"]),
            _state("H", ["h"]),
        ],
        [_transition("h-b", "H", "B")],
    )
    navigation_api.set_active_states(["id-A", "id-H"])

    with pytest.raises(navigation_visibility.VisualSearchError, match="'C'"):
        navigation_api.open_state("B")

    assert workflows.ran == []


def test_another_state_on_screen_drops_an_unconfirmed_memory(screen: _Screen):
    screen.visible = {"h", "d"}
    workflows = _load(
        [
            _state("A", initial=True),
            _state("B", ["b"]),
            _state("D", ["d"]),
            _state("H", ["h"]),
        ],
        [_transition("a-b", "A", "B")],
    )
    navigation_api.set_active_states(["id-A", "id-H"])

    assert not navigation_api.open_state("B")

    assert workflows.ran == []
    assert _active() == {"D", "H"}


@pytest.mark.parametrize("images", [["good", "broken"], ["broken", "good"]])
async def test_image_without_pixels_does_not_hide_a_visible_variation(
    screen: _Screen, images: list[str]
):
    state = _state("B", images)
    registry.register_image("broken", Image(name="broken"))
    workflows = _load([_state("A", initial=True), state], [_transition("a-b", "A", "B")])
    screen.visible = {"good"}
    context = _context()
    context.config.state_map["id-B"] = ConfigState(**state)

    assert navigation_api.open_state("B")
    assert await _run(FindStateExecutor, "FIND_STATE", context)

    assert workflows.ran == []


@pytest.mark.parametrize("target", ["A", "M"])
def test_stale_memory_with_a_failed_search_reaches_nothing(screen: _Screen, target: str):
    """M is gone, so C may be what is shown: A is not known to be."""
    screen.errors = {"c": "raise"}
    workflows = _load(
        [_state("A", initial=True), _state("M", ["m"]), _state("C", ["c"])],
        [_transition("a-m", "A", "M")],
    )
    navigation_api.set_active_states(["id-A", "id-M"])

    with pytest.raises(navigation_visibility.VisualSearchError, match="'C'"):
        navigation_api.open_state(target)

    assert workflows.ran == []


def test_search_error_names_each_image(screen: _Screen):
    screen.errors = {"b-light": "raise", "b-dark": "raise"}
    _a_to_b(["b-light", "b-dark"])

    with pytest.raises(navigation_visibility.VisualSearchError, match="b-light.*b-dark"):
        navigation_api.open_state("B")


def _warning(caplog: pytest.LogCaptureFixture) -> str:
    """The one warning about a target seen only by a shared image."""
    (message,) = [m for m in caplog.messages if "may not be on screen" in m]
    return message


@pytest.mark.parametrize("d_shows", [{"d"}, {"d", "d-title"}], ids=["one", "two"])
def test_target_seen_by_a_shared_image_beside_another_state_is_named(
    screen: _Screen, caplog: pytest.LogCaptureFixture, d_shows: set[str]
):
    """The two states may be shown together, so B is kept and nothing runs."""
    screen.visible = {"bar", *d_shows}
    workflows = _load(
        [
            _state("A", initial=True),
            _shared_bar(_state("B", ["bar"])),
            _state("D", ["d"], ["d-title"]),
        ],
        [_transition("a-b", "A", "B")],
    )

    assert navigation_api.open_state("B")

    message = _warning(caplog)
    assert "'B'" in message and "(bar)" in message and "'D'" in message
    assert workflows.ran == []
    assert "B" in _active()


def test_shared_image_of_only_another_visible_state_is_named(
    screen: _Screen, caplog: pytest.LogCaptureFixture
):
    """D alone is shown: its bar is found, and the rest of B is not."""
    screen.visible = {"bar", "d"}
    workflows = _load(
        [
            _state("A", initial=True),
            _shared_bar(_shared_bar(_state("B", ["bar"], ["b-footer"]), 0)),
            _shared_bar(_state("D", ["d"], ["bar"])),
        ],
        [_transition("d-b", "D", "B")],
    )

    assert navigation_api.open_states(["B"])

    message = _warning(caplog)
    assert "'B'" in message and "(bar)" in message and "'D'" in message
    assert workflows.ran == []


def test_confirmed_memory_beside_a_target_seen_by_a_shared_image_is_named(
    screen: _Screen, caplog: pytest.LogCaptureFixture
):
    """The other states are not searched here, as the memory is confirmed."""
    screen.visible = {"bar", "h"}
    workflows = _load(
        [
            _state("H", ["h"], initial=True),
            _shared_bar(_state("B", ["bar"])),
            _state("C", ["c"]),
        ],
        [_transition("h-b", "H", "B")],
    )

    assert navigation_api.open_state("B")

    message = _warning(caplog)
    assert "'B'" in message and "(bar)" in message and "'H'" in message
    assert "c" not in screen.searched
    assert workflows.ran == []


@pytest.mark.parametrize("b_images", [(["bar"],), (["b"], ["bar"])], ids=["alone", "own"])
def test_target_that_is_not_in_doubt_is_not_warned_about(
    screen: _Screen, caplog: pytest.LogCaptureFixture, b_images: tuple[list[str], ...]
):
    """Nothing else is on screen, or B was found by an image of its own."""
    screen.visible = {"bar"} if len(b_images) == 1 else {"b", "bar", "h"}
    _load(
        [_state("H", ["h"], initial=True), _shared_bar(_state("B", *b_images))],
        [_transition("h-b", "H", "B")],
    )

    assert navigation_api.open_state("B")

    assert "may not be on screen" not in caplog.text


def test_registered_value_that_is_no_image_is_that_images_error(screen: _Screen):
    state = _state("B", ["b"])
    registry.register_image("b", "b.png")  # type: ignore[arg-type]
    workflows = _load([_state("A", initial=True), state], [_transition("a-b", "A", "B")])

    with pytest.raises(
        navigation_visibility.VisualSearchError,
        match="state 'B' image 'si-B-0'.*Invalid image type",
    ):
        navigation_api.open_state("B")

    assert workflows.ran == []


async def test_find_state_error_names_the_state_and_the_image(screen: _Screen):
    _register("b")
    screen.errors = {"b": "raise"}

    with pytest.raises(ActionExecutionError, match=r"state 'B' image 'si-B-0' \(b\): "):
        await _run(FindStateExecutor, "FIND_STATE", _context())
