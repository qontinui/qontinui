"""The settings of a configuration reach every action of its run, and end with it."""

import base64
import io
import json
import sys
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from qontinui import navigation_api
from qontinui.actions.find import FindAction, FindOptions
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.config import FindActionConfig
from qontinui.config.framework_settings import get_settings
from qontinui.json_executor import JSONRunner
from qontinui.json_executor.config_parser import ConfigParser
from qontinui.model.element import Pattern
from qontinui.wrappers.time_wrapper import TimeWrapper

from ..cli.test_cli_execution import (
    BUTTON,
    BUTTON_CENTRE,
    FakeInput,
    click,
    click_image,
    mouse,
    to,
    workflow,
    write_config,
)

__all__ = ["mouse"]

Spec = dict[str, Any]
LIBRARY_DEFAULT = 0.85  # QontinuiSettings.similarity_threshold


def png(pixels: np.ndarray) -> str:
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


def states(**state_image: Any) -> list[Spec]:
    """Start, and Menu, which the button identifies."""
    image = {
        "id": "menu-image",
        "name": "Menu image",
        "patterns": [{"id": "p", "imageId": "button"}],
        **state_image,
    }
    return [
        {"id": "s1", "name": "Start", "isInitial": True},
        {"id": "menu", "name": "Menu", "stateImages": [image]},
    ]


BUTTON_TARGET = {"type": "image", "imageIds": ["button"]}
STATE_IMAGE_TARGET = {"type": "stateImage", "stateId": "menu", "imageIds": ["menu-image"]}


def action(action_type: str, **config: Any) -> Spec:
    return {"id": "a", "type": action_type, "config": config}


SEARCHES = {
    "click": [action("CLICK", target=BUTTON_TARGET)],
    "find": [action("FIND", target=STATE_IMAGE_TARGET)],
    "best": [
        action(
            "FIND",
            target={
                "type": "image",
                "imageIds": ["button", "other"],
                "searchOptions": {"searchStrategy": "BEST"},
            },
        )
    ],
    "type": [action("TYPE", text="x", clickTarget=BUTTON_TARGET)],
    "find-state": [action("FIND_STATE", stateIds=["menu"])],
    "navigation": [action("GO_TO_STATE", stateIds=["menu"])],
    "condition": [
        action("IF", condition={"type": "image_exists", "imageId": "button"}, thenActions=[])
    ],
    "foreach": [
        action(
            "LOOP",
            loopType="FOREACH",
            collection={"type": "matches", "target": BUTTON_TARGET},
            actions=[],
        )
    ],
    "called-workflow": [action("RUN_WORKFLOW", workflowId="called")],
}

Run = Callable[..., JSONRunner]


@pytest.fixture
def run(tmp_path: Path) -> Iterator[Run]:
    """Runs a workflow of a configuration with these settings."""
    runners = []

    def run(*actions: Spec, settings: Spec | None = None, **config: Any) -> JSONRunner:
        called = workflow({**click_image("inner", "button")}, workflow_id="called")
        connections = config.pop("connections", {})
        workflow_runs = config.pop("workflow_runs", True)
        path = write_config(
            tmp_path / f"config-{len(runners)}.json",
            [workflow(*actions, **connections), called],
            **{
                "states": states(),
                "images": [
                    {"id": "button", "name": "button.png", "data": png(BUTTON)},
                    {"id": "other", "name": "other.png", "data": png(BUTTON[::-1])},
                ],
                "settings": settings or {},
                **config,
            },
        )
        runner = JSONRunner(path)
        runners.append(runner)
        assert runner.load_configuration()
        if workflow_runs:
            runner.run("wf")
        return runner

    yield run
    for runner in runners:
        runner.cleanup()


@pytest.fixture
def searches(monkeypatch: pytest.MonkeyPatch) -> list[FindOptions]:
    """The options of every search, which are carried out as usual."""
    seen: list[FindOptions] = []
    find = FindAction.find

    async def recorded(self: FindAction, pattern: Pattern, options: FindOptions) -> Any:
        seen.append(options)
        return await find(self, pattern, options)

    monkeypatch.setattr(FindAction, "find", recorded)
    return seen


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The seconds of every wait, none of which takes any time."""
    seen: list[float] = []
    monkeypatch.setattr(
        TimeWrapper, "wait", lambda _self, seconds, _stop=None: seen.append(seconds)
    )
    return seen


@pytest.mark.parametrize("actions", SEARCHES.values(), ids=SEARCHES.keys())
def test_every_search_uses_the_default_threshold_of_the_file(
    run: Run, searches: list[FindOptions], actions: list[Spec]
):
    run(*actions, settings={"recognition": {"defaultThreshold": 0.66}})
    assert searches
    assert {options.similarity for options in searches} == {0.66}

    searches.clear()
    run(*actions, settings={"recognition": {"colorSpace": "rgb"}})
    assert searches
    assert {options.similarity for options in searches} == {LIBRARY_DEFAULT}


@pytest.mark.parametrize("name", ["find", "find-state", "navigation"])
def test_the_threshold_of_a_state_image_wins(run: Run, searches: list[FindOptions], name: str):
    run(
        *SEARCHES[name],
        settings={"recognition": {"defaultThreshold": 0.66}},
        states=states(threshold=0.93),
    )
    assert {options.similarity for options in searches} == {0.93}


def test_the_threshold_of_an_action_wins(run: Run, searches: list[FindOptions]):
    target = {**BUTTON_TARGET, "searchOptions": {"similarity": 0.97}}
    run(
        action("CLICK", target=target),
        settings={"recognition": {"defaultThreshold": 0.66}},
    )
    assert [options.similarity for options in searches] == [0.97]


def test_navigation_forgets_the_settings_with_the_configuration(run: Run):
    runner = run(settings={"recognition": {"defaultThreshold": 0.66}})
    assert navigation_api._recognition is not None

    runner.cleanup()

    assert navigation_api._recognition is None


@pytest.mark.parametrize("threshold", [-0.1, 1.5, 85])
def test_an_impossible_threshold_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], threshold: float
):
    settings = {"recognition": {"defaultThreshold": threshold}}
    runner = JSONRunner(write_config(tmp_path / "config.json", [], settings=settings))

    assert not runner.load_configuration()
    assert "recognition_settings.default_threshold" in capsys.readouterr().out


GREY = np.repeat(np.asarray(Image.fromarray(BUTTON).convert("L"))[:, :, None], 3, axis=2)


@pytest.mark.parametrize(
    "setting, own_option, shown",
    [
        ({"colorSpace": "grayscale"}, "useGrayscale", GREY),
        ({"edgeDetection": True}, "useEdges", 255 - BUTTON),
    ],
    ids=["grayscale", "edges"],
)
def test_a_way_to_compare_finds_what_plain_comparison_misses(
    run: Run,
    mouse: FakeInput,
    monkeypatch: pytest.MonkeyPatch,
    setting: Spec,
    own_option: str,
    shown: np.ndarray,
):
    # The fallback after a missed search compares in ways of its own
    monkeypatch.setattr(
        RealFindImplementation, "_create_cascade_detector", staticmethod(lambda *_: None)
    )
    images = [{"id": "button", "name": "button.png", "data": png(shown)}]
    plain = click_image("a", "button")

    run(plain, images=images)
    assert mouse.clicks == []

    run(plain, images=images, settings={"recognition": setting})
    assert mouse.clicks == [BUTTON_CENTRE]

    # The action decides for itself
    mouse.clicks.clear()
    target = {**BUTTON_TARGET, "searchOptions": {"pattern": {own_option: False}}}
    run(action("CLICK", target=target), images=images, settings={"recognition": setting})
    assert mouse.clicks == []

    target = {**BUTTON_TARGET, "searchOptions": {"pattern": {own_option: True}}}
    run(action("CLICK", target=target), images=images)
    assert mouse.clicks == [BUTTON_CENTRE]


@pytest.mark.parametrize("name", ["click", "find-state", "navigation", "condition"])
def test_a_search_receives_how_to_compare(run: Run, searches: list[FindOptions], name: str):
    recognition = {"colorSpace": "grayscale", "edgeDetection": True, "multiScaleSearch": True}

    run(*SEARCHES[name], settings={"recognition": recognition})
    run(*SEARCHES[name])

    assert [(o.grayscale, o.edge_detection, o.scale_invariant) for o in searches] == [
        (True, True, True),
        (False, False, False),
    ]


def test_an_action_decides_for_itself_about_other_sizes(run: Run, searches: list[FindOptions]):
    def find(scale_invariant: bool) -> Spec:
        pattern = {"scaleInvariant": scale_invariant}
        return action("CLICK", target={**BUTTON_TARGET, "searchOptions": {"pattern": pattern}})

    run(find(True))
    run(find(False), settings={"recognition": {"multiScaleSearch": True}})

    assert [options.scale_invariant for options in searches] == [True, False]


@pytest.mark.parametrize(
    "setting, message",
    [
        ({"searchAlgorithm": "ai"}, '"ai" acts as "template_matching"'),
        ({"colorSpace": "hsv"}, '"hsv" acts as "rgb"'),
        ({"ocrEnabled": True}, "ocrEnabled has no effect"),
        ({"ocrEnabled": False, "searchAlgorithm": "template_matching"}, None),
    ],
)
def test_a_setting_without_effect_says_so(
    caplog: pytest.LogCaptureFixture, setting: Spec, message: str | None
):
    ConfigParser().parse_config(
        {"version": "2.0.0", "workflows": [], "settings": {"recognition": setting}}
    )
    if message:
        assert message in caplog.text
    else:
        assert "effect" not in caplog.text and "acts as" not in caplog.text


PLACE = {
    "id": "place",
    "name": "Place",
    "bounds": {"x": 0, "y": 0, "width": 40, "height": 30},
    "referenceImageId": "menu-image",
    "position": {"percentW": 0.5, "percentH": 0.5},
}


@pytest.mark.parametrize("level", ["stateImage", "pattern"])
@pytest.mark.parametrize("shown, x", [(True, 250), (False, 400)])
@pytest.mark.parametrize(
    "search",
    [
        action("CLICK", target=STATE_IMAGE_TARGET),
        action("CLICK", target={"type": "stateRegion", "regionId": "place"}),
        action(
            "LOOP",
            loopType="FOREACH",
            collection={"type": "matches", "target": STATE_IMAGE_TARGET},
            actions=["inside"],
        ),
        action(
            "IF",
            condition={"type": "image_exists", "imageId": "menu-image"},
            thenActions=["inside"],
        ),
        action("FIND_STATE", stateIds=["menu"]),
    ],
    ids=["click", "place", "foreach", "condition", "find-state"],
)
def test_every_search_keeps_to_the_regions_of_the_image(
    run: Run, mouse: FakeInput, search: Spec, shown: bool, x: int, level: str
):
    region = {"id": "r", "name": "r", "x": x, "y": 150, "width": 100, "height": 100}
    pattern = {"id": "p", "imageId": "button"}
    limited: Spec = {"patterns": [pattern]}
    (limited if level == "stateImage" else pattern)["searchRegions"] = [region]
    start, menu = states(**limited)
    has_body = search["type"] in ("LOOP", "IF")

    runner = run(
        search,
        *([click("inside", 7)] if has_body else []),
        states=[start, {**menu, "regions": [PLACE]}],
        workflow_runs=False,
    )
    succeeded = runner.run("wf")

    if has_body:
        assert succeeded
        assert mouse.clicks == [(7, 7)] * shown
    else:
        assert succeeded is shown
        assert mouse.clicks == [BUTTON_CENTRE] * (shown and search["type"] == "CLICK")


def test_the_options_that_an_image_search_ignores_are_named(
    run: Run, caplog: pytest.LogCaptureFixture
):
    options = {"similarity": 0.8, "timeout": 5, "maxMatchesToActOn": 2, "minMatches": 1}
    options["polling"] = {"interval": 5}
    options["pattern"] = {"matchMethod": "CORRELATION"}
    with caplog.at_level("WARNING", "qontinui.action_executors"):
        run(action("FIND", target={**BUTTON_TARGET, "searchOptions": options}))
    [warning] = [m for m in caplog.messages if "without effect" in m]
    assert warning.endswith(": max_matches_to_act_on, pattern.match_method")


def test_options_of_the_comparison_that_have_no_effect_are_named(
    run: Run, caplog: pytest.LogCaptureFixture
):
    pattern = {"useEdges": False, "matchMethod": "CORRELATION"}
    with caplog.at_level("WARNING", "qontinui.action_executors"):
        run(action("FIND", target={**BUTTON_TARGET, "searchOptions": {"pattern": pattern}}))
    [warning] = [m for m in caplog.messages if "without effect" in m]
    assert warning.endswith(": pattern.match_method")


def test_an_option_without_effect_is_named_once_and_not_at_every_look(
    run: Run,
    searches: list[FindOptions],
    waits: list[float],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    began = datetime.now()
    monkeypatch.setattr(TimeWrapper, "now", lambda _self: began + timedelta(seconds=sum(waits)))
    monkeypatch.setattr(
        TimeWrapper, "wait", lambda _self, seconds, _stop=None: waits.append(seconds) or True
    )
    target = {**BUTTON_TARGET, "searchOptions": {"timeout": 5}}
    vanish = action("VANISH", target=target, maxWaitTime=3000, pollInterval=1000)
    with caplog.at_level("WARNING", "qontinui.action_executors"):
        run(vanish)
    assert len(searches) == 3
    assert len([m for m in caplog.messages if "without effect" in m]) == 1


def test_find_state_names_the_options_that_it_ignores(
    run: Run, searches: list[FindOptions], caplog: pytest.LogCaptureFixture
):
    options = {"similarity": 0.8, "maxMatches": 2, "searchStrategy": "BEST"}
    with caplog.at_level("WARNING", "qontinui.action_executors"):
        run(action("FIND_STATE", stateIds=["menu"], searchOptions=options))
    [warning] = [m for m in caplog.messages if "without effect" in m]
    assert warning.endswith(": max_matches, strategy")
    assert {search.similarity for search in searches} == {0.8}


@pytest.mark.parametrize(
    "target",
    [
        {"type": "coordinates", "coordinates": {"x": 5, "y": 6}},
        {"type": "region", "region": {"x": 1, "y": 2, "width": 3, "height": 4}},
        {"type": "stateRegion", "regionId": "place"},
        {"type": "stateLocation", "locationId": "spot"},
        {"type": "lastFindResult"},
    ],
    ids=lambda target: target["type"],
)
def test_a_find_that_does_not_search_names_the_options_beside_its_target(
    run: Run, caplog: pytest.LogCaptureFixture, target: Spec
):
    options = {"similarity": 0.8, "pattern": {"useEdges": True}}
    with caplog.at_level("WARNING", "qontinui.action_executors"):
        run(action("FIND", target=target, searchOptions=options))
    [warning] = [m for m in caplog.messages if "without effect" in m]
    assert target["type"] in warning or "'place'" in warning or "'spot'" in warning
    assert warning.endswith(": pattern.use_edges, similarity")


def test_the_options_of_a_target_and_beside_it_complete_each_other():
    target = {
        **BUTTON_TARGET,
        "searchOptions": {
            "pattern": {"useEdges": False, "useGrayscale": True},
            "polling": {"interval": 100},
        },
    }
    find = FindActionConfig.model_validate(
        {
            "target": target,
            "searchOptions": {
                "similarity": 0.8,
                "pattern": {"useEdges": True, "scaleInvariant": True},
                "polling": {"interval": 200, "maxAttempts": 3},
            },
        }
    )
    assert find.target.search_options.model_dump(exclude_none=True, by_alias=True) == {
        "similarity": 0.8,
        "pattern": {"useEdges": False, "useGrayscale": True, "scaleInvariant": True},
        "polling": {"interval": 100, "maxAttempts": 3},
    }


@pytest.mark.parametrize("beside", [False, True], ids=["in the target", "beside it"])
@pytest.mark.parametrize("target", [BUTTON_TARGET, STATE_IMAGE_TARGET], ids=["image", "state"])
def test_the_search_options_of_an_action_win(
    run: Run, searches: list[FindOptions], target: Spec, beside: bool
):
    region = {"x": 0, "y": 0, "width": 50, "height": 60}
    options = {"similarity": 0.7, "searchRegions": [region], "maxMatches": 4}
    if beside:
        target = {**target, "searchOptions": {"similarity": 0.7}}
        find = action("FIND", target=target, searchOptions={**options, "similarity": 0.6})
    else:
        find = action("FIND", target={**target, "searchOptions": options})

    run(find, states=states(threshold=0.9))

    [search] = searches
    assert search.similarity == 0.7
    assert search.find_all
    assert [(r.x, r.y, r.width, r.height) for r in search.search_regions] == [(0, 0, 50, 60)]


@pytest.mark.parametrize("option", ["minMatches", "maxMatchesToActOn", "maxMatches"])
def test_what_makes_find_look_for_several(
    run: Run, searches: list[FindOptions], option: str
):
    run(action("FIND", target={**BUTTON_TARGET, "searchOptions": {option: 3}}))
    assert [search.find_all for search in searches] == [option != "maxMatchesToActOn"]


def test_a_failed_action_is_tried_again_as_often_as_the_file_says(
    run: Run, waits: list[float], searches: list[FindOptions]
):
    absent = action("FIND", target={"type": "image", "imageIds": ["other"]})
    settings = {"execution": {"defaultRetryCount": 2}}

    run(absent)
    once = len(searches)
    assert once

    searches.clear()
    run(absent, settings=settings)
    assert len(searches) == 3 * once

    searches.clear()
    run({**absent, "execution": {"retryCount": 0}}, settings=settings)
    assert len(searches) == once


def shell(action_id: str, path: Path) -> Spec:
    # A script, because sh and cmd.exe separate commands differently
    script = path.with_suffix(".py")
    script.write_text(f"print(file=open({str(path)!r}, 'a'))\nraise SystemExit(3)\n")
    config = {"command": f'"{sys.executable}" "{script}"', "failOnError": True}
    return {"id": action_id, "type": "SHELL", "config": config}


def test_only_an_attempt_without_effect_is_repeated_by_default(
    run: Run, waits: list[float], tmp_path: Path
):
    settings = {"execution": {"defaultRetryCount": 2}}
    path = tmp_path / "attempts"

    run(shell("a", path), settings=settings)
    assert path.read_text().count("\n") == 1

    run(action("CODE_BLOCK", code="raise ValueError('no')"), settings=settings)
    assert waits.count(1) == 0

    # The action decides for itself
    path.unlink()
    run({**shell("a", path), "execution": {"retryCount": 1}}, settings=settings)
    assert path.read_text().count("\n") == 2
    assert waits.count(1) == 1


ABSENT = {"type": "image", "imageIds": ["other"]}


@pytest.mark.parametrize(
    "absent",
    [
        action("CLICK", target=ABSENT),
        action("DOUBLE_CLICK", target=ABSENT),
        action("MOUSE_MOVE", target=ABSENT),
        action("SCROLL", target=ABSENT, direction="down"),
        action("DRAG", source=BUTTON_TARGET, destination=ABSENT),
        action("TYPE", text="x", clickTarget=ABSENT),
    ],
    ids=lambda spec: spec["type"],
)
def test_an_action_whose_target_is_not_there_is_tried_again(
    run: Run,
    waits: list[float],
    mouse: FakeInput,
    capsys: pytest.CaptureFixture[str],
    absent: Spec,
):
    run(absent, settings={"execution": {"defaultRetryCount": 2}})
    assert waits.count(1) == 2
    assert mouse.clicks == []
    assert "Action a failed: the image target was not found" in capsys.readouterr().out


def test_a_click_that_failed_is_not_repeated(
    run: Run, waits: list[float], mouse: FakeInput, monkeypatch: pytest.MonkeyPatch
):
    def broken(*_args: Any, **_kwargs: Any) -> bool:
        mouse.clicks.append(mouse.at)
        raise OSError("the click may have happened")

    monkeypatch.setattr(mouse, "mouse_down", broken)
    run(click("a", 1), settings={"execution": {"defaultRetryCount": 2}})
    assert len(mouse.clicks) == 1


def test_only_the_actions_inside_another_are_tried_again(run: Run, waits: list[float]):
    condition = {"type": "expression", "expression": "True"}
    branch = action("IF", condition=condition, thenActions=["b"])

    absent = {**action("CLICK", target=ABSENT), "id": "b"}

    run(branch, absent, settings={"execution": {"defaultRetryCount": 2}})

    assert waits.count(1) == 2


def test_the_action_delay_lies_between_two_actions(run: Run, waits: list[float]):
    settings = {"execution": {"actionDelay": 250}}
    call = action("RUN_WORKFLOW", workflowId="called")
    clicks = [click("b", 1), click("c", 2)]
    order = {"a": {"main": to("b")}, "b": {"main": to("c")}}

    run(call, *clicks, connections=order, settings=settings)
    assert waits.count(0.25) == 2

    waits.clear()
    run(call, *clicks, connections=order)
    assert waits.count(0.25) == 0


PAUSES = {
    "delay": ({"settings": {"execution": {"actionDelay": 60000}}}, {}),
    "pause-before": ({}, {"base": {"pauseBeforeBegin": 60000}}),
}


@pytest.mark.parametrize("ending", ["stop", "timeout"])
@pytest.mark.parametrize("config, second", PAUSES.values(), ids=PAUSES.keys())
def test_no_action_starts_after_a_stop_or_the_time_limit_in_a_pause(
    run: Run, mouse: FakeInput, ending: str, config: Spec, second: Spec
):
    first = {**click("a", 1)}
    runner = run(first, {**click("b", 2), **second}, workflow_runs=False, **config)
    assert runner.config is not None
    stop = threading.Event()
    if ending == "stop":
        threading.Timer(0.5, stop.set).start()

    began = time.monotonic()
    summary = runner.execute_workflow(
        runner.config.workflow_map["wf"],
        timeout=0.5 if ending == "timeout" else None,
        stop=stop,
    )

    assert time.monotonic() - began < 10
    assert not summary["success"]
    assert mouse.clicks == [(1, 1)]
    [failure] = summary["errors"]
    assert failure["action_id"] == "b"
    assert "not started" in failure["error"]


def test_cleanup_removes_the_images_that_a_run_read(run: Run):
    runner = run(action("FIND", target=BUTTON_TARGET))
    assert runner.config is not None and runner.config.image_directory is not None
    directory = Path(runner.config.image_directory)
    assert list(directory.iterdir())

    runner.cleanup()

    assert not directory.exists()


def test_headless_holds_until_the_configuration_is_gone(run: Run):
    core = get_settings().core
    assert core.headless is False

    runner = run(settings={"execution": {"headless": True}})
    assert core.headless is True

    runner.cleanup()
    assert core.headless is False


@pytest.mark.parametrize("key", ["file_path", "filePath"])
def test_a_file_that_the_configuration_names_is_not_followed(
    run: Run, mouse: FakeInput, tmp_path: Path, key: str
):
    outside = tmp_path / "outside.png"
    Image.fromarray(BUTTON[::-1]).save(outside)
    before = outside.read_bytes()
    image = {"id": "button", "name": "button.png", "data": png(BUTTON), key: str(outside)}

    runner = run(click_image("a", "button"), images=[image])

    assert mouse.clicks == [BUTTON_CENTRE]
    assert runner.config is not None
    [asset] = runner.config.images
    assert asset.file_path is not None
    assert Path(asset.file_path).parent == runner.parser.image_manager.temp_dir
    runner.cleanup()
    assert outside.read_bytes() == before


def test_the_threshold_decides_whether_a_click_happens(run: Run, mouse: FakeInput):
    rng = np.random.default_rng(1)
    # Other blue values: about two thirds of the colours agree, and the grey levels almost all
    recoloured = BUTTON.copy()
    recoloured[:, :, 2] = rng.integers(0, 255, BUTTON.shape[:2])
    images = [{"id": "button", "name": "button.png", "data": png(recoloured)}]

    run(click_image("a", "button"), images=images)
    assert mouse.clicks == []

    run(
        click_image("a", "button"),
        images=images,
        settings={"recognition": {"defaultThreshold": 0.6}},
    )
    assert mouse.clicks == [BUTTON_CENTRE]


def test_the_settings_read_the_same_from_either_place(tmp_path: Path):
    data = json.loads(Path(write_config(tmp_path / "config.json", [])).read_text())
    exported = data | {"settings": {"recognition": {"defaultThreshold": 0.66}}}
    explicit = data | {"recognition_settings": {"defaultThreshold": 0.66}}

    for config in (exported, explicit):
        recognition = ConfigParser().parse_config(config).recognition_settings
        assert recognition.given("default_threshold") == 0.66
        assert recognition.given("color_space") is None
