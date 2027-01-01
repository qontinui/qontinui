"""The run, test and integration-test commands execute a workflow's actions.

Everything is real down to the HAL: only the screen, mouse and keyboard are fake.
"""

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pytest
import yaml
from click.testing import CliRunner, Result
from PIL import Image

from qontinui import navigation_api, registry
from qontinui.action_executors import DelegatingActionExecutor
from qontinui.cli.main import main
from qontinui.config import framework_settings
from qontinui.config.execution_mode import reset_execution_mode
from qontinui.coordinates import CoordinateService
from qontinui.coordinates.virtual_desktop import VirtualDesktopInfo
from qontinui.hal.factory import HALFactory
from qontinui.json_executor import JSONRunner
from qontinui.mock import MockModeManager
from qontinui.wrappers import Mouse

# The display of the test run itself: a shared fixture replaces both variables per test
DISPLAY = os.environ["DISPLAY"]
AUTHORITY = Path(os.environ.get("XAUTHORITY") or Path.home() / ".Xauthority")

BUTTON = np.random.default_rng(7).integers(0, 255, (30, 40, 3), dtype=np.uint8)
BUTTON_CENTRE = (320, 215)


class FakeInput:
    """Input controller that records where the mouse clicks."""

    def __init__(self) -> None:
        self.clicks: list[tuple[int, int]] = []
        self.at = (0, 0)

    def mouse_move(self, x: int, y: int, duration: float = 0.0) -> bool:
        self.at = (x, y)
        return True

    def mouse_down(self, x: Any = None, y: Any = None, button: Any = None) -> bool:
        self.clicks.append(self.at if x is None else (x, y))
        return True

    def mouse_up(self, x: Any = None, y: Any = None, button: Any = None) -> bool:
        return True

    def get_mouse_position(self) -> SimpleNamespace:
        return SimpleNamespace(x=self.at[0], y=self.at[1])


class FakeScreen:
    """A grey 800x600 monitor showing BUTTON at (300, 200)."""

    def capture_screen(self, monitor: int | None = None) -> Image.Image:
        frame = np.full((600, 800, 3), 128, dtype=np.uint8)
        frame[200:230, 300:340] = BUTTON
        return Image.fromarray(frame)

    def get_monitors(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(index=0, x=0, y=0, width=800, height=600)]

    def get_desktop_origin(self) -> tuple[int, int]:
        return 0, 0


@pytest.fixture(autouse=True)
def mouse(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeInput]:
    """Fake hardware in real mode, and a temporary directory of our own."""
    fake = FakeInput()
    screen = FakeScreen()
    monkeypatch.setattr(Mouse, "_controller", fake)
    monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *_a, **_k: screen)
    # Matches are placed on the monitor of FakeScreen, not on those of this computer
    monitor = {"left": 0, "top": 0, "width": 800, "height": 600}
    coordinates = CoordinateService.__new__(CoordinateService)
    coordinates._virtual_desktop = VirtualDesktopInfo.from_mss_monitors([monitor, monitor])
    monkeypatch.setattr(CoordinateService, "_instance", coordinates)

    # The mock switches are global: start in real mode, and restore them after
    monkeypatch.setattr(MockModeManager, "_mock_mode", False)
    monkeypatch.setattr(MockModeManager, "_initialized", True)
    monkeypatch.setenv("QONTINUI_MOCK_MODE", "false")
    monkeypatch.setattr(framework_settings.get_settings().core, "mock", False)
    monkeypatch.setattr(framework_settings.get_settings().core, "headless", False)
    monkeypatch.setattr("qontinui.config.execution_mode._execution_mode", None)
    reset_execution_mode()

    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    yield fake
    navigation_api.reset_for_tests()
    registry.clear_all()


def click(action_id: str, x: int) -> dict[str, Any]:
    target = {"type": "coordinates", "coordinates": {"x": x, "y": x}}
    return {"id": action_id, "type": "CLICK", "config": {"target": target}}


def click_image(action_id: str, image_id: str) -> dict[str, Any]:
    target = {"type": "image", "imageIds": [image_id]}
    return {"id": action_id, "type": "CLICK", "config": {"target": target}}


def fail(action_id: str) -> dict[str, Any]:
    return click_image(action_id, "no-such-image")


def to(*action_ids: str) -> list[list[dict[str, Any]]]:
    return [[{"action": i, "type": "main", "index": 0} for i in action_ids]]


def workflow(
    *actions: dict[str, Any], workflow_id: str = "wf", **connections: Any
) -> dict[str, Any]:
    return {
        "id": workflow_id,
        "name": f"Workflow {workflow_id}",
        "version": "1.0.0",
        "actions": list(actions),
        "connections": connections,
    }


def write_config(path: Path, workflows: Any, **config: Any) -> str:
    png = io.BytesIO()
    Image.fromarray(BUTTON).save(png, "PNG")
    data = {
        "version": "2.0.0",
        "metadata": {"name": "CLI test"},
        "states": [{"id": "s1", "name": "Start", "isInitial": True}],
        "workflows": workflows,
        "transitions": [],
        "images": [
            {
                "id": "button",
                "name": "button.png",
                "data": base64.b64encode(png.getvalue()).decode(),
            }
        ],
        **config,
    }
    path.write_text(json.dumps(data))
    return str(path)


def invoke(tmp_path: Path, command: str, *args: str, workflows: Any, **config: Any) -> Result:
    path = write_config(tmp_path / "config.json", workflows, **config)
    return CliRunner().invoke(main, [command, path, *args])


GO_TO_MENU = {"id": "go", "type": "GO_TO_STATE", "config": {"stateIds": ["menu"]}}


def menu_config(*opening: dict[str, Any], inline: bool = False) -> dict[str, Any]:
    """States Start and Menu, and a transition whose workflow opens Menu."""
    opener = workflow(*opening, workflow_id="opener")
    transition = {
        "id": "t1",
        "type": "OutgoingTransition",
        "fromState": "s1",
        "toState": "menu",
        "workflows": [] if inline else ["opener"],
        **({"inlineWorkflows": [opener]} if inline else {}),
    }
    return {
        "states": [
            {"id": "s1", "name": "Start", "isInitial": True},
            {"id": "menu", "name": "Menu"},
        ],
        "transitions": [transition],
        "workflows": [workflow(GO_TO_MENU)] + ([] if inline else [opener]),
    }


def test_run_executes_actions_in_connection_order(tmp_path: Path, mouse: FakeInput):
    # The array order differs from the connection order
    result = invoke(
        tmp_path,
        "run",
        workflows=[
            workflow(click("c", 3), click("b", 2), click("a", 1), a={"main": to("b")}, b={"main": to("c")})
        ],
    )

    assert result.exit_code == 0, result.output
    assert mouse.clicks == [(1, 1), (2, 2), (3, 3)]


def test_the_process_exits_1_when_an_action_fails(tmp_path: Path, mouse: FakeInput):
    path = write_config(tmp_path / "config.json", [workflow(click("a", 1), fail("b"), a={"main": to("b")})])

    with pytest.raises(SystemExit) as exit_info:
        main(["run", path])

    assert exit_info.value.code == 1
    assert mouse.clicks == [(1, 1)]


def test_run_exits_1_when_an_action_fails_and_goes_on(tmp_path: Path, mouse: FakeInput):
    result = invoke(
        tmp_path,
        "run",
        "--output-dir",
        str(tmp_path / "out"),
        workflows=[workflow(fail("a"), click("b", 2), a={"main": to("b")})],
        settings={"execution": {"failureStrategy": "continue"}},
    )

    assert result.exit_code == 1, result.output
    assert mouse.clicks == [(2, 2)]
    summary = json.loads((tmp_path / "out" / "results.json").read_text())["summary"]
    assert (summary["completed"], summary["failed"]) == (1, 1)
    assert summary["execution_order"] == ["a", "b"]


def test_run_follows_the_error_route_and_still_exits_1(tmp_path: Path, mouse: FakeInput):
    result = invoke(
        tmp_path,
        "run",
        workflows=[
            workflow(
                fail("a"),
                click("main", 2),
                click("handler", 3),
                a={"main": to("main"), "error": to("handler")},
            )
        ],
    )

    assert result.exit_code == 1, result.output
    assert mouse.clicks == [(3, 3)]


def test_run_finds_an_image_and_removes_its_file_afterwards(tmp_path: Path, mouse: FakeInput):
    result = invoke(tmp_path, "run", workflows=[workflow(click_image("a", "button"))])

    assert result.exit_code == 0, result.output
    assert mouse.clicks == [BUTTON_CENTRE]
    assert not list((tmp_path / "temp").glob("qontinui_images_*"))


def test_run_leaves_a_loop_body_to_the_loop(tmp_path: Path, mouse: FakeInput):
    loop = {
        "id": "loop",
        "type": "LOOP",
        "config": {"loopType": "FOR", "iterations": 2, "actions": ["body"]},
    }

    result = invoke(tmp_path, "run", workflows=[workflow(loop, click("body", 5))])

    assert result.exit_code == 0, result.output
    assert mouse.clicks == [(5, 5), (5, 5)]


def test_run_selects_a_workflow_by_name(tmp_path: Path, mouse: FakeInput):
    workflows = [
        workflow(click("a", 1), workflow_id="one"),
        workflow(click("b", 2), workflow_id="two"),
    ]

    result = invoke(tmp_path, "run", "--workflow", "Workflow two", workflows=workflows)

    assert result.exit_code == 0, result.output
    assert mouse.clicks == [(2, 2)]


def test_run_reads_yaml(tmp_path: Path, mouse: FakeInput):
    config = {
        "version": "2.0.0",
        "states": [{"id": "s1", "name": "Start", "isInitial": True}],
        "workflows": [workflow(click("a", 1))],
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))

    result = CliRunner().invoke(main, ["run", str(path)])

    assert result.exit_code == 0, result.output
    assert mouse.clicks == [(1, 1)]


@pytest.mark.parametrize("command", ["run", "test", "integration-test"])
def test_a_configuration_that_does_not_load_exits_2(
    tmp_path: Path, mouse: FakeInput, command: str
):
    result = invoke(tmp_path, command, workflows=[workflow(click("a", 1))], states=[])

    assert result.exit_code == 2, result.output
    assert mouse.clicks == []


@pytest.mark.parametrize("command", ["run", "test", "integration-test"])
def test_an_unknown_workflow_exits_2(tmp_path: Path, command: str):
    result = invoke(tmp_path, command, "-w", "nope", workflows=[workflow(click("a", 1))])

    assert result.exit_code == 2, result.output


def test_test_reports_each_workflow(tmp_path: Path, mouse: FakeInput):
    out = tmp_path / "out"

    result = invoke(
        tmp_path,
        "test",
        "--output-dir",
        str(out),
        workflows=[
            workflow(click("a", 1), workflow_id="good"),
            workflow(fail("b"), workflow_id="bad"),
        ],
    )

    assert result.exit_code == 1, result.output
    assert mouse.clicks == [(1, 1)]
    report = json.loads((out / "results.json").read_text())
    assert (report["summary"]["passed"], report["summary"]["failed"]) == (1, 1)
    assert [t["success"] for t in report["tests"]] == [True, False]
    assert "no-such-image" in report["tests"][1]["error"]


def test_integration_test_logs_each_action_and_uses_no_hardware(
    tmp_path: Path, mouse: FakeInput, monkeypatch: pytest.MonkeyPatch
):
    out = tmp_path / "out"
    monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *_a, **_k: None)

    result = invoke(
        tmp_path,
        "integration-test",
        "--expect-success",
        "--output-format",
        "json",
        "--output-dir",
        str(out),
        workflows=[workflow(click_image("a", "button"), fail("b"), a={"main": to("b")})],
    )

    assert result.exit_code == 1, result.output
    assert mouse.clicks == []
    report = json.loads((out / "integration-test-results.json").read_text())
    assert report["summary"]["total_steps"] == 2
    assert report["summary"]["actions_executed"] == 2
    log = [(s["action"]["id"], s["result"]["success"]) for s in report["execution_log"]]
    assert log == [("a", True), ("b", False)]


@pytest.mark.parametrize("inline", [False, True])
def test_run_navigates_to_a_state(tmp_path: Path, mouse: FakeInput, inline: bool):
    result = invoke(tmp_path, "run", **menu_config(click("open", 9), inline=inline))

    assert result.exit_code == 0, result.output
    assert mouse.clicks == [(9, 9)]


def test_run_fails_when_a_transition_does(tmp_path: Path, mouse: FakeInput):
    result = invoke(tmp_path, "run", **menu_config(fail("open")))

    assert result.exit_code == 1, result.output
    assert "Menu" not in navigation_api.get_active_states()


def test_every_workflow_starts_from_its_own_initial_states(
    tmp_path: Path, mouse: FakeInput
):
    config = menu_config(click("open", 9))
    again = {**config["workflows"][0], "id": "again", "name": "Again"}
    config["workflows"] = [*config["workflows"], again]

    invoke(tmp_path, "test", **config)

    # "wf" and "again" each navigate, and "opener" is tested as well
    assert mouse.clicks == [(9, 9)] * 3


@pytest.mark.parametrize(
    "expected, exit_code", [("Menu", 0), ("menu", 0), ("Start", 1), ("Menu,Start", 1)]
)
def test_integration_test_checks_the_final_states(
    tmp_path: Path, expected: str, exit_code: int
):
    result = invoke(
        tmp_path,
        "integration-test",
        "--expect-states",
        expected,
        "-f",
        "json",
        **menu_config(click("open", 9)),
    )

    assert result.exit_code == exit_code, result.output
    summary = json.loads(result.stdout)["summary"]
    assert summary["active_states"] == ["Menu"]
    assert summary["state_transitions"] == 1
    assert summary["success"] is (exit_code == 0)
    assert ("Expected active states" in summary.get("failure_reason", "")) is bool(exit_code)


def test_run_stops_starting_actions_after_the_timeout(tmp_path: Path, mouse: FakeInput):
    # The timeout strikes inside the loop, which would go on for a minute
    wait = {"id": "wait", "type": "WAIT", "config": {"waitFor": "time", "duration": 300}}
    loop = {
        "id": "loop",
        "type": "LOOP",
        "config": {"loopType": "FOR", "iterations": 200, "actions": ["wait"]},
    }

    result = invoke(
        tmp_path,
        "run",
        "--timeout",
        "1",
        workflows=[workflow(loop, wait, click("after", 5), loop={"main": to("after")})],
    )

    assert result.exit_code == 1, result.output
    assert "timed out after 1s" in result.output
    assert mouse.clicks == []


@pytest.mark.parametrize(
    "args, windows, exit_code",
    [
        (["run"], 1, 0),
        (["run", "--headless"], 0, 1),
        (["run", "--mock"], 0, 0),
        (["test"], 1, 0),
        (["test", "--headless"], 0, 1),
    ],
    ids=lambda value: " ".join(value) if isinstance(value, list) else None,
)
def test_no_highlight_opens_when_headless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    windows: int,
    exit_code: int,
):
    opened: list[Any] = []

    def draw(overlay: Any) -> None:
        opened.append(overlay)
        overlay._settled.set()

    monkeypatch.setattr("qontinui.action_executors.highlight_overlay._request", draw)
    target = {"type": "coordinates", "coordinates": {"x": 5, "y": 5}}
    highlight = {"id": "h", "type": "HIGHLIGHT", "config": {"target": target}}

    result = invoke(tmp_path, *args, workflows=[workflow(highlight)])

    assert result.exit_code == exit_code, result.output
    assert len(opened) == windows


def test_a_failure_names_its_cause(tmp_path: Path):
    workflows = [workflow(fail("a"))]

    run = invoke(tmp_path, "run", workflows=workflows)
    test = invoke(tmp_path, "test", workflows=workflows)

    assert "no-such-image" in run.stdout
    assert "no-such-image" in json.loads(test.stdout)["tests"][0]["error"]


@pytest.mark.parametrize(
    "command, start", [("test", "{"), ("test -f junit", "<"), ("integration-test -f json", "{")]
)
def test_a_report_has_stdout_to_itself(tmp_path: Path, command: str, start: str):
    # A process of its own: some output appears only as the interpreter exits
    name, *args = command.split()
    path = write_config(tmp_path / "config.json", [workflow(fail("a"))])
    # python-xlib prints a warning on each connection when this file ends in half an
    # entry. The real entries stay: a display may refuse a client without them.
    authority = tmp_path / "xauthority"
    entries = AUTHORITY.read_bytes() if AUTHORITY.is_file() else b""
    authority.write_bytes(entries + b"\0")
    result = subprocess.run(
        [sys.executable, "-m", "qontinui.cli", name, path, *args],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "DISPLAY": DISPLAY, "XAUTHORITY": str(authority)},
    )

    assert result.stdout.startswith(start), result.stdout + result.stderr
    if start == "{":
        json.loads(result.stdout)
    else:
        ElementTree.fromstring(result.stdout)


def test_reloading_keeps_the_images_of_the_new_configuration_only(tmp_path: Path):
    path = write_config(tmp_path / "config.json", [workflow(click("a", 1))])
    runner = JSONRunner(path)
    assert runner.load_configuration()
    assert runner.config
    old = runner.config.image_directory
    threads = set(threading.enumerate())

    assert runner.load_configuration()
    for thread in set(threading.enumerate()) - threads:
        thread.join(10)

    new = runner.config.image_directory
    assert old and new and old != new
    assert not old.exists()
    assert [p.name for p in new.iterdir()] != []
    assert registry.get_image("button")
    runner.cleanup()
    assert not new.exists()
    assert registry.get_image("button") is None


@pytest.mark.parametrize("command", ["run", "test"])
def test_an_error_without_a_message_is_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
):
    async def fails(*_: Any) -> bool:
        raise TimeoutError()

    monkeypatch.setattr(DelegatingActionExecutor, "_delegate_to_executor", fails)

    result = invoke(tmp_path, command, workflows=[workflow(click("a", 1))])

    assert result.exit_code == 1, result.output
    assert "TimeoutError" in result.output


def test_a_tap_report_keeps_an_error_on_its_line(tmp_path: Path):
    bad = {"id": "a", "type": "CLICK", "config": {"target": {"type": "coordinates"}}}

    result = invoke(tmp_path, "test", "-f", "tap", workflows=[workflow(bad)])

    report = result.stdout[result.stdout.index("TAP version") :]
    block = report[report.index("  ---\n") : report.index("  ...\n")]
    assert "\n" in yaml.safe_load(textwrap.dedent(block))["error"]


@pytest.mark.parametrize("value", ["true", "mock", "MOCK"])
@pytest.mark.parametrize("command", ["run", "test"])
def test_the_environment_can_ask_for_mock_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mouse: FakeInput, command: str, value: str
):
    monkeypatch.setattr(MockModeManager, "_initialized", False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    monkeypatch.setenv("QONTINUI_MOCK_MODE", value)
    monkeypatch.setenv("QONTINUI_SCREENSHOT_DIR", str(tmp_path))

    result = invoke(tmp_path, command, workflows=[workflow(click("a", 1))])

    assert "MOCK mode" in result.output
    assert result.exit_code == 0, result.output
    assert mouse.clicks == []


@pytest.mark.parametrize("args, made", [(("run", "--mock"), False), (("run",), True)])
def test_mock_mode_runs_no_shell_command(tmp_path: Path, args: tuple[str, ...], made: bool):
    path = tmp_path / "made"
    touch = {
        "id": "a",
        "type": "SHELL",
        "config": {"command": f"touch {path}", "exitCodeVariable": "rc"},
    }
    fails = {"id": "bad", "type": "CLICK", "config": {"target": {"type": "coordinates"}}}
    check = {
        "id": "if",
        "type": "IF",
        "config": {
            "condition": {
                "type": "variable",
                "variableName": "rc",
                "operator": "==",
                "expectedValue": 0,
            },
            "thenActions": [],
            "elseActions": ["bad"],
        },
    }
    steps = workflow(touch, check, fails, a={"main": to("if")})

    result = invoke(tmp_path, *args, workflows=[steps])

    assert result.exit_code == 0, result.output
    assert path.exists() is made


def test_an_inline_workflow_keeps_its_connections(tmp_path: Path, mouse: FakeInput):
    config = menu_config(click("c", 3), click("h", 2), click("a", 1), inline=True)
    opener = config["transitions"][0]["inlineWorkflows"][0]
    opener["connections"] = {
        "a": {"main": to("c"), "error": [[{"action": "h", "type": "error", "index": 0}]]}
    }

    result = invoke(tmp_path, "run", **config)

    assert result.exit_code == 0, result.output
    assert mouse.clicks == [(1, 1), (3, 3)]


def find_any_image(*image_ids: str, wait: bool, workflow_id: str = "helper") -> dict[str, Any]:
    """The helper as the web app wrote it: each IF is tried when the one before was false."""
    actions: list[dict[str, Any]] = [
        {
            "id": f"if-{number}",
            "type": "IF",
            "config": {
                "condition": {"type": "image_exists", "imageId": image_id},
                "thenActions": [],
                "elseActions": [],
            },
            "position": [100, 100],
        }
        for number, image_id in enumerate(image_ids)
    ]
    if wait:
        config = {"waitFor": "time", "duration": 1}
        actions.append({"id": "final", "type": "WAIT", "config": config, "position": [400, 100]})
    connections = {
        action["id"]: {"false": [[{"action": after["id"], "type": "false", "index": 0}]]}
        for action, after in zip(actions, actions[1:], strict=False)
    }
    return {
        **workflow(*actions, workflow_id=workflow_id, **connections),
        "name": "Find Any Image: Menu",
        "format": "graph",
    }


def helper_config(helper: dict[str, Any], *, inline: bool, loop: bool) -> dict[str, Any]:
    """A click opens Menu, then the helper looks for it.

    They run by a transition, or in a LOOP that reaches the helper by RUN_WORKFLOW.
    """
    config = menu_config(click("open", 1), inline=inline)
    [transition] = config["transitions"]
    if inline:
        transition["inlineWorkflows"].append(helper)
    else:
        transition["workflows"].append(helper["id"])
        config["workflows"].append(helper)
    if loop:
        call = {"id": "call", "type": "RUN_WORKFLOW", "config": {"workflowId": helper["id"]}}
        body = {"loopType": "FOR", "iterations": 1, "actions": ["first", "call"]}
        steps = {"id": "loop", "type": "LOOP", "config": body}
        config["workflows"][0] = workflow(steps, click("first", 1), call)

    def image(image_id: str, shown: np.ndarray) -> dict[str, Any]:
        png = io.BytesIO()
        Image.fromarray(shown).save(png, "PNG")
        data = base64.b64encode(png.getvalue()).decode()
        return {"id": image_id, "name": image_id, "data": data}

    gone = np.random.default_rng(8).integers(0, 255, BUTTON.shape, dtype=np.uint8)
    other = np.random.default_rng(9).integers(0, 255, BUTTON.shape, dtype=np.uint8)
    images = {"button": BUTTON, "gone": gone, "other": other}
    config["images"] = [image(f"{name}.png", shown) for name, shown in images.items()]
    # The helper names the images of the state, and all of them, not their files
    config["states"][1]["stateImages"] = [
        {"id": name, "name": name, "patterns": [{"id": f"p-{name}", "imageId": f"{name}.png"}]}
        for action in helper["actions"]
        if (name := action["config"].get("condition", {}).get("imageId"))
    ]
    return config


@pytest.fixture
def opens_on_click(monkeypatch: pytest.MonkeyPatch, mouse: FakeInput) -> None:
    """Show BUTTON only after a click: a state that is there already is not navigated to."""
    capture = FakeScreen.capture_screen

    def capture_screen(self: FakeScreen, monitor: int | None = None) -> Image.Image:
        frame = capture(self, monitor)
        return frame if mouse.clicks else Image.new("RGB", frame.size, (128, 128, 128))

    monkeypatch.setattr(FakeScreen, "capture_screen", capture_screen)


@pytest.mark.usefixtures("opens_on_click")
@pytest.mark.parametrize("loop", [False, True], ids=["transition", "loop"])
@pytest.mark.parametrize("inline", [False, True], ids=["workflows", "inlineWorkflows"])
@pytest.mark.parametrize("wait", [False, True], ids=["ifs", "ifs-and-wait"])
@pytest.mark.parametrize(
    "image_ids, found",
    [
        (["button"], True),
        (["gone", "button"], True),
        (["gone"], False),
        (["gone", "other"], False),
    ],
    ids=["one-there", "two-one-there", "one-absent", "two-absent"],
)
def test_a_find_any_image_helper_fails_when_no_image_is_there(
    tmp_path: Path, image_ids: list[str], found: bool, wait: bool, inline: bool, loop: bool
):
    helper = find_any_image(*image_ids, wait=wait)

    result = invoke(tmp_path, "run", **helper_config(helper, inline=inline, loop=loop))

    assert (result.exit_code == 0) is found, result.output
    assert "optimized-find-if-0" in result.output  # The helper did run
    if not found:
        for image_id in image_ids:
            assert image_id in result.output


def test_a_helper_that_finds_nothing_ends_the_run(tmp_path: Path, mouse: FakeInput):
    config = helper_config(find_any_image("gone", "other", wait=True), inline=False, loop=False)
    config["workflows"][0] = workflow(GO_TO_MENU, click("after", 2), go={"main": to("after")})

    with pytest.raises(SystemExit) as exit_info:
        main(["run", write_config(tmp_path / "config.json", **config)])

    assert exit_info.value.code == 1
    assert mouse.clicks == [(1, 1)]


def test_an_inline_helper_that_finds_nothing_ends_the_loop(tmp_path: Path, mouse: FakeInput):
    config = helper_config(find_any_image("gone", "other", wait=False), inline=True, loop=True)
    [steps] = config["workflows"]
    steps["actions"][0]["config"] |= {"actions": ["first", "call", "after"], "breakOnError": True}
    steps["actions"].append(click("after", 2))

    with pytest.raises(SystemExit) as exit_info:
        main(["run", write_config(tmp_path / "config.json", **config)])

    assert exit_info.value.code == 1
    assert mouse.clicks == [(1, 1)]


def test_nothing_runs_after_a_refused_configuration(tmp_path: Path, mouse: FakeInput):
    good = write_config(tmp_path / "good.json", [workflow(click("a", 1))])
    refused = write_config(tmp_path / "refused.json", [workflow(click("a", 7))], states=[])
    runner = JSONRunner()

    assert runner.load_configuration(good)
    assert not runner.load_configuration(refused)

    assert not runner.run("wf")
    assert mouse.clicks == []
    assert registry.get_all_workflow_ids() == []
    runner.cleanup()


def test_cleanup_keeps_a_workflow_of_the_host_program(tmp_path: Path):
    host = [click("own", 9)]
    registry.register_workflow("host", host, "Host")
    try:
        config = menu_config(click("open", 1), inline=True)
        runner = JSONRunner(write_config(tmp_path / "c.json", **config))
        assert runner.load_configuration()
        runner.cleanup()

        assert registry.get_all_workflow_ids() == ["host"]
        assert registry.get_workflow("host") is host
    finally:
        registry.unregister_workflows({"host": host})


def test_cleanup_removes_inline_workflows(tmp_path: Path):
    config = menu_config(click("open", 1), inline=True)
    runner = JSONRunner(write_config(tmp_path / "c.json", **config))

    assert runner.load_configuration()
    assert "opener" in registry.get_all_workflow_ids()
    runner.cleanup()

    assert registry.get_all_workflow_ids() == []


UNKNOWN_WORKFLOW = {**menu_config(), "workflows": [workflow(click("a", 1))]}
NEGATIVE = {"searchOptions": {"maxMatches": -1}}
STATE_STRINGS = {"type": "stateString", "stateId": "s", "stringIds": ["x"]}
ELEMENT = {"type": "accessibility", "name": "OK"}
NEGATIVE_LIMITS = [
    (
        {"id": "find", "type": "FIND", "config": {"target": {"type": "text", "text": "x"} | NEGATIVE}},
        "target.searchOptions",
    ),
    (
        {"id": "find", "type": "CLICK", "config": {"target": STATE_STRINGS | NEGATIVE}},
        "target.searchOptions",
    ),
    (
        {"id": "find", "type": "CLICK", "config": {"target": ELEMENT | NEGATIVE}},
        "target.searchOptions",
    ),
    (
        {"id": "find", "type": "FIND_STATE", "config": {"stateIds": ["s"]} | NEGATIVE},
        "searchOptions",
    ),
]
REFUSED = [
    pytest.param({"processes": [], "workflows": []}, "v1.0.0 is no longer supported", id="v1"),
    pytest.param({"workflows": [{"name": "x", "actions": []}]}, "workflows.0.id: Field required", id="no-id"),
    pytest.param({"workflows": [], "states": []}, "No states defined", id="no-states"),
    pytest.param(UNKNOWN_WORKFLOW, "unknown workflow: opener", id="unknown-workflow"),
    pytest.param(
        {"workflows": [], "settings": {"execution": {"executionMode": "screenshot"}}},
        "Only the desktop runner",
        id="screenshot-mode",
    ),
    pytest.param(
        {"workflows": [], "schedules": [{"id": "s", "name": "S", "workflowId": "gone"}]},
        "Schedule s references unknown workflow: gone",
        id="schedule-of-nothing",
    ),
    pytest.param(
        {"workflows": [], "schedules": [{"id": "s", "name": "S"}]},
        "schedule 's' has no 'workflowId'",
        id="incomplete-schedule",
    ),
    *(
        pytest.param(
            {"workflows": [workflow(search)]},
            f"action 'find': {place}.maxMatches: Input should be greater than or equal to 0",
            id=f"negative-limit-{search['type']}",
        )
        for search, place in NEGATIVE_LIMITS
    ),
]


@pytest.mark.parametrize("config, reason", REFUSED)
def test_validate_refuses_what_run_refuses_for_the_same_reason(
    tmp_path: Path, config: dict[str, Any], reason: str
):
    path = write_config(tmp_path / "config.json", **config)

    messages = {}
    for command in ("validate", "run"):
        result = CliRunner().invoke(main, [command, path])
        assert result.exit_code == 2, result.output
        assert reason in result.stderr
        messages[command] = result.stderr

    assert messages["validate"] == messages["run"]


NOWHERE = workflow(click("a", 1), a={"main": to("gone")})


@pytest.mark.parametrize(
    "workflows, reason, exit_code",
    [
        ([], "No workflows found in configuration", 2),
        ([workflow()], "Workflow has no actions", 3),
        ([NOWHERE], "Connection from 'a' references non-existent action 'gone'", 3),
    ],
    ids=["no-workflows", "no-actions", "no-such-action"],
)
def test_validate_refuses_workflows_that_cannot_run(
    tmp_path: Path, workflows: list[dict[str, Any]], reason: str, exit_code: int
):
    path = write_config(tmp_path / "config.json", workflows)

    run = CliRunner().invoke(main, ["run", path])
    assert run.exit_code == exit_code
    assert reason in run.stderr

    validate = CliRunner().invoke(main, ["validate", path])
    assert validate.exit_code == 2
    assert reason in validate.stderr
    assert "is valid" not in validate.stdout


def test_validate_names_every_workflow_that_cannot_run(tmp_path: Path):
    broken = [workflow(click("a", 1)), *(workflow(workflow_id=i) for i in ("x", "y"))]

    result = invoke(tmp_path, "validate", workflows=broken)

    assert result.exit_code == 2
    assert result.stderr.count("cannot run: Workflow has no actions") == 2


def test_validate_accepts_what_run_accepts(tmp_path: Path, mouse: FakeInput):
    # The web app would export more fields than this file has
    path = write_config(tmp_path / "config.json", [workflow(click("a", 1))])

    result = CliRunner().invoke(main, ["validate", path])

    assert result.exit_code == 0, result.output
    assert "metadata.created: Field required" in result.stderr
    assert mouse.clicks == []
    assert CliRunner().invoke(main, ["run", path]).exit_code == 0


@pytest.mark.parametrize(
    "action, reason",
    [
        ({"id": "a", "type": "NAVIGATE", "config": {}}, "unknown action type NAVIGATE"),
        ({"id": "a", "type": "KEY_PRESS", "config": {}}, "keys: Field required"),
    ],
)
def test_loading_warns_of_an_action_that_cannot_run(
    tmp_path: Path, action: dict[str, Any], reason: str
):
    result = invoke(tmp_path, "validate", workflows=[workflow(action)])

    assert f"Warning: action a of workflow wf cannot run: {reason}" in result.stderr


def test_test_reports_a_workflow_that_took_too_long(tmp_path: Path, mouse: FakeInput):
    wait = {"id": "wait", "type": "WAIT", "config": {"duration": 1100}}

    result = invoke(
        tmp_path,
        "test",
        "--timeout",
        "1",
        workflows=[
            workflow(wait, click("a", 1)),
            workflow(wait, workflow_id="last-action"),
            workflow(click("b", 2), workflow_id="next"),
        ],
    )

    assert result.exit_code == 1
    slow, slow_but_done, quick = json.loads(result.stdout)["tests"]
    assert "timed out after 1s" in slow["error"]
    assert slow_but_done["error"] == "timed out after 1s"
    assert not slow_but_done["success"]
    assert quick["success"]
    assert mouse.clicks == [(2, 2)]
