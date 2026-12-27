"""The strategy and the minMatches of the search options decide what is found.

The searches are fakes; no screen is read.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from qontinui.action_executors.search_options import enough_matches
from qontinui.action_executors.vision import VisionActionExecutor
from qontinui.actions.find import FindAction, FindResult
from qontinui.actions.find.matches import Matches
from qontinui.config import Action, SearchOptions, get_typed_config
from qontinui.find.filters import NMSFilter
from qontinui.find.match import Match as FindMatch
from qontinui.model.match import Match

from .test_mouse_targets import (
    LAST,
    Rig,
    desktop,
    match_at,
    plain_image,
    rig,
    state_model,
)
from .test_text_targets import QUIT, SAVE, Screen, screen, state_string, strings, text
from .test_waiting_for_targets import Clock, clock

__all__ = ["clock", "desktop", "rig", "screen", "state_model", "strings"]


class Images:
    """Where each image is on the screen, the best match first."""

    def __init__(self) -> None:
        self.shown: dict[str, list[Match]] = {}
        self.errors: dict[str, str] = {}
        self.searched: list[str] = []

    async def find(self, pattern: Any, options: Any) -> FindResult:
        self.searched.append(pattern.name)
        matches = self.shown.get(pattern.name, [])
        error = self.errors.get(pattern.name)
        return FindResult(
            found=bool(matches),
            matches=Matches(matches if options.find_all else matches[:1]),
            debug_data={"error": error} if error else None,
        )


@pytest.fixture
def images(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> Images:
    images = Images()

    async def find(_self: Any, pattern: Any, options: Any) -> FindResult:
        return await images.find(pattern, options)

    monkeypatch.setattr(FindAction, "find", find)
    return images


def places(rig: Rig) -> list[tuple[int, int]]:
    """Where the last FIND found its target."""
    return [(match.x, match.y) for match in rig.context.last_action_result.matches]


# The minimum


async def test_a_find_with_too_few_matches_fails(rig: Rig, images: Images):
    find = Action(
        id="a1",
        type="FIND",
        config={"target": plain_image("desktop", minMatches=2)},
    )
    executor = VisionActionExecutor(rig.context)

    images.shown = {"desktop": [match_at(100, 100)]}
    outcome = await executor.execute(find, get_typed_config(find))
    assert not outcome
    assert "at least 2 times" in str(outcome.error)
    assert rig.context.last_action_result is None

    images.shown = {"desktop": [match_at(100, 100), match_at(300, 100)]}
    assert await executor.execute(find, get_typed_config(find))
    assert places(rig) == [(100, 100), (300, 100)]


@pytest.mark.parametrize("minimum", [0, 1])
def test_without_any_match_a_low_minimum_is_not_reached(
    rig: Rig, images: Images, minimum: int
):
    target = plain_image("desktop", minMatches=minimum)
    assert rig.run("FIND", target=target) is False
    images.shown = {"desktop": [match_at(100, 100), match_at(300, 100)]}
    assert rig.run("FIND", target=target) is True
    assert places(rig) == [(100, 100)]


def test_a_click_needs_the_minimum_too(rig: Rig, images: Images):
    images.shown = {"desktop": [match_at(100, 100)]}
    assert rig.fails("CLICK", target=plain_image("desktop", minMatches=2))
    assert rig.mouse.log == []


def test_a_wait_goes_on_until_there_are_enough_matches(
    rig: Rig, images: Images, clock: Clock
):
    images.shown = {"desktop": [match_at(100, 100)]}
    clock.at(1.0, lambda: images.shown["desktop"].append(match_at(300, 100)))
    target = plain_image("desktop", minMatches=2, timeout=5000)
    assert rig.run("FIND", target=target) is True
    assert (len(images.searched), clock.elapsed) == (3, 1.0)


@pytest.mark.parametrize("second, enough", [(302, False), (400, True)])
def test_matches_at_the_same_place_count_once(
    rig: Rig, images: Images, second: int, enough: bool
):
    images.shown = {
        "desktop": [match_at(300, 100, score=0.9)],
        "off-screen": [match_at(second, 100, score=0.95)],
    }
    target = plain_image("desktop", "off-screen", strategy="ALL", minMatches=2)
    assert rig.run("FIND", target=target) is enough


def test_counting_stops_when_there_are_enough(monkeypatch: pytest.MonkeyPatch):
    compared: list[Any] = []
    monkeypatch.setattr(
        NMSFilter, "_calculate_iou", lambda _self, *pair: compared.append(pair) or 0.0
    )
    matches = [FindMatch(match_object=match_at(100 * i, 100)) for i in range(50)]
    assert enough_matches(matches, SearchOptions(min_matches=2))
    assert len(compared) == 1


@pytest.mark.parametrize("strategy", ["FIRST", "BEST"])
def test_an_image_with_too_few_matches_does_not_hide_the_next(
    rig: Rig, images: Images, strategy: str
):
    images.shown = {
        "desktop": [match_at(100, 100, score=0.99)],
        "off-screen": [match_at(300, 100), match_at(400, 100)],
    }
    target = plain_image("desktop", "off-screen", strategy=strategy, minMatches=2)
    assert rig.run("FIND", target=target) is True
    assert places(rig) == [(300, 100), (400, 100)]


@pytest.mark.parametrize("strategy", ["FIRST", "BEST", "ALL", "EACH"])
def test_too_few_matches_and_a_failed_search_leave_it_open(
    rig: Rig, images: Images, strategy: str
):
    images.shown = {"desktop": [match_at(100, 100)]}
    images.errors = {"off-screen": "capture broke"}
    failures: list[str] = []
    rig.context.emit_action_event = lambda _type, _id, _ok, data: failures.append(str(data))
    target = plain_image("desktop", "off-screen", strategy=strategy, minMatches=2)
    assert rig.run("FIND", target=target) is False
    assert "capture broke" in failures[0]


def test_vanish_ignores_the_minimum_and_says_so(
    rig: Rig, images: Images, screen: Screen, caplog: pytest.LogCaptureFixture
):
    images.shown = {"desktop": [match_at(100, 100)]}
    screen.write("OK", 100, 100)
    wanted = text("OK") | {"searchOptions": {"minMatches": 2}}
    with caplog.at_level(logging.WARNING):
        for target in (plain_image("desktop", minMatches=2), wanted):
            caplog.clear()
            assert rig.run("VANISH", target=target, maxWaitTime=0) is False
            [warning] = [m for m in caplog.messages if "without effect" in m]
            assert warning.endswith(": min_matches")


@pytest.mark.parametrize("wanted, enough", [(2, True), (3, False)])
def test_the_minimum_counts_for_a_text(
    rig: Rig, screen: Screen, caplog: pytest.LogCaptureFixture, wanted: int, enough: bool
):
    screen.write("OK", 100, 100)
    screen.write("OK", 100, 300)
    target = text("OK") | {"searchOptions": {"minMatches": wanted}}
    assert rig.run("FIND", target=target) is enough
    assert "without effect" not in caplog.text


def test_the_minimum_counts_for_the_strings_of_a_state(
    rig: Rig, screen: Screen, strings: Any
):
    strings(SAVE, QUIT)
    options = {"searchOptions": {"minMatches": 2}}
    screen.write("Save", 100, 100)
    screen.write("Quit", 100, 300)
    assert rig.run("FIND", target=state_string("save", "quit") | options) is False
    together = state_string("save", "quit", useAll=True) | options
    assert rig.run("FIND", target=together) is True

    # The first string that is there often enough
    screen.write("Quit", 100, 500)
    assert rig.run("FIND", target=state_string("save", "quit") | options) is True
    assert places(rig) == [(120, 310), (120, 510)]


def test_strings_at_the_same_place_count_once(rig: Rig, screen: Screen, strings: Any):
    strings(SAVE, {"id": "as", "value": "Save as", "regexPattern": False})
    screen.write("Save as", 100, 100)
    target = state_string("save", "as", useAll=True)
    assert rig.run("FIND", target=target | {"searchOptions": {"minMatches": 2}}) is False


@pytest.mark.parametrize(
    "minimum, maximum, reason",
    [
        (3, 2, r"minMatches \(3\) is above maxMatches \(2\)"),
        (-1, None, "greater than or equal to 0"),
        (3, 0, None),
        (3, 3, None),
    ],
)
@pytest.mark.parametrize("beside", [False, True], ids=["in the target", "beside it"])
def test_a_minimum_that_cannot_be_reached_is_refused_at_load(
    minimum: int, maximum: int | None, reason: str | None, beside: bool
):
    target = plain_image("desktop", minMatches=minimum)
    limit = {} if maximum is None else {"maxMatches": maximum}
    config: dict[str, Any] = {"target": target}
    if beside:
        config["searchOptions"] = limit
    else:
        target["searchOptions"] |= limit
    if reason is None:
        Action(id="a1", type="FIND", config=config)
        return
    with pytest.raises(ValueError, match=f"action 'a1': .*{reason}"):
        Action(id="a1", type="FIND", config=config)


# The strategies


def show_two_images(images: Images) -> None:
    images.shown = {
        "desktop": [match_at(100, 100, score=0.9), match_at(200, 100, score=0.86)],
        "anywhere": [match_at(300, 100, score=0.95), match_at(400, 100, score=0.88)],
    }


@pytest.mark.parametrize(
    "options, found",
    [
        ({"strategy": "FIRST"}, [100]),
        ({"strategy": "BEST"}, [300]),
        ({"strategy": "ALL"}, [300, 100, 400, 200]),
        ({"strategy": "EACH"}, [300, 100]),
        ({"strategy": "ALL", "maxMatches": 3}, [300, 100, 400]),
        ({"strategy": "ALL", "maxMatches": 1}, [300]),
        ({"strategy": "EACH", "maxMatches": 9}, [300, 100]),
    ],
    ids=str,
)
def test_the_strategy_selects_the_matches(
    rig: Rig,
    images: Images,
    caplog: pytest.LogCaptureFixture,
    options: dict[str, Any],
    found: list[int],
):
    show_two_images(images)
    target = plain_image("desktop", "off-screen", "anywhere", **options)
    assert rig.run("FIND", target=target) is True
    assert [x for x, _ in places(rig)] == found
    assert "without effect" not in caplog.text


def test_all_finds_every_match_of_a_single_image(rig: Rig, images: Images):
    show_two_images(images)
    assert rig.run("FIND", target=plain_image("desktop", strategy="ALL")) is True
    assert places(rig) == [(100, 100), (200, 100)]


def test_a_match_says_which_image_it_is_of(rig: Rig, images: Images):
    show_two_images(images)
    target = plain_image("desktop", "anywhere", strategy="EACH")
    assert rig.run("FIND", target=target) is True
    of_the_worse = {"type": "resultByImage", "imageId": "desktop"}
    assert rig.run("CLICK", target=of_the_worse) is True
    assert rig.mouse.moves == [(100 - 1920, 100)]


def test_matches_on_two_monitors_keep_their_places(rig: Rig, images: Images):
    rig.context.monitor_index = 1
    images.shown = {
        "on-left": [match_at(10, 20, score=0.95)],
        "desktop": [match_at(10, 20, score=0.9)],
    }
    target = plain_image("on-left", "desktop", strategy="ALL")
    assert rig.run("FIND", target=target) is True
    result = rig.context.last_action_result
    assert result.in_screen_coordinates
    assert places(rig) == [(10 - 1920, 20 + 700), (10, 20)]
    assert rig.run("CLICK", target=LAST) is True
    assert rig.mouse.moves == [(10 - 1920, 20 + 700)]


# How long VANISH waits


def test_a_vanish_without_time_looks_once(rig: Rig, images: Images, clock: Clock):
    images.shown = {"desktop": [match_at(100, 100)]}
    vanish = {"target": plain_image("desktop"), "maxWaitTime": 0}
    assert rig.run("VANISH", **vanish) is False
    assert (len(images.searched), clock.waits) == (1, [])
    images.shown = {}
    assert rig.run("VANISH", **vanish) is True


def test_a_vanish_that_never_pauses_is_refused():
    vanish = Action(
        id="a1",
        type="VANISH",
        config={"target": plain_image("desktop"), "pollInterval": 0},
    )
    with pytest.raises(ValueError, match="pollInterval"):
        get_typed_config(vanish)
