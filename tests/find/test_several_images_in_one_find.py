"""Each image of a find gets the result that it would get in a find of its own.

What the images share is the screenshot. The marked tests are for the points in
which a find of several images still differs from a find of one.
"""

import asyncio
import types

import cv2
import numpy as np
import pytest

from qontinui.actions.find import real_find_implementation
from qontinui.actions.find.find_options import FindOptions
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.find.backends.cascade import CascadeDetector
from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher
from qontinui.model.element import Pattern
from qontinui.reporting.events import EventCollector, EventType

from .test_find_path_consistency import OTHER, RED_BLUE, _pattern, _screen
from .test_search_region_applied_once import FixedBackend, H, W, _boxes, action_cache, make_find

__all__ = ["action_cache", "make_find"]

ICON_BOX = (100, 100, W, H)


def differs(reason: str) -> pytest.MarkDecorator:
    """Marks what a find of several images does not do yet."""
    return pytest.mark.xfail(strict=True, reason=reason)


def _together(find, patterns: list[Pattern], options: FindOptions, **kwargs):
    """The results of one find, and its picture events."""
    with EventCollector([EventType.MATCH_ATTEMPTED]) as collector:
        results = asyncio.run(find.execute(patterns, options, **kwargs))
    return results, [event.data for event in collector.get_events()]


def _count_captures(find) -> list[dict]:
    captures: list[dict] = []
    capture = find.screenshot_provider.capture
    find.screenshot_provider.capture = lambda **k: captures.append(k) or capture(**k)
    return captures


def _elsewhere() -> tuple[Pattern, dict]:
    """An image on a monitor that is not there."""
    return _pattern(OTHER, "b"), {"only_monitors_by_pattern": ((), (7,))}


def _without_pixels() -> tuple[Pattern, dict]:
    pattern = _pattern(OTHER, "b")
    pattern.pixel_data = None
    return pattern, {}


CANNOT_BE_SEARCHED = [
    pytest.param(_elsewhere, id="no such monitor"),
    pytest.param(_without_pixels, id="no pixels"),
]


@differs("each image that is not found gets another screenshot")
@pytest.mark.parametrize(
    "second",
    [pytest.param(lambda: (_pattern(OTHER, "b"), {}), id="not found"), *CANNOT_BE_SEARCHED],
)
def test_all_images_are_judged_on_one_screenshot(make_find, second):
    find = make_find(_screen((RED_BLUE, 100, 100)), CascadeDetector([FixedBackend()]))
    captures = _count_captures(find)
    pattern, options = second()

    _together(find, [_pattern(RED_BLUE, "a"), pattern], FindOptions(**options))

    assert len(captures) == 1


@pytest.mark.parametrize("second", CANNOT_BE_SEARCHED)
def test_an_image_that_cannot_be_searched_fails_alone(make_find, second):
    find = make_find(_screen((RED_BLUE, 100, 100)))
    pattern, options = second()

    results, events = _together(find, [_pattern(RED_BLUE, "a"), pattern], FindOptions(**options))

    assert [_boxes(result) for result in results] == [[ICON_BOX], []]
    assert not (results[0].debug_data or {}).get("error")
    assert results[1].debug_data["error"]
    # One event for each image
    assert sorted((event["pattern_name"], event["found"]) for event in events) == [
        ("a", True),
        ("b", False),
    ]


@pytest.mark.parametrize(
    "details", [False, pytest.param(True, marks=differs("the details are left out"))]
)
def test_match_details_are_sent_if_the_setting_is_on(make_find, monkeypatch, details):
    settings = FrameworkSettings.get_instance().image_debug
    monkeypatch.setattr(settings, "emit_match_details", details)
    find = make_find(_screen((RED_BLUE, 100, 100), (OTHER, 500, 100)))

    results, events = _together(
        find, [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")], FindOptions()
    )

    assert [event["found"] for event in events] == [True, True]
    best = [
        event["debug"]["top_matches"][0]["location"]["x"] if event.get("debug") else None
        for event in sorted(events, key=lambda event: event["pattern_name"])
    ]
    assert best == ([100, 500] if details else [None, None])
    assert all(("top_matches" in (result.debug_data or {})) == details for result in results)


@pytest.mark.parametrize(
    "number", [1, pytest.param(2, marks=differs("they tell how the find was carried out"))]
)
def test_a_found_image_has_no_debug_data_without_details(make_find, monkeypatch, number):
    settings = FrameworkSettings.get_instance().image_debug
    monkeypatch.setattr(settings, "emit_match_details", False)
    find = make_find(_screen((RED_BLUE, 100, 100), (OTHER, 500, 100)))

    patterns = [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")][:number]

    results, _ = _together(find, patterns, FindOptions())

    assert [(result.found, result.debug_data) for result in results] == [(True, None)] * number


SMALL = cv2.resize(RED_BLUE, (24, 16))


@pytest.mark.parametrize(
    "exact, alone",
    [
        (True, True),
        (False, True),
        (False, False),
        pytest.param(True, False, marks=differs("every size is searched at once")),
    ],
)
def test_other_sizes_count_only_if_there_is_none_in_the_exact_size(
    make_find, monkeypatch, exact, alone
):
    monkeypatch.setattr(OpenCVMatcher, "dpi_aware_scales", lambda *_: [0.8, 1.0])
    placed = [(SMALL, 300, 300)] + ([(RED_BLUE, 100, 100)] if exact else [])
    find = make_find(_screen(*placed), CascadeDetector())
    patterns = [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")]

    results, _ = _together(
        find,
        patterns[: 1 if alone else 2],
        FindOptions(similarity=0.9, scale_invariant=True, find_all=True),
    )

    assert _boxes(results[0]) == ([ICON_BOX] if exact else [(300, 300, 24, 16)])


@pytest.mark.parametrize(
    "names, options",
    [
        pytest.param("ab", {}, id="no option"),
        *(
            pytest.param("ab", option, id=next(iter(option)), marks=differs("no effect"))
            for option in (
                {"grayscale": True},
                {"edge_detection": True},
                {"color_tolerance": 10},
                {"rotation_invariant": True},
                {"use_cache": True},
                {"store_in_cache": True},
                {"enable_healing": True},
                {"enable_validation": True},
                {"collect_debug": True},
            )
        ),
        pytest.param("aa", {}, id="same name", marks=differs("no effect")),
    ],
)
def test_the_others_stop_once_one_of_any_match_is_found(make_find, action_cache, names, options):
    backend = FixedBackend()
    find = make_find(_screen((RED_BLUE, 100, 100)), CascadeDetector([backend]))
    patterns = [_pattern(RED_BLUE, names[0]), _pattern(OTHER, names[1])]

    results, events = _together(find, patterns, FindOptions(any_match=True, **options))

    assert [_boxes(result) for result in results] == [[ICON_BOX], []]
    # The other one was not searched to the end, so it is not reported either
    assert backend.sizes == []
    assert [event["found"] for event in events] == [True]


@pytest.mark.parametrize(
    "number", [1, pytest.param(3, marks=differs("each image gets the time of all"))]
)
def test_the_duration_is_the_screenshot_and_the_images_own_work(make_find, monkeypatch, number):
    """Not the work for the others, nor the wait for them if they take turns."""
    now = 0.0

    def takes(seconds, work):
        def timed(*args, **kwargs):
            nonlocal now
            now += seconds
            return work(*args, **kwargs)

        return timed

    clock = types.SimpleNamespace(
        **dict.fromkeys(("time", "monotonic", "perf_counter"), lambda: now)
    )
    monkeypatch.setattr(real_find_implementation, "time", clock)
    monkeypatch.setattr(cv2, "matchTemplate", takes(1, cv2.matchTemplate))
    find = make_find(_screen((RED_BLUE, 100, 100)))
    find.screenshot_provider.capture = takes(10, find.screenshot_provider.capture)
    # The same work for each
    patterns = [_pattern(RED_BLUE, f"icon-{i}") for i in range(number)]

    results, _ = _together(find, patterns, FindOptions(), max_concurrent=1)

    own_work = (now - 10) / number
    assert own_work >= 1
    assert [result.duration_ms for result in results] == [
        pytest.approx((10 + own_work) * 1000)
    ] * number


def test_images_are_found_where_they_are_found_alone(make_find):
    screen = _screen((RED_BLUE, 100, 100), (OTHER, 500, 100), (OTHER, 700, 600))
    patterns = [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")]
    options = FindOptions(find_all=True)
    find = make_find(screen)

    alone = [_together(find, [pattern], options)[0][0] for pattern in patterns]
    together, _ = _together(find, patterns, options)

    assert [_boxes(result) for result in together] == [_boxes(result) for result in alone]
    assert np.allclose(
        [match.similarity for result in together for match in result.matches],
        [match.similarity for result in alone for match in result.matches],
        atol=1e-3,
    )


def test_cached_locations_are_used_by_a_find_of_several_images(
    make_find, action_cache, monkeypatch
):
    find = make_find(_screen((RED_BLUE, 100, 100), (OTHER, 500, 100)))
    patterns = [_pattern(RED_BLUE, "a"), _pattern(OTHER, "b")]
    options = FindOptions(use_cache=True, store_in_cache=True)
    wanted = [[ICON_BOX], [(500, 100, W, H)]]

    first, _ = _together(find, patterns, options)
    assert [_boxes(result) for result in first] == wanted

    hits: list[str] = []
    try_get = action_cache.try_get

    def spy(key, screenshot, pattern):
        result = try_get(key, screenshot, pattern)
        if result.hit:
            hits.append(pattern.name)
        return result

    monkeypatch.setattr(action_cache, "try_get", spy)
    searched: list[dict] = []
    search = find.template_matcher.find_matches_with_debug
    monkeypatch.setattr(
        find.template_matcher,
        "find_matches_with_debug",
        lambda **k: searched.append(k) or search(**k),
    )

    second, _ = _together(find, patterns, options)
    assert [_boxes(result) for result in second] == wanted
    assert sorted(hits) == ["a", "b"]
    assert searched == []
