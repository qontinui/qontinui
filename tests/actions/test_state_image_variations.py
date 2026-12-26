"""Find and MoveMouse see every image of a StateImage, not only the first."""

from typing import Any

import numpy as np
import pytest

from qontinui.actions.action_result import ActionResultBuilder
from qontinui.actions.basic.find import Find, PatternFindOptionsBuilder
from qontinui.actions.basic.mouse import MouseMoveOptionsBuilder, MoveMouse
from qontinui.actions.find import FindAction, FindOptions, FindResult
from qontinui.actions.find.matches import Matches
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.actions.find.state_image_find import find_state_images
from qontinui.actions.object_collection import ObjectCollectionBuilder
from qontinui.model.element import Image, Location, Region
from qontinui.model.match import Match
from qontinui.model.state.state_image import StateImage


def _match(x: int, similarity: float, width: int = 10) -> Match:
    region = Region(x, 0, width, 10)
    return Match(target=Location(x + width // 2, 5, region=region), score=similarity)


class _FindAction(FindAction):
    """Finds each image where `shown` says; `errors` fail."""

    def __init__(
        self,
        shown: dict[str, list[Match]] | None = None,
        errors: dict[str, str] | None = None,
    ) -> None:
        self.shown = shown or {}
        self.errors = errors or {}
        self.calls: list[list[str]] = []

    async def find(self, pattern: Any, options: Any = None, *_: Any) -> Any:
        self.calls.append([p.name for p in pattern])
        return [
            FindResult(
                matches=Matches(list(self.shown.get(p.name, []))),
                found=p.name in self.shown,
                pattern_name=p.name,
                debug_data=({"error": self.errors[p.name]} if p.name in self.errors else None),
            )
            for p in pattern
        ]


def _state_image(*names: str) -> StateImage:
    images = [Image.from_numpy(np.zeros((10, 10, 3), dtype=np.uint8), name=name) for name in names]
    return StateImage(image=images[0], additional_images=images[1:])


def _collection(*state_images: StateImage) -> Any:
    builder = ObjectCollectionBuilder()
    for state_image in state_images:
        builder.with_images(state_image)
    return builder.build()


async def _find(find_action: FindAction, *state_images: StateImage) -> Any:
    result = ActionResultBuilder(PatternFindOptionsBuilder().build())
    await Find(find_action=find_action).perform(result, _collection(*state_images))
    return result.build()


async def test_find_sees_the_second_variation():
    find_action = _FindAction({"dark": [_match(50, 0.9)]})

    result = await _find(find_action, _state_image("light", "dark"))

    assert result.success
    assert [m.region.x for m in result.matches] == [50]


async def test_find_without_any_variation_on_screen_does_not_succeed():
    result = await _find(_FindAction(), _state_image("light", "dark"))

    assert not result.success


async def test_move_mouse_moves_once_per_state_image():
    class Wrapper:
        def __init__(self) -> None:
            self.moves: list[tuple[int, int]] = []

        def move(self, location: Location) -> None:
            self.moves.append((location.x, location.y))

    wrapper = Wrapper()
    find_action = _FindAction(
        {
            "light": [_match(0, 0.85)],
            "dark": [_match(100, 0.95)],
            "ok": [_match(200, 0.9)],
        }
    )
    result = ActionResultBuilder(MouseMoveOptionsBuilder().build())

    await MoveMouse(find_action=find_action, move_mouse_wrapper=wrapper).perform(
        result, _collection(_state_image("light", "dark"), _state_image("ok"))
    )

    assert wrapper.moves == [(105, 5), (205, 5)]


async def test_similar_state_images_are_both_found(monkeypatch: pytest.MonkeyPatch):
    """The real matcher, on a screen where both StateImages match one place."""
    rng = np.random.default_rng(0)
    screen = rng.integers(0, 256, (80, 120, 3), dtype=np.uint8)
    template = screen[20:44, 30:60].copy()
    monkeypatch.setattr("qontinui.hal.factory.HALFactory.get_screen_capture", lambda: None)
    real = RealFindImplementation()
    monkeypatch.setattr(real.screenshot_provider, "capture", lambda monitor=None: screen)
    find_action = FindAction()
    find_action._wrapper._real_impl = real

    state_images = [
        StateImage(
            image=Image.from_numpy(template, name=f"{name}-1"),
            additional_images=[Image.from_numpy(template, name=f"{name}-2")],
        )
        for name in ("a", "b")
    ]
    results = await find_state_images(
        find_action, state_images, FindOptions(similarity=0.9, find_all=True)
    )

    assert [len(result.matches) for result in results] == [1, 1]
    assert all(result.found for result in results)


@pytest.mark.parametrize("find_all, expected", [(True, [2, 80]), (False, [2])])
async def test_overlapping_variations_give_one_match(find_all: bool, expected: list[int]):
    find_action = _FindAction(
        {"light": [_match(0, 0.8), _match(80, 0.85)], "dark": [_match(2, 0.95)]}
    )

    (result,) = await find_state_images(
        find_action, [_state_image("light", "dark")], FindOptions(find_all=find_all)
    )

    assert [m.region.x for m in result.matches] == expected


@pytest.mark.parametrize("dark_shown", [False, True])
async def test_failed_variation_is_reported_only_if_nothing_was_found(
    dark_shown: bool,
):
    find_action = _FindAction(
        {"dark": [_match(0, 0.9)]} if dark_shown else {}, {"light": "capture broke"}
    )

    (result,) = await find_state_images(find_action, [_state_image("light", "dark")], FindOptions())

    assert result.found is dark_shown
    assert result.debug_data == (None if dark_shown else {"error": "capture broke"})


@pytest.mark.parametrize("broken_first", [False, True])
async def test_image_without_pixels_does_not_hide_the_other_variations(
    caplog: pytest.LogCaptureFixture, broken_first: bool
):
    good = Image.from_numpy(np.zeros((10, 10, 3), dtype=np.uint8), name="good")
    images = [good, Image(name="broken")]
    if broken_first:
        images.reverse()
    state_image = StateImage(image=images[0], additional_images=images[1:])

    result = await _find(_FindAction({"good": [_match(50, 0.9)]}), state_image)

    assert [m.region.x for m in result.matches] == [50]
    assert "Could not search" not in caplog.text


async def test_state_image_without_any_usable_image_reports_why(
    caplog: pytest.LogCaptureFixture,
):
    find_action = _FindAction({"ok": [_match(50, 0.9)]})

    broken, ok = await find_state_images(
        find_action,
        [
            StateImage(
                image=Image(name="broken"),
                name="button",
                additional_images=[Image(name="broken-too")],
            ),
            _state_image("ok"),
        ],
        FindOptions(),
    )

    assert not broken.found
    assert broken.pattern_name == "button"
    assert "image 'broken'" in broken.debug_data["error"]
    assert "image 'broken-too'" in broken.debug_data["error"]
    assert "Could not search for 'button'" in caplog.text
    assert ok.found
    assert find_action.calls == [["ok"]]


async def test_a_variation_that_is_no_image_is_reported():
    state_image = _state_image("good")
    state_image.additional_images = ["good.png"]  # type: ignore[list-item]

    patterns, errors = state_image.build_patterns()

    assert [p.name for p in patterns] == ["good"]
    assert len(errors) == 1 and errors[0].startswith("image 'str':")


async def test_single_colour_variations_report_why_they_cannot_match(
    monkeypatch: pytest.MonkeyPatch,
):
    """Through the real matcher, which searches both in one batch first."""
    screen = np.random.default_rng(0).integers(0, 256, (80, 120, 3), dtype=np.uint8)
    monkeypatch.setattr("qontinui.hal.factory.HALFactory.get_screen_capture", lambda: None)
    real = RealFindImplementation()
    monkeypatch.setattr(real.screenshot_provider, "capture", lambda monitor=None: screen)
    find_action = FindAction()
    find_action._wrapper._real_impl = real

    (result,) = await find_state_images(
        find_action, [_state_image("light", "dark")], FindOptions(similarity=0.9)
    )

    assert not result.found
    assert result.debug_data and "single colour" in result.debug_data["error"]
