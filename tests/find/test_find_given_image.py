"""Find searches the image given to screenshot(), and never the screen."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image as PILImage

from qontinui.actions.find import find_wrapper
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.cache import ActionCache, get_action_cache, set_action_cache
from qontinui.find import Find, FindImage
from qontinui.find.matchers import template_matcher
from qontinui.hal.factory import HALFactory
from qontinui.model.element import Image, Pattern, Region
from qontinui.model.search_regions import SearchRegions

W, H = 24, 16


def _colours(width, height, seed):
    """Colour noise in BGR, so that swapped channels do not match."""
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)


ICON = _colours(W, H, seed=1)


@pytest.fixture(params=[False, True], ids=["live", "mock"])
def mock_mode(request, monkeypatch):
    settings = SimpleNamespace(
        core=SimpleNamespace(mock=request.param),
        image_debug=SimpleNamespace(emit_match_details=False),
    )
    get_instance = SimpleNamespace(get_instance=lambda: settings)
    for module in (
        "qontinui.find.find",
        find_wrapper.__name__,
        "qontinui.actions.find.real_find_implementation",
    ):
        monkeypatch.setattr(f"{module}.FrameworkSettings", get_instance)
    return request.param


@pytest.fixture(autouse=True)
def no_screen(monkeypatch):
    def capture(*_args, **_kwargs):
        raise AssertionError("the screen was used")

    monkeypatch.setattr(HALFactory, "get_screen_capture", capture)
    monkeypatch.setattr(
        RealFindImplementation, "_create_cascade_detector", lambda *_args: None
    )


def _picture(*places):
    picture = _colours(200, 120, seed=2)
    for x, y in places:
        picture[y : y + H, x : x + W] = ICON
    return picture


def _places(results):
    return sorted((m.region.x, m.region.y) for m in results.matches.to_list())


def _pattern():
    return Pattern.from_image(Image.from_numpy(ICON.copy(), name="icon"))


async def test_find_searches_the_given_image(mock_mode):
    picture = _picture((50, 30))

    results = await Find(_pattern()).screenshot(picture).similarity(0.9).execute()

    assert _places(results) == [(50, 30)]
    assert results.screenshot is picture
    assert results.metadata == {}


async def test_an_image_without_the_pattern_gives_no_match(mock_mode):
    results = await Find(_pattern()).screenshot(_picture()).similarity(0.9).execute()

    assert not results.found
    assert results.metadata == {}


@pytest.mark.parametrize("kind", ["pil", "qontinui"])
async def test_the_image_may_be_of_any_kind(mock_mode, kind):
    picture = PILImage.fromarray(cv2.cvtColor(_picture((50, 30)), cv2.COLOR_BGR2RGB))
    if kind == "qontinui":
        picture = Image.from_pil(picture)

    results = await Find(_pattern()).screenshot(picture).similarity(0.9).execute()

    assert _places(results) == [(50, 30)]


async def test_search_regions_are_relative_to_the_image(mock_mode):
    find = Find(_pattern()).screenshot(_picture((10, 10), (100, 60), (160, 90)))
    regions = SearchRegions([Region(90, 50, 60, 40), Region(150, 80, 50, 40)])

    results = await find.search_region(regions).find_all().similarity(0.9).execute()

    assert _places(results) == [(100, 60), (160, 90)]


async def test_a_fixed_region_of_the_image_is_the_only_one_searched(mock_mode):
    find = Find(_pattern()).screenshot(_picture((10, 10), (100, 60)))
    regions = SearchRegions([Region(0, 0, 50, 40)])
    regions.set_fixed_region(Region(90, 50, 60, 40))

    results = await find.search_region(regions).find_all().similarity(0.9).execute()

    assert _places(results) == [(100, 60)]
    assert results.search_region == regions.fixed_region


@pytest.mark.parametrize("monitor", [None, 0, 7])
async def test_the_regions_of_the_pattern_are_relative_to_the_image(mock_mode, monitor):
    """The image stands for the monitor, or the desktop, the regions belong to."""
    pattern = _pattern()
    pattern.search_regions = SearchRegions([Region(90, 50, 60, 40)])
    pattern.search_regions.monitor_index = monitor
    picture = _picture((10, 10), (100, 60))

    results = await Find(pattern).screenshot(picture).find_all().execute()
    assert _places(results) == [(100, 60)]
    assert results.search_region == Region(90, 50, 60, 40)

    find = Find(pattern).screenshot(picture).search_region(Region(0, 0, 50, 40))
    assert _places(await find.find_all().execute()) == [(10, 10)]


async def test_a_region_of_the_pattern_off_the_image_is_an_error(mock_mode):
    pattern = _pattern()
    pattern.set_search_regions_to(Region(-800, 100, 60, 40))

    results = await Find(pattern).screenshot(_picture((10, 10))).execute()

    assert not results.found
    (error,) = results.metadata["errors"]
    assert "does not overlap the image" in error


@pytest.mark.parametrize("find_class", [Find, FindImage])
async def test_a_search_of_the_image_says_that_it_was_cut_short(
    mock_mode, monkeypatch, find_class
):
    async def search():
        find = find_class().pattern(_pattern())
        find.screenshot(_picture((10, 10), (100, 60), (160, 90)))
        return await find.find_all().similarity(0.9).execute()

    whole = await search()
    monkeypatch.setattr(template_matcher, "MAX_MATCHES", 2)
    cut = await search()

    assert (whole.count, whole.limit_reached) == (3, False)
    assert (cut.count, cut.limit_reached) == (2, True)


async def test_find_image_searches_the_given_image(mock_mode):
    find = FindImage(Image.from_numpy(ICON.copy(), name="icon")).grayscale()

    results = await find.screenshot(_picture((50, 30))).similarity(0.9).execute()

    assert _places(results) == [(50, 30)]


async def test_a_mask_hides_the_pixels_that_differ(mock_mode):
    """The icon is shown with another background around its left half."""
    picture = _picture((50, 30))
    picture[30 : 30 + H, 50 + W // 2 : 50 + W] = _colours(W // 2, H, seed=3)
    mask = np.ones((H, W), dtype=np.float32)
    mask[:, W // 2 :] = 0.0

    async def places(pattern):
        return _places(
            await Find(pattern).screenshot(picture).similarity(0.9).execute()
        )

    masked = Pattern(id="masked", name="masked", pixel_data=ICON.copy(), mask=mask)

    assert await places(masked) == [(50, 30)]
    assert await places(_pattern()) == []


async def test_a_mask_does_not_hide_the_other_pixels(mock_mode):
    picture = _picture((50, 30))
    picture[30 : 30 + H, 50 : 50 + W // 2] = _colours(W // 2, H, seed=3)
    mask = np.ones((H, W), dtype=np.float32)
    mask[:, W // 2 :] = 0.0
    masked = Pattern(id="masked", name="masked", pixel_data=ICON.copy(), mask=mask)

    results = await Find(masked).screenshot(picture).similarity(0.9).execute()

    assert (50, 30) not in _places(results)


@pytest.mark.parametrize(
    "picture, region, reason",
    [
        ("shot.png", None, "Cannot search a str"),
        (Image(name="empty"), None, "'empty', has no pixels"),
        (_picture(), Region(500, 500, 50, 50), "does not overlap the image"),
    ],
)
async def test_a_search_that_cannot_run_says_why(mock_mode, picture, region, reason):
    find = Find(_pattern()).screenshot(picture)
    if region is not None:
        find.search_region(region)

    results = await find.execute()

    assert not results.found
    (error,) = results.metadata["errors"]
    assert reason in error


async def test_the_given_image_leaves_the_action_cache_alone(
    tmp_path, mock_mode, monkeypatch
):
    from qontinui.actions.find import FindAction, FindOptions

    used = []
    for method in ("try_get", "store"):
        monkeypatch.setattr(
            ActionCache, method, lambda *_args, _m=method, **_kwargs: used.append(_m)
        )
    previous = get_action_cache()
    set_action_cache(ActionCache(cache_dir=tmp_path / "cache"))
    options = FindOptions(
        similarity=0.9,
        image=_picture((50, 30)),
        use_cache=True,
        store_in_cache=True,
    )
    try:
        result = await FindAction().find(_pattern(), options)
    finally:
        set_action_cache(previous)

    assert result.found
    assert used == []


async def test_healing_that_looks_at_the_screen_is_no_match_in_the_image(
    mock_mode, monkeypatch, caplog
):
    from qontinui.actions.find import FindAction, FindOptions
    from qontinui.healing import ElementLocation, HealingResult, HealingStrategy

    def heal_by(strategy):
        place = ElementLocation(x=60, y=40, confidence=0.95, region=(50, 30, W, H))
        healed = HealingResult(success=True, strategy=strategy, location=place)
        healer = SimpleNamespace(heal=lambda *_args: healed)
        monkeypatch.setattr("qontinui.healing.get_vision_healer", lambda: healer)

    options = FindOptions(similarity=0.9, image=_picture(), enable_healing=True)

    heal_by(HealingStrategy.VISUAL_SEARCH)
    assert (await FindAction().find(_pattern(), options)).found

    heal_by(HealingStrategy.UIA_SELECTOR)
    assert not (await FindAction().find(_pattern(), options)).found
    assert "not in the image to search" in caplog.text
