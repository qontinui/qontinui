"""A search for all matches does a bounded amount of work and says when it was cut short.

It used to build an object for every pixel above the threshold before removing
overlaps, so a plain edge repeated over the screen kept it busy for the better
part of a minute or longer.
"""

from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image as PILImage

from qontinui.action_executors.code_executor import CodeExecutor
from qontinui.actions.action_result import ActionResultBuilder
from qontinui.actions.basic.find import Find as FindOnScreen
from qontinui.actions.basic.find import PatternFindOptionsBuilder
from qontinui.actions.find import FindAction
from qontinui.actions.find.find_options import FindOptions
from qontinui.actions.find.state_image_find import find_state_images
from qontinui.actions.object_collection import ObjectCollectionBuilder
from qontinui.actions.result_mergers import ResultMerger
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.find import Find, FindImage
from qontinui.find.backends.batch_template_match_backend import BatchTemplateMatchBackend
from qontinui.find.backends.cascade import CascadeDetector
from qontinui.find.backends.template_match_backend import TemplateMatchBackend
from qontinui.find.filters import SimilarityFilter
from qontinui.find.find_executor import FindExecutor
from qontinui.find.matchers import CachedTemplateMatcher, TemplateMatcher, template_matcher
from qontinui.find.screenshot import PureActionsScreenshotProvider
from qontinui.hal.factory import HALFactory
from qontinui.hal.implementations import opencv_matcher
from qontinui.model.element import Image, Pattern, Region
from qontinui.model.search_regions import SearchRegions
from qontinui.model.state.state_image import StateImage
from qontinui.screen import capture
from qontinui.util.common.content_check import ContentCheck
from qontinui.wrappers.find_wrapper import FindWrapper

from .._work_counter import count_calls
from .test_search_region_applied_once import ICON, FakeScreen, H, W, make_find

__all__ = ["make_find"]

COPIES = [(100, 200), (500, 200), (700, 600)]

# Function calls that a search may make for each match that it returns
CALLS_PER_MATCH = 150


def _half_and_half() -> Pattern:
    """50x50, black on the left and white on the right."""
    pixels = np.full((50, 50, 3), 255, np.uint8)
    pixels[:, :25] = 0
    return Pattern.from_image(pixels, name="half")


def _stripes(number: int) -> np.ndarray:
    """A white 1920x1080 screen with black stripes, 60 pixels wide."""
    screen = np.full((1080, 1920, 3), 255, np.uint8)
    for i in range(number):
        screen[:, 60 + i * 120 : 120 + i * 120] = 0
    return screen


def _icon(pixels: np.ndarray = ICON, mask: np.ndarray | None = None) -> Pattern:
    if mask is None:
        mask = np.ones(pixels.shape[:2], dtype=np.float32)
    return Pattern(id="icon", name="icon", pixel_data=pixels.copy(), mask=mask)


def _screen(icons: list[tuple[int, int]]) -> np.ndarray:
    return FakeScreen(icons).desktop


def _corners(matches) -> list[tuple[int, int]]:
    return [(m.region.x, m.region.y) for m in matches]


def _iou(a: Region, b: Region) -> float:
    shared_width = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
    shared_height = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
    if shared_width <= 0 or shared_height <= 0:
        return 0.0
    shared = shared_width * shared_height
    return shared / (a.width * a.height + b.width * b.height - shared)


def _every_pixel(
    matcher: TemplateMatcher, screen: np.ndarray, pattern: Pattern, similarity: float
) -> list[tuple[int, int, float]]:
    """The previous algorithm: all pixels above the threshold, then overlaps."""
    template, mask = matcher._extract_template_and_mask(pattern)
    result = matcher._match_template(screen, template, mask)
    height, width = template.shape[:2]
    rows, columns = np.where(result >= similarity)
    found = [(int(x), int(y), float(result[y, x])) for y, x in zip(rows, columns, strict=True)]
    kept: list[tuple[int, int, float]] = []
    for x, y, score in sorted(found, key=lambda f: f[2], reverse=True):
        region = Region(x, y, width, height)
        if all(
            _iou(region, Region(kx, ky, width, height)) <= matcher.nms_overlap_threshold
            for kx, ky, _ in kept
        ):
            kept.append((x, y, score))
    return kept


@pytest.fixture
def low_limit(monkeypatch) -> int:
    monkeypatch.setattr(template_matcher, "MAX_MATCHES", 2)
    return 2


@pytest.fixture
def real_mode(monkeypatch) -> None:
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", False)


def _action(make_find, icons) -> FindAction:
    action = FindAction()
    action._wrapper._real_impl = make_find(FakeScreen(icons))
    return action


class TestWork:
    """The work grows with the matches, not with the pixels above the threshold."""

    def test_fifteen_stripes(self) -> None:
        with count_calls() as calls:
            matches = TemplateMatcher().find_matches(
                _stripes(15), _half_and_half(), find_all=True, similarity=0.7
            )

        # More than 200 000 pixels are above the threshold
        assert calls.number < CALLS_PER_MATCH * len(matches)
        # Every edge from black to white, over the whole height of the screen
        edges = [95 + i * 120 for i in range(15)]
        assert {x for x, _ in _corners(matches)} >= set(edges)
        for edge in edges:
            ys = sorted(y for x, y in _corners(matches) if x == edge)
            assert ys[0] < 50 and ys[-1] > 1080 - 100
            assert max(b - a for a, b in zip(ys, ys[1:], strict=False)) < 100

    def test_a_screen_of_equal_scores_is_bounded_too(self) -> None:
        # This method scores a flat image 1.0 at each of the two million positions
        pattern = Pattern.from_image(np.full((20, 20, 3), 200, np.uint8), name="flat")
        screen = np.full((1080, 1920, 3), 200, np.uint8)

        with count_calls() as calls:
            matches = TemplateMatcher(method="TM_CCORR_NORMED").find_matches(
                screen, pattern, find_all=True, similarity=0.99
            )

        assert calls.number < CALLS_PER_MATCH * len(matches)
        assert matches.limit_reached


class TestPositions:
    def test_separate_copies_are_all_found(self) -> None:
        matches = TemplateMatcher().find_matches(_screen(COPIES), _icon(), find_all=True)

        assert sorted(_corners(matches)) == COPIES
        assert all(m.similarity > 0.99 for m in matches)
        assert not matches.limit_reached

    @pytest.mark.parametrize("similarity", [0.3, 0.6, 0.9])
    def test_same_result_as_comparing_every_pixel(
        self, monkeypatch, similarity: float
    ) -> None:
        # The faded copies would be refused for their content
        monkeypatch.setattr(ContentCheck, "accepts", lambda *_: True)
        screen = _screen([*COPIES, (512, 205)])  # the last one covers part of another
        for x, y, share in ((300, 400, 4), (420, 700, 8)):
            faded = ICON.copy()
            faded[: H * share // 10] = 105
            screen[y : y + H, x : x + W] = faded
        matcher = TemplateMatcher()
        expected = _every_pixel(matcher, screen, _icon(), similarity)

        matches = matcher.find_matches(screen, _icon(), find_all=True, similarity=similarity)

        assert [(m.region.x, m.region.y, m.similarity) for m in matches] == expected
        assert len(expected) >= 3
        assert not matches.limit_reached

    @pytest.mark.parametrize("overlap", [0.0, 0.3, 0.6])
    @pytest.mark.parametrize("copies", [2, 3])
    def test_touching_plain_copies_at_every_position(self, overlap: float, copies: int) -> None:
        # A cell of a table row looks the same from left to right, so all
        # positions between two copies match about as well as the copies do.
        cell = np.full((20, 50, 3), 255, np.uint8)
        cell[-3:] = 0
        pattern = Pattern.from_image(cell, name="cell")
        matcher = TemplateMatcher(nms_overlap_threshold=overlap)
        for left in range(60):
            screen = np.full((60, 300, 3), 128, np.uint8)
            screen[20:40, left : left + 50 * copies] = np.tile(cell, (1, copies, 1))

            matches = matcher.find_matches(screen, pattern, find_all=True, similarity=0.95)

            expected = _every_pixel(matcher, screen, pattern, 0.95)
            assert [(m.region.x, m.region.y, m.similarity) for m in matches] == expected
            assert not matches.limit_reached

    def test_a_long_row_with_slight_differences(self) -> None:
        cell = np.full((20, 50, 3), 255, np.uint8)
        cell[-3:] = 0
        pattern = Pattern.from_image(cell, name="cell")
        matcher = TemplateMatcher()
        random = np.random.default_rng(1)
        for _ in range(20):
            screen = np.full((60, 700, 3), 128, np.uint8)
            screen[20:40] = cell[:, :1]
            screen[20 + random.integers(0, 17, 12), random.integers(0, 700, 12)] = 254

            matches = matcher.find_matches(screen, pattern, find_all=True, similarity=0.95)

            expected = _every_pixel(matcher, screen, pattern, 0.95)
            assert [(m.region.x, m.region.y, m.similarity) for m in matches] == expected

    def test_best_match_is_the_one_a_single_find_gives(self) -> None:
        matcher = TemplateMatcher()
        for screen, pattern in ((_stripes(3), _half_and_half()), (_screen(COPIES), _icon())):
            every = matcher.find_matches(screen, pattern, find_all=True)
            single = matcher.find_matches(screen, pattern)
            assert _corners(every)[0] == _corners(single)[0]

    def test_a_short_flat_run_gives_one_match(self) -> None:
        # The edge is a little higher than the image, so all positions along it
        # score the same and overlap.
        screen = np.full((300, 300, 3), 255, np.uint8)
        screen[100:160, 100:150] = 0
        screen[90:100] = screen[160:170] = 128

        matches = TemplateMatcher().find_matches(
            screen, _half_and_half(), find_all=True, similarity=0.95
        )

        assert len(matches) == 1
        x, y = _corners(matches)[0]
        assert x == 125 and 95 <= y <= 115

    @pytest.mark.parametrize("size", [(50, 200), (200, 50), (50, 50)])
    def test_a_search_area_as_narrow_as_the_image(self, size: tuple[int, int]) -> None:
        screen = np.full((*size, 3), 255, np.uint8)
        screen[:, :25] = 0

        matches = TemplateMatcher().find_matches(screen, _half_and_half(), find_all=True)

        assert _corners(matches)[0] == (0, 0)

    def test_positions_without_a_score_are_no_matches(self) -> None:
        result = np.full((40, 40), np.nan, np.float32)
        result[5, 6] = np.inf
        result[20, 10] = 0.9

        check = ContentCheck(np.zeros((100, 100), np.uint8))
        check.add_image(np.zeros((H, W), np.uint8))
        positions, limit_reached = TemplateMatcher()._find_positions(result, 0.5, W, H, check)

        assert [(p.top, p.left) for p in positions] == [(20, 10)]
        assert not limit_reached

    @pytest.mark.parametrize("alpha", [False, True])
    def test_masked_image(self, alpha: bool) -> None:
        # The hidden part differs in every copy
        screen = _screen(COPIES)
        for i, (x, y) in enumerate(COPIES):
            screen[y : y + 8, x : x + 10] = i * 100
        mask = np.ones((H, W), dtype=np.float32)
        mask[:8, :10] = 0
        if alpha:
            pattern = _icon(np.dstack([ICON, (mask * 255).astype(np.uint8)]))
        else:
            pattern = _icon(mask=mask)

        matches = TemplateMatcher().find_matches(screen, pattern, find_all=True, similarity=0.99)

        assert sorted(_corners(matches)) == COPIES

    def test_search_region(self) -> None:
        matches = TemplateMatcher().find_matches(
            _screen(COPIES), _icon(), find_all=True, search_region=(450, 150, 300, 500)
        )

        assert sorted(_corners(matches)) == COPIES[1:]


class TestLimit:
    def test_too_many_matches_are_reported(self) -> None:
        # Copies side by side: more than the limit, and none overlaps another
        columns, rows = 1920 // 15, 1080 // 15
        assert columns * rows > template_matcher.MAX_MATCHES
        tile = ICON[:15, :15]
        screen = np.tile(tile, (rows, columns, 1))

        matches = TemplateMatcher().find_matches(
            screen, _icon(tile), find_all=True, similarity=0.95
        )

        assert matches.limit_reached
        assert len(matches) == template_matcher.MAX_MATCHES

    @pytest.mark.parametrize("rows", [2, 1080 // 15])
    def test_a_search_of_the_screen_warns(self, monkeypatch, rows: int) -> None:
        columns = 1920 // 15
        tile = ICON[:15, :15]
        shown = MagicMock()
        shown.capture_screen.return_value = PILImage.fromarray(
            np.tile(tile, (rows, columns, 1))
        )
        monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *_, **__: shown)
        logger = MagicMock()
        monkeypatch.setattr(capture, "logger", logger)

        found = capture.ScreenCapture().find_all_on_screen(
            PILImage.fromarray(tile), confidence=0.95
        )

        limit = opencv_matcher.MAX_MATCHES
        assert len(found) == min(rows * columns, limit)
        warnings = [call.args[0] for call in logger.warning.call_args_list]
        assert warnings == (["more_images_than_returned"] if rows * columns > limit else [])

    def test_exactly_the_limit_is_not_reported(self, monkeypatch) -> None:
        monkeypatch.setattr(template_matcher, "MAX_MATCHES", len(COPIES))

        matches = TemplateMatcher().find_matches(_screen(COPIES), _icon(), find_all=True)

        assert len(matches) == len(COPIES)
        assert not matches.limit_reached

    def test_the_best_matches_are_the_ones_returned(self, low_limit: int) -> None:
        screen = _screen(COPIES)
        x, y = COPIES[0]
        screen[y : y + 4, x : x + W] = 105

        matches = TemplateMatcher().find_matches(screen, _icon(), find_all=True, similarity=0.5)

        assert sorted(_corners(matches)) == COPIES[1:]
        assert matches.limit_reached

    def test_a_search_for_one_match_never_reports_it(self, low_limit: int) -> None:
        matches = TemplateMatcher().find_matches(_screen(COPIES), _icon())

        assert len(matches) == 1
        assert not matches.limit_reached

    def test_cached_matcher_passes_it_on(self, low_limit: int) -> None:
        matches = CachedTemplateMatcher().find_matches(_screen(COPIES), _icon(), find_all=True)

        assert matches.limit_reached

    @pytest.mark.parametrize(
        "backend", [TemplateMatchBackend(), BatchTemplateMatchBackend()], ids=["one", "batch"]
    )
    def test_backends_pass_it_on(self, monkeypatch, backend) -> None:
        # The batch backend hands masked images to the template matcher
        mask = np.ones((H, W), dtype=np.float32)
        mask[:8, :10] = 0
        config = {"min_confidence": 0.99, "find_all": True}

        whole = backend.find(_icon(mask=mask), _screen(COPIES), config)
        monkeypatch.setattr(template_matcher, "MAX_MATCHES", 2)
        cut = backend.find(_icon(mask=mask), _screen(COPIES), config)

        assert [r.metadata for r in whole] == [{}] * 3
        assert [r.metadata for r in cut] == [{"limit_reached": True}] * 2

    @pytest.mark.parametrize("target_cut", [False, True])
    @pytest.mark.parametrize("source_cut", [False, True])
    def test_merged_results_keep_it(self, target_cut: bool, source_cut: bool) -> None:
        target = ActionResultBuilder().with_limit_reached(target_cut).build()
        source = ActionResultBuilder().with_limit_reached(source_cut).build()
        either = target_cut or source_cut

        assert ResultMerger.add_match_objects(target, source).limit_reached == either
        assert ResultMerger.add_all_results(target, source).limit_reached == either
        # This one takes no matches from the source
        assert ResultMerger.add_non_match_results(target, source).limit_reached == target_cut

    @pytest.mark.parametrize("cut", [False, True])
    def test_code_blocks_see_it(self, cut: bool) -> None:
        result = ActionResultBuilder().with_limit_reached(cut).build()

        # It uses nothing of the executor
        seen = CodeExecutor._serialize_action_result(None, result)

        assert seen["limit_reached"] is cut

    @pytest.mark.parametrize("cascade", [False, True])
    @pytest.mark.parametrize("regions", [0, 2])
    def test_find_executor_passes_it_on(
        self, make_find, monkeypatch, cascade: bool, regions: int
    ) -> None:
        make_find(FakeScreen(COPIES))  # puts the screen behind the provider
        executor = FindExecutor(
            PureActionsScreenshotProvider(),
            TemplateMatcher(),
            filters=[SimilarityFilter(0.8)],
            cascade_detector=CascadeDetector([TemplateMatchBackend()]) if cascade else None,
        )
        area = SearchRegions()
        for region in (Region(0, 0, 1000, 900), Region(0, 0, 300, 300))[:regions]:
            area.add_region(region)

        def search():
            return executor.execute(_icon(), area if regions else None, find_all=True)

        assert not search().limit_reached
        monkeypatch.setattr(template_matcher, "MAX_MATCHES", 2)
        assert search().limit_reached


class TestFindApi:
    """The entry points of a workflow."""

    @pytest.mark.asyncio
    async def test_find_action_finds_every_copy(self, make_find, real_mode) -> None:
        action = _action(make_find, COPIES)

        result = await action.find(_icon(), FindOptions(find_all=True))

        assert sorted((m.region.x, m.region.y) for m in result.matches) == COPIES
        assert not result.limit_reached

    @pytest.mark.asyncio
    async def test_find_action_ends_on_a_striped_screen(self, make_find, real_mode) -> None:
        screen = FakeScreen([], monitors=((0, 0, 1920, 1080),))
        screen.desktop[:] = _stripes(15)
        action = FindAction()
        action._wrapper._real_impl = make_find(screen)

        with count_calls() as calls:
            # Similarity 0.7, every match
            result = await action.find(_half_and_half(), FindOptions(0.7, True))

        assert calls.number < CALLS_PER_MATCH * len(result.matches)
        assert {m.region.x for m in result.matches} >= {95 + i * 120 for i in range(15)}

    @pytest.mark.asyncio
    async def test_find_action_reports_the_limit(self, make_find, real_mode, low_limit) -> None:
        action = _action(make_find, COPIES)

        every = await action.find(_icon(), FindOptions(find_all=True))
        single = await action.find(_icon(), FindOptions())

        assert (every.match_count, every.limit_reached) == (low_limit, True)
        assert (single.match_count, single.limit_reached) == (1, False)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "find_all",
        [
            pytest.param(
                True,
                marks=pytest.mark.xfail(
                    strict=True, reason="a search for several images has no limit"
                ),
            ),
            False,
        ],
    )
    async def test_several_patterns_at_once_report_it_one_by_one(
        self, make_find, real_mode, low_limit, find_all: bool
    ) -> None:
        pytest.importorskip("MTM")
        action = _action(make_find, COPIES)
        mask = np.ones((H, W), dtype=np.float32)
        mask[0, 0] = 0
        masked, plain = _icon(mask=mask), _icon()
        masked.name = "masked"

        results = await action.find(
            [masked, plain], FindOptions(similarity=0.99, find_all=find_all)
        )

        count = low_limit if find_all else 1
        assert [(r.match_count, r.limit_reached) for r in results] == [(count, find_all)] * 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("masked", [False, True])
    async def test_one_cut_off_region_of_several_is_enough(
        self, make_find, real_mode, low_limit, masked: bool
    ) -> None:
        # Only the first region holds more copies than the limit. The masked
        # image comes with another one, so they are searched as a batch.
        regions = [Region(0, 0, 1000, 900), Region(650, 550, 200, 200)]
        action = _action(make_find, COPIES)
        mask = np.ones((H, W), dtype=np.float32)
        mask[0, 0] = 0 if masked else 1
        pattern = _icon(mask=mask)
        other = _icon()
        other.name = "other"

        async def search(regions):
            options = FindOptions(similarity=0.99, find_all=True, search_regions=regions)
            if masked:
                return (await action.find([pattern, other], options))[0]
            return await action.find(pattern, options)

        for order in (regions, regions[::-1]):
            assert (await search(order)).limit_reached
        assert not (await search(regions[1:])).limit_reached

    @pytest.mark.asyncio
    async def test_one_cut_off_image_of_a_state_image_is_enough(
        self, make_find, real_mode, low_limit
    ) -> None:
        action = _action(make_find, COPIES)
        absent = np.random.default_rng(9).integers(0, 256, ICON.shape, np.uint8)

        def state_image(*images: np.ndarray) -> StateImage:
            first, *more = (Image.from_numpy(p, name=f"image-{i}") for i, p in enumerate(images))
            return StateImage(image=first, name="button", additional_images=more)

        found, missed = await find_state_images(
            action,
            [state_image(absent, ICON), state_image(absent)],
            # A batch goes to another library, which has no limit
            FindOptions(similarity=0.9, find_all=True, use_batch_matching=False),
        )

        assert (found.match_count, found.limit_reached) == (low_limit, True)
        assert (missed.match_count, missed.limit_reached) == (0, False)

        # The Find action of a workflow
        builder = ActionResultBuilder(PatternFindOptionsBuilder().build())
        collection = (
            ObjectCollectionBuilder().with_images(state_image(absent), state_image(ICON)).build()
        )
        await FindOnScreen(find_action=action).perform(builder, collection)
        result = builder.build()
        assert (result.match_count, result.limit_reached) == (low_limit, True)

    @pytest.mark.asyncio
    async def test_wrapper_reports_it(self, make_find, real_mode, low_limit) -> None:
        wrapper = FindWrapper()
        wrapper._find_action = _action(make_find, COPIES)

        matches = await wrapper.find_all(_icon())

        assert len(matches) == low_limit
        assert matches.limit_reached

    @pytest.mark.asyncio
    @pytest.mark.parametrize("find_class", [Find, FindImage])
    @pytest.mark.parametrize("regions", [0, 2])
    async def test_find_reports_it(
        self, make_find, real_mode, monkeypatch, find_class, regions: int
    ) -> None:
        def finder():
            find = find_class().pattern(_icon()).find_all()
            find._find_action = _action(make_find, COPIES)
            if regions:
                area = SearchRegions()
                area.add_region(Region(0, 0, 1000, 900))
                area.add_region(Region(0, 0, 300, 300))
                find.search_region(area)
            return find

        whole = await finder().execute()
        first_two = await finder().max_matches(2).execute()
        monkeypatch.setattr(template_matcher, "MAX_MATCHES", 2)
        cut = await finder().execute()

        assert (whole.count, whole.limit_reached) == (3, False)
        assert (first_two.count, first_two.limit_reached) == (2, True)
        assert cut.limit_reached
        assert cut.filter_by_similarity(0.5).limit_reached


@pytest.mark.parametrize("find_all", [False, True])
@pytest.mark.parametrize("similarity", [0.9, 1.1], ids=["found", "not found"])
def test_a_search_writes_nothing_to_the_console(
    capsys: pytest.CaptureFixture[str], find_all: bool, similarity: float
):
    TemplateMatcher().find_matches(_stripes(1), _half_and_half(), find_all, similarity)
    assert capsys.readouterr() == ("", "")
