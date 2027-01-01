"""The pixel searches must not return another button that has the same look.

Most pixels of a button are its face and border, so the score of the whole image is high
for its neighbours too. Buttons are drawn, so nothing is read from a real screen.
"""

import asyncio
import logging
from types import SimpleNamespace

import cv2
import MTM
import numpy as np
import pytest
from PIL import Image

from qontinui.actions.find.find_options import FindOptions
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.cache.action_cache import ActionCache
from qontinui.extraction.vision.edge.edge_detector import EdgeDetector
from qontinui.find.matchers import batch_template_matcher
from qontinui.find.matchers.batch_template_matcher import BatchTemplateMatcher
from qontinui.find.matchers.template_matcher import TemplateMatcher
from qontinui.hal.factory import HALFactory
from qontinui.hal.implementations.opencv_matcher import OpenCVMatcher
from qontinui.hal.interfaces.screen_capture import Monitor
from qontinui.healing.healing_types import HealingContext
from qontinui.healing.vision_healer import VisionHealer
from qontinui.model.element import Pattern, Region
from qontinui.screen import capture
from qontinui.util.common import best_positions, template_checks
from qontinui.validation.validation_types import ChangeType, ExpectedChange
from qontinui.validation.visual_validator import VisualValidator
from qontinui.vision.verification.detection.template import TemplateEngine
from qontinui.vision.verification.locators.image import ImageLocator

from .drawn_buttons import (
    BLUE,
    GREEN,
    HOVERED,
    LIGHT,
    OTHER_PLACE,
    PLACE,
    YELLOW,
    _button,
    _screen,
    _shown,
)
from .test_search_region_applied_once import FakeScreen

THRESHOLD = 0.7
Places = list[tuple[int, int]]


def _pil(pixels: np.ndarray) -> Image.Image:
    return Image.fromarray(pixels[:, :, ::-1])


def _score_at(screen: np.ndarray, image: np.ndarray, place: tuple[int, int]) -> float:
    """Score of the whole image near a place, the only one there used to be."""
    x, y = place
    scores = cv2.matchTemplate(screen, image, cv2.TM_CCOEFF_NORMED)
    return float(scores[y - 2 : y + 3, x - 2 : x + 3].max())


def _pattern(image: np.ndarray, name: str = "save") -> Pattern:
    return Pattern.from_image(image, name=name)


def _matcher(find_all: bool):
    def find(screen: np.ndarray, image: np.ndarray) -> Places:
        matches = TemplateMatcher().find_matches(screen, _pattern(image), find_all, THRESHOLD)
        return [(m.region.x, m.region.y) for m in matches]

    return find


def _batch(method: str):
    def find(screen: np.ndarray, image: np.ndarray) -> Places:
        found = getattr(BatchTemplateMatcher(), method)(screen, [_pattern(image)], THRESHOLD)
        return [(m.region.x, m.region.y) for m in found["save"]]

    return find


def _hal(method: str, **options):
    def find(screen: np.ndarray, image: np.ndarray) -> Places:
        search = getattr(OpenCVMatcher(), method)
        found = search(_pil(screen), _pil(image), confidence=THRESHOLD, **options)
        matches = found if isinstance(found, list) else [found] if found else []
        return [(m.x, m.y) for m in matches]

    return find


def _heal(screen: np.ndarray, image: np.ndarray) -> Places:
    found = VisionHealer().heal(screen, HealingContext("the Save button"), image).location
    return [found.region[:2]] if found else []


def _heal_smaller(screen: np.ndarray, image: np.ndarray) -> Places:
    """The image is larger than on the screen, so only a scaled copy fits."""
    height, width = image.shape[:2]
    larger = cv2.resize(image, (round(width / 0.9), round(height / 0.9)))
    x, y = PLACE
    return [
        (left + x, top + y)
        for left, top in _heal(screen[y : y + height + 1, x : x + width + 1], larger)
    ]


def _validate(screen: np.ndarray, image: np.ndarray) -> Places:
    found = VisualValidator()._find_pattern(screen, image, THRESHOLD)
    height, width = image.shape[:2]
    return [(found[0] - width // 2, found[1] - height // 2)] if found else []


def _locate(**options):
    def find(screen: np.ndarray, image: np.ndarray) -> Places:
        locator = ImageLocator("unused.png", threshold=THRESHOLD, **options)
        search = locator._find_multi_scale if options else locator._find_single_scale
        matches = search(screen, image, THRESHOLD, cv2.TM_CCOEFF_NORMED)
        return [(m.bounds.x, m.bounds.y) for m in matches]

    return find


def _engine(screen: np.ndarray, image: np.ndarray) -> Places:
    matches = TemplateEngine()._find_single_scale(screen, image, THRESHOLD)
    return [(m.bounds.x, m.bounds.y) for m in matches]


def _engine_coarse(screen: np.ndarray, image: np.ndarray) -> Places:
    matches = TemplateEngine()._find_coarse_to_fine(screen, image, THRESHOLD)
    return [(m.bounds.x, m.bounds.y) for m in matches]


SEARCHES = {
    "matcher_one": _matcher(False),
    "matcher_all": _matcher(True),
    "batch": _batch("find_all_patterns"),
    "batch_scales": _batch("find_all_patterns_multiscale"),
    "hal_one": _hal("find_pattern"),
    "hal_one_grey": _hal("find_pattern", grayscale=True),
    "hal_all": _hal("find_all_patterns"),
    "hal_scales": _hal("find_template_multiscale"),
    "hal_invariant": _hal("find_template_invariant", grayscale=False),
    "hal_invariant_grey": _hal("find_template_invariant"),
    "hal_all_invariant": _hal("find_all_template_invariant", grayscale=False),
    "healer": _heal,
    "healer_scales": _heal_smaller,
    "validator": _validate,
    "locator": _locate(),
    "locator_scales": _locate(multi_scale=True),
    "engine": _engine,
    "engine_coarse": _engine_coarse,
}
every_search = pytest.mark.parametrize("find", SEARCHES.values(), ids=SEARCHES.keys())


@every_search
def test_another_button_in_the_same_look_is_not_returned(find) -> None:
    save, screen = _button(YELLOW, "Save"), _screen(YELLOW, Print=PLACE)
    assert _score_at(screen, save, PLACE) >= 0.9

    assert find(screen, save) == []


@every_search
def test_the_searched_button_is_returned(find) -> None:
    ((x, y),) = find(_screen(YELLOW, Save=PLACE), _button(YELLOW, "Save"))

    assert abs(x - PLACE[0]) <= 1 and abs(y - PLACE[1]) <= 1


@pytest.mark.parametrize("name", [n for n in SEARCHES if n != "healer_scales"])
def test_the_right_button_is_returned_when_another_one_scores_higher(name: str) -> None:
    """Save has another look now, and Print has the look that Save had in the image."""
    save = _button(YELLOW, "Save")
    screen = _screen(LIGHT, Save=PLACE)
    x, y = OTHER_PLACE
    screen[y : y + 56, x : x + 180] = _button(YELLOW, "Print")
    right, wrong = _score_at(screen, save, PLACE), _score_at(screen, save, OTHER_PLACE)
    assert wrong > right >= THRESHOLD

    ((x, y),) = SEARCHES[name](screen, save)

    assert abs(x - PLACE[0]) <= 1 and abs(y - PLACE[1]) <= 1


@pytest.mark.parametrize("find_all", [False, True])
@pytest.mark.parametrize(
    ("before", "after"), [(LIGHT, HOVERED), (LIGHT, YELLOW), (BLUE, GREEN), (GREEN, BLUE)]
)
def test_the_same_button_in_another_look_is_found(before, after, find_all: bool) -> None:
    save, screen = _button(before, "Save"), _screen(after, Save=PLACE)
    assert _score_at(screen, save, PLACE) >= THRESHOLD

    ((x, y),) = _matcher(find_all)(screen, save)

    assert abs(x - PLACE[0]) <= 1 and abs(y - PLACE[1]) <= 1


def test_the_refused_match_of_one_size_does_not_hide_another_size() -> None:
    """The neighbour in the image's size covers the place of the smaller, right one."""
    save = _button(YELLOW, "Save")
    smaller = cv2.resize(save, (144, 45), interpolation=cv2.INTER_AREA)
    screen = _screen(YELLOW)
    screen[80:136, 300:480] = _button(YELLOW, "Print")
    screen[200:245, 300:444] = smaller

    for find in (
        _hal("find_template_invariant", scales=[1.0, 0.8], grayscale=False),
        _hal("find_all_template_invariant", scales=[1.0, 0.8], grayscale=False),
    ):
        ((x, y),) = find(screen, save)
        assert abs(x - 300) <= 1 and abs(y - 200) <= 1


def test_batch_patterns_with_one_name_are_each_compared_with_their_own_image() -> None:
    screen = _screen(YELLOW, Save=PLACE, Print=OTHER_PLACE)
    patterns = [_pattern(_button(YELLOW, label), "button") for label in ("Save", "Print")]

    found = BatchTemplateMatcher().find_all_patterns(screen, patterns, THRESHOLD)

    assert {(m.region.x, m.region.y) for m in found["button"]} == {PLACE, OTHER_PLACE}


def _lines() -> tuple[np.ndarray, np.ndarray]:
    """A screen full of lines, and an image of two lines with a label between them."""
    screen = np.full((600, 900, 3), 250, np.uint8)
    screen[::50] = 90
    image = screen[40:110, :60].copy()
    cv2.putText(image, "ab", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1)
    return screen, image


def test_the_batch_search_does_not_check_every_hit(monkeypatch) -> None:
    screen, image = _lines()
    checked = []
    check = batch_template_matcher.ContentCheck
    accepts = check.accepts
    monkeypatch.setattr(check, "accepts", lambda self, p: checked.append(p) or accepts(self, p))
    hits = MTM.findMatches([("ab", image)], screen, score_threshold=0.5)
    assert BatchTemplateMatcher().find_all_patterns(screen, [_pattern(image)], 0.5)["save"] == []
    assert 0 < len(checked) < len(hits) / 10


def test_the_batch_search_has_a_limit_and_says_so(monkeypatch, caplog) -> None:
    monkeypatch.setattr(batch_template_matcher, "MAX_MATCHES", 2)
    screen, image = _lines()
    for method in ("find_all_patterns", "find_all_patterns_multiscale"):
        found = getattr(BatchTemplateMatcher(), method)(
            screen, [_pattern(image), _pattern(_button(YELLOW, "Save"), "other")], 0.5
        )
        assert found["save"].limit_reached
        assert not found["other"].limit_reached
    assert "more than 2 matches" in caplog.text


def test_a_rotated_button_is_found_and_another_one_is_not() -> None:
    for label, count in (("Save", 1), ("Print", 0)):
        turned = OpenCVMatcher._rotate_template(_button(YELLOW, label), 90)
        screen = np.full((400, 400, 3), YELLOW[0], np.uint8)
        screen[100 : 100 + turned.shape[0], 150 : 150 + turned.shape[1]] = turned
        save = _button(YELLOW, "Save")

        found = _hal("find_template_invariant", scales=[1.0], rotations=[90.0])(screen, save)

        assert len(found) == count


# --- What is not compared


def _masked(label: str) -> tuple[np.ndarray, np.ndarray]:
    """A button of which the left third is hidden, and drawn in another colour."""
    image, mask = _button(YELLOW, label), np.ones((56, 180), np.float32)
    mask[:, :60] = 0
    image[:, :60] = (255, 0, 255)
    image[10:46:6, 10:50] = 0
    return image, mask


@pytest.mark.parametrize("find_all", [False, True])
def test_hidden_pixels_are_not_compared(find_all: bool) -> None:
    image, mask = _masked("Save")
    pattern = Pattern(id="save", name="save", pixel_data=image, mask=mask)

    def find(label: str):
        screen = _screen(YELLOW, **{label: PLACE})
        return TemplateMatcher().find_matches(screen, pattern, find_all, 0.99)

    (match,) = find("Save")
    assert (match.region.x, match.region.y) == PLACE
    assert find("Print") == []


def test_the_hal_matcher_does_not_compare_what_the_alpha_channel_hides() -> None:
    image, screen = _button(YELLOW, "Save"), _screen(YELLOW, Save=PLACE)
    image[20:32, 6:20] = 0  # a badge that the screen does not show
    alpha = np.full((56, 180), 255, np.uint8)
    alpha[12:44, :34] = 0
    transparent = Image.fromarray(np.dstack([image[:, :, ::-1], alpha]))

    for method in ("find_pattern", "find_template_invariant"):
        search = getattr(OpenCVMatcher(), method)
        assert search(_pil(screen), _pil(image), confidence=THRESHOLD) is None
        assert search(_pil(screen), transparent, confidence=THRESHOLD) is not None


def test_the_transparency_of_a_file_with_16_bits_is_read(tmp_path) -> None:
    pixels = np.full((20, 30, 4), 65535, np.uint16)
    path = tmp_path / "image.png"
    cv2.imwrite(str(path), pixels)
    assert template_checks.mask_of_file(path, pixels) is None

    pixels[:, :10, 3] = 0
    cv2.imwrite(str(path), pixels)
    mask = template_checks.mask_of_file(path, cv2.imread(str(path)))
    assert mask is not None and mask.dtype == np.uint8
    assert (mask[:, :10] == 0).all() and (mask[:, 10:] == 255).all()


def test_the_transparency_of_a_turned_file_is_turned_too(tmp_path) -> None:
    pixels = np.full((20, 30, 4), 255, np.uint8)
    pixels[:, :10, 3] = 0
    exif = Image.Exif()
    exif[0x0112] = 6  # shown turned to the right
    path = tmp_path / "image.png"
    Image.fromarray(pixels).save(path, exif=exif)

    mask = template_checks.mask_of_file(path, cv2.imread(str(path)))

    assert mask is not None and mask.shape == (30, 20)
    assert (mask[:10] == 0).all() and (mask[10:] == 255).all()
    assert template_checks.mask_of_file(path, pixels) is None  # where it was not turned


def _validate_transparent(screen: np.ndarray, pixels: np.ndarray, path) -> int:
    change = ExpectedChange(ChangeType.ELEMENT_APPEARS, pattern=pixels, similarity_threshold=0.7)
    empty = np.full_like(screen, screen[0, 0])
    return int(VisualValidator().validate(empty, screen, change).success)


def _locate_transparent(options: dict):
    def count(screen: np.ndarray, pixels: np.ndarray, path) -> int:
        locator = ImageLocator(path, threshold=THRESHOLD, **options)
        return len(asyncio.run(locator.find_all(screen)))

    return count


def _engine_transparent(options: dict):
    def count(screen: np.ndarray, pixels: np.ndarray, path) -> int:
        search = TemplateEngine().find_template(path, screen, threshold=THRESHOLD, **options)
        return len(asyncio.run(search))

    return count


@pytest.mark.parametrize(
    "count",
    [
        _validate_transparent,
        _locate_transparent({}),
        _locate_transparent({"multi_scale": True}),
        _engine_transparent({}),
        _engine_transparent({"multi_scale": True}),
    ],
)
def test_what_a_transparent_image_hides_is_not_compared(count, tmp_path) -> None:
    image = _button(YELLOW, "Save")
    image[20:32, 6:20] = 0  # a badge that the screen does not show
    alpha = np.full((56, 180), 255, np.uint8)
    alpha[12:44, :34] = 0
    path = tmp_path / "save.png"
    pixels = np.dstack([image, alpha])
    cv2.imwrite(str(path), pixels)
    assert count(_screen(YELLOW, Save=PLACE), pixels, path) == 1
    assert count(_screen(YELLOW, Print=PLACE), pixels, path) == 0


def _dialog(*values: str, width: int = 200) -> np.ndarray:
    """A dialog with a line for each value."""
    pixels = np.full((20 + 30 * len(values), width, 3), 245, np.uint8)
    cv2.rectangle(pixels, (2, 2), (width - 3, pixels.shape[0] - 3), (150, 150, 150), 1)
    for row, value in enumerate(values):
        for text, x in ((f"Name {row}", 12), (value, width * 11 // 20)):
            place = (x, 32 + 30 * row)
            cv2.putText(pixels, text, place, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30,) * 3, 1, 16)
    return pixels


@pytest.mark.parametrize("width", [200, 420, 700])
@pytest.mark.parametrize("find_all", [False, True])
def test_a_dialog_is_found_when_one_value_in_it_changed(find_all: bool, width: int) -> None:
    image = _dialog("Berlin", "4711", "Open", "Smith", "Yes", width=width)
    screen = _shown(LIGHT, _dialog("Berlin", "4711", "Closed", "Smith", "Yes", width=width))

    assert _matcher(find_all)(screen, image) == [PLACE]


def test_a_dialog_with_other_values_is_not_returned() -> None:
    image = _dialog("Berlin", "4711", "Open", "Smith", "Yes")
    screen = _shown(LIGHT, _dialog("Paris", "1208", "Closed", "Meyer", "No"))
    assert _score_at(screen, image, PLACE) >= THRESHOLD

    assert _matcher(False)(screen, image) == []


def test_a_picture_is_found_when_something_covers_a_little_of_it() -> None:
    image = np.random.default_rng(7).integers(0, 256, (120, 150, 3), np.uint8)
    covered = image.copy()
    covered[50:70, 60:80] = 128

    assert _matcher(True)(_shown(LIGHT, covered), image) == [PLACE]


def _keypad() -> np.ndarray:
    """A panel with a large number over keys with one character each."""
    pixels = np.full((300, 260, 3), 243, np.uint8)
    cv2.putText(pixels, "1,284", (90, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (30,) * 3, 2, 16)
    for number, key in enumerate("789x456-123+0.="):
        x, y = 8 + 62 * (number % 4), 80 + 54 * (number // 4)
        cv2.rectangle(pixels, (x, y), (x + 56, y + 48), (200,) * 3, 1)
        cv2.putText(pixels, key, (x + 22, y + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30,) * 3, 1, 16)
    return pixels


def _list(*values: str, pitch: int) -> np.ndarray:
    """A list with little space between the lines."""
    pixels = np.full((pitch * len(values) + 20, 320, 3), 245, np.uint8)
    cv2.rectangle(pixels, (2, 2), (317, pixels.shape[0] - 3), (140,) * 3, 1)
    for row, value in enumerate(values):
        for text, x in ((f"type {row}", 24), (value, 160)):
            place = (x, 23 + pitch * row)
            cv2.putText(pixels, text, place, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30,) * 3, 1, 16)
    return pixels


def _drawing() -> np.ndarray:
    """An illustration of flat shapes that do not touch."""
    pixels = np.full((200, 300, 3), 225, np.uint8)
    for number in range(24):
        x, y = 32 + 47 * (number % 6), 28 + 48 * (number // 6)
        colour = (30 + 8 * number, 200 - 8 * number, 90)
        if number % 2:
            cv2.circle(pixels, (x, y), 12, colour, -1)
        else:
            cv2.rectangle(pixels, (x - 12, y - 12), (x + 12, y + 12), colour, -1)
    return pixels


def _with_pointer(pixels: np.ndarray, x: int, y: int) -> np.ndarray:
    """The same pixels with a mouse pointer on them."""
    shape = [(0, 0), (0, 17), (4, 13), (7, 19), (10, 18), (7, 12), (12, 12)]
    points = np.array(shape, np.int32) + (x, y)
    seen = cv2.fillPoly(pixels.copy(), [points], (255,) * 3, 16)
    return cv2.polylines(seen, [points], True, (0,) * 3, 1, 16)


@pytest.mark.parametrize(
    "image, seen",
    [
        (_keypad(), _with_pointer(_keypad(), 100, 170)),
        (
            _list("Berlin", "4711", "Open", "Smith", "Yes", "12", "Draft", "98.10", pitch=16),
            _list("Berlin", "4711", "Open", "Meyer", "Yes", "12", "Draft", "98.10", pitch=16),
        ),
        (
            _list("Berlin", "Smith", "Open", "4711", pitch=18),
            _list("Berlin", "Meyer", "Open", "4711", pitch=18),
        ),
        (_drawing(), _with_pointer(_drawing(), 120, 70)),
    ],
    ids=[
        "pointer on a keypad",
        "value in a close list",
        "value in four lines",
        "pointer on a drawing",
    ],
)
def test_a_panel_is_found_when_a_little_of_it_differs(image: np.ndarray, seen: np.ndarray) -> None:
    assert _matcher(True)(_shown(LIGHT, seen), image) == [PLACE]


def test_one_other_word_in_a_card_of_two_lines_refuses_it() -> None:
    def card(question: str) -> np.ndarray:
        pixels = np.full((70, 300, 3), 245, np.uint8)
        cv2.rectangle(pixels, (1, 1), (298, 68), (140,) * 3, 1)
        for text, y in ((question, 26), ("For all users", 48)):
            cv2.putText(pixels, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30,) * 3, 1, 16)
        return pixels

    image = card("Turn the backup on?")
    screen = _shown(LIGHT, card("Turn the backup off?"))
    assert _score_at(screen, image, PLACE) >= THRESHOLD
    assert _matcher(True)(screen, image) == []
    assert _matcher(True)(_shown(LIGHT, image), image) == [PLACE]


def _tile(label: str) -> np.ndarray:
    """A large picture with a short label under it.

    The picture has many clear edges. With fewer, it is not seen as one picture, and the
    other label is accepted.
    """
    picture = np.random.default_rng(0).integers(0, 256, (24, 24, 3), np.uint8)
    pixels = np.full((178, 152, 3), 235, np.uint8)
    cv2.rectangle(pixels, (1, 1), (150, 176), (150, 150, 150), 1)
    pixels[12:140, 12:140] = cv2.resize(picture, (128, 128), interpolation=cv2.INTER_CUBIC)
    cv2.putText(pixels, label, (16, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30,) * 3, 1, 16)
    return pixels


def test_another_label_under_a_large_picture_refuses_it() -> None:
    image = _tile("Printer 1")
    screen = _shown(LIGHT, _tile("Scanner 1"))
    assert _score_at(screen, image, PLACE) >= THRESHOLD
    assert _matcher(True)(screen, image) == []
    assert _matcher(True)(_shown(LIGHT, image), image) == [PLACE]


def _row(style, label: str, width: int, icon: int) -> np.ndarray:
    """A wide button or a row of a list, with its text at the left."""
    _, face, text, border = style
    height = max(56, icon + 24)
    pixels = np.full((height, width, 3), face, np.uint8)
    cv2.rectangle(pixels, (1, 1), (width - 2, height - 2), border, 1)
    left = 12
    if icon:
        cv2.rectangle(pixels, (10, 12), (10 + icon, 12 + icon), text, 2)
        left = 22 + icon
    base = (left, height // 2 + 5)
    cv2.putText(pixels, label, base, cv2.FONT_HERSHEY_SIMPLEX, 0.5, text, 1, cv2.LINE_AA)
    return pixels


@pytest.mark.parametrize("icon", [0, 32, 72])
@pytest.mark.parametrize(
    "searched, shown",
    [
        ("Turn automatic updates on", "Turn automatic updates off"),
        ("Show all open invoices", "Show all paid invoices"),
        ("Approve the payment of 100 EUR", "Approve the payment of 900 EUR"),
    ],
)
def test_one_other_word_in_a_wide_button_refuses_it(searched: str, shown: str, icon: int) -> None:
    image = _row(LIGHT, searched, 340, icon=icon)
    screen = _shown(LIGHT, _row(LIGHT, shown, 340, icon=icon))
    assert _matcher(True)(screen, image) == []
    assert _matcher(True)(_shown(LIGHT, image), image) == [PLACE]


@pytest.mark.parametrize("contrast", [45, 55])
def test_the_label_of_a_disabled_button_is_compared(contrast: int) -> None:
    faint = ((250,) * 3, (238,) * 3, (238 - contrast,) * 3, (150,) * 3)
    image = _button(faint, "Save")
    assert _matcher(True)(_screen(faint, Print=PLACE, Delete=OTHER_PLACE), image) == []
    assert _matcher(True)(_screen(faint, Save=PLACE, Delete=OTHER_PLACE), image) == [PLACE]


def test_an_image_without_edges_is_found_as_before() -> None:
    fade = np.repeat(np.linspace(150, 200, 180).astype(np.uint8)[None, :, None], 3, axis=2)
    image = np.repeat(fade, 56, axis=0)

    for find_all in (False, True):
        assert _matcher(find_all)(_shown(LIGHT, image), image)[0] == PLACE


# --- What the search says about it


def test_the_debug_data_says_that_the_match_was_refused() -> None:
    save = _pattern(_button(YELLOW, "Save"))

    def debug(label: str) -> dict:
        screen = _screen(YELLOW, **{label: PLACE})
        _, data = TemplateMatcher().find_matches_with_debug(
            screen, save, similarity=THRESHOLD, collect_debug=True
        )
        return data

    refused, found = debug("Print"), debug("Save")

    assert "other content than the image" in refused["why_failed"]
    assert f"at ({PLACE[0]}, {PLACE[1]})" in refused["why_failed"]
    assert refused["top_matches"][0]["refused"]
    assert found["why_failed"] is None
    assert not any("refused" in top for top in found["top_matches"])


@pytest.mark.parametrize("find_all", [False, True])
def test_a_search_that_gives_up_says_so(monkeypatch, caplog, find_all: bool) -> None:
    monkeypatch.setattr(best_positions, "MAX_MATCHES", 1)
    screen = _screen(YELLOW, Print=PLACE, Delete=OTHER_PLACE)

    with caplog.at_level(logging.WARNING):
        assert _matcher(find_all)(screen, _button(YELLOW, "Save")) == []

    assert "stopped with more matches to check" in caplog.text


# --- The entry points


def _find_action(monkeypatch, label: str, **options):
    """Find a yellow Save where only one yellow button is, with the real cascade."""
    shown = FakeScreen([])
    shown.desktop[:] = YELLOW[0]
    shown.draw(*PLACE, _button(YELLOW, label)[:, :, ::-1])  # FakeScreen holds RGB
    monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *_, **__: shown)
    # Cut out with some of the screen around it, as its border is no edge otherwise
    x, y = PLACE
    save = _screen(YELLOW, Save=PLACE)[y - 4 : y + 60, x - 4 : x + 184]

    (result,) = asyncio.run(
        RealFindImplementation().execute(
            [_pattern(save)], FindOptions(similarity=THRESHOLD, **options)
        )
    )
    return [m.target.region for m in result.matches.to_list()]


OPTIONS = [{}, {"find_all": True}, {"grayscale": True}, {"edge_detection": True}]


def test_a_find_does_not_act_on_another_button_in_the_same_colours(monkeypatch) -> None:
    for options in OPTIONS:
        assert _find_action(monkeypatch, "Print", **options) == [], options


@pytest.mark.parametrize("options", OPTIONS, ids=["one", "all", "grey", "edges"])
def test_a_find_acts_on_the_searched_button(monkeypatch, options) -> None:
    (region,) = _find_action(monkeypatch, "Save", **options)

    assert (region.x, region.y) == (PLACE[0] - 4, PLACE[1] - 4)


def test_a_cached_place_that_shows_another_button_is_a_miss(tmp_path) -> None:
    save, (x, y) = _pattern(_button(YELLOW, "Save")), PLACE
    cache = ActionCache(cache_dir=tmp_path)
    key = cache.build_key(save)
    cache.store(key, (x + 90, y + 28), Region(x, y, 180, 56), 0.95)

    assert cache.try_get(key, _screen(YELLOW, Save=PLACE), save).hit

    result = cache.try_get(key, _screen(YELLOW, Print=PLACE), save)

    assert not result.hit
    assert "other content" in result.invalidation_reason


def test_another_button_is_not_the_one_that_should_appear() -> None:
    expected = ExpectedChange(ChangeType.ELEMENT_APPEARS, pattern=_button(YELLOW, "Save"))

    def appeared(**labels: tuple[int, int]) -> bool:
        before, after = _screen(YELLOW), _screen(YELLOW, **labels)
        return VisualValidator().validate(before, after, expected).success

    assert appeared(Save=PLACE)
    assert not appeared(Print=PLACE)


def test_find_on_screen_does_not_return_another_button(monkeypatch) -> None:
    def find_save(**labels: tuple[int, int]):
        shown = SimpleNamespace(
            capture_screen=lambda *_, **__: _pil(_screen(YELLOW, **labels)),
            get_monitors=lambda: [Monitor(0, 0, 0, 700, 400, is_primary=True)],
        )
        monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *_, **__: shown)
        return capture.ScreenCapture().find_on_screen(_pil(_button(YELLOW, "Save")))

    assert find_save(Save=PLACE) is not None
    assert find_save(Print=PLACE) is None


def test_the_healer_does_not_return_another_button() -> None:
    def heal(**labels: tuple[int, int]):
        context = HealingContext("the Save button")
        screen = _screen(YELLOW, **labels)
        return VisionHealer().heal(screen, context, _button(YELLOW, "Save"))

    assert heal(Save=PLACE).success
    assert not heal(Print=PLACE).success


def test_an_image_locator_does_not_return_another_button(tmp_path) -> None:
    path = tmp_path / "save.png"
    cv2.imwrite(str(path), _button(YELLOW, "Save"))

    def count(**labels: tuple[int, int]) -> int:
        locator = ImageLocator(path, threshold=THRESHOLD)
        return len(asyncio.run(locator.find_all(_screen(YELLOW, **labels))))

    assert count(Save=PLACE) == 1
    assert count(Print=PLACE) == 0


# --- The blur


def test_the_edge_detector_does_not_use_the_blur_that_varies(monkeypatch) -> None:
    def refuse(*_, **__):
        raise AssertionError("cv2.GaussianBlur gives other pixels from call to call")

    screen = _screen(LIGHT, Save=PLACE)
    expected, _, _ = EdgeDetector().detect(screen, "before")
    monkeypatch.setattr(cv2, "GaussianBlur", refuse)

    detections, _, _ = EdgeDetector().detect(screen, "after")

    assert detections and len(detections) == len(expected)
