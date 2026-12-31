"""The edge search does not return another button that has the same frame.

The outline of a button is mostly its frame, so the edges of two buttons of one
toolbar agree well even though their labels differ.
"""

import asyncio

import cv2
import numpy as np
import pytest

from qontinui.actions.find.find_options import FindOptions
from qontinui.actions.find.real_find_implementation import RealFindImplementation
from qontinui.find.backends import edge_template_backend
from qontinui.find.backends.edge_template_backend import EdgeTemplateMatchBackend
from qontinui.hal.factory import HALFactory
from qontinui.model.element import Pattern

from .test_search_region_applied_once import FakeScreen

THRESHOLD = 0.7
PLACE = (300, 200)
OTHER_PLACE = (300, 80)

# Screen, face, text and border colours, BGR
LIGHT = ((250, 250, 250), (225, 225, 225), (30, 30, 30), (150, 150, 150))
HOVERED = ((250, 250, 250), (205, 205, 205), (30, 30, 30), (120, 120, 120))
DISABLED = ((250, 250, 250), (238, 238, 238), (165, 165, 165), (205, 205, 205))
BLUE = ((250, 250, 250), (200, 110, 20), (255, 255, 255), (150, 80, 10))
GREEN = ((240, 240, 240), (80, 170, 60), (255, 255, 255), (40, 90, 30))
GREEN_ON_DARK = ((30, 30, 30), (80, 170, 60), (255, 255, 255), (160, 220, 150))
YELLOW = ((240, 240, 240), (90, 210, 240), (20, 20, 20), (90, 90, 90))


def _button(style, label: str) -> np.ndarray:
    _, face, text, border = style
    pixels = np.full((56, 180, 3), face, np.uint8)
    cv2.rectangle(pixels, (0, 0), (179, 55), border, 2)
    (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    corner = ((180 - width) // 2, (56 + height) // 2)
    cv2.putText(pixels, label, corner, cv2.FONT_HERSHEY_SIMPLEX, 0.5, text, 1, cv2.LINE_AA)
    return pixels


def _screen(style, **labels: tuple[int, int]) -> np.ndarray:
    screen = np.full((400, 700, 3), style[0], np.uint8)
    for label, (x, y) in labels.items():
        screen[y : y + 56, x : x + 180] = _button(style, label)
    return screen


def _score_at(screen: np.ndarray, image: np.ndarray, place: tuple[int, int]) -> float:
    """Score of the whole edge image near a place, the only one there used to be."""
    backend = EdgeTemplateMatchBackend()
    scores = cv2.matchTemplate(
        backend._to_edges(screen), backend._to_edges(image), cv2.TM_CCOEFF_NORMED
    )
    x, y = place
    return float(scores[y - 2 : y + 3, x - 2 : x + 3].max())


def _find(image: np.ndarray, screen: np.ndarray, find_all: bool = True):
    config = {"min_confidence": THRESHOLD, "find_all": find_all}
    return EdgeTemplateMatchBackend().find(image, screen, config)


@pytest.mark.parametrize("find_all", [False, True])
@pytest.mark.parametrize("label", ["Print", "Export", "Send", "Safe", "Saved"])
def test_a_button_with_another_label_is_not_returned(label: str, find_all: bool) -> None:
    save = _button(GREEN, "Save")
    screen = _screen(YELLOW, **{label: PLACE})
    assert _score_at(screen, save, PLACE) >= THRESHOLD

    assert _find(save, screen, find_all) == []


@pytest.mark.parametrize(
    ("before", "after"), [(LIGHT, HOVERED), (BLUE, DISABLED), (GREEN, GREEN_ON_DARK)]
)
def test_the_same_button_in_another_look_is_found(before, after) -> None:
    (match,) = _find(_button(before, "Save"), _screen(after, Save=PLACE))

    assert abs(match.x - PLACE[0]) <= 1 and abs(match.y - PLACE[1]) <= 1


def test_a_label_whose_edges_agree_only_in_part_is_found() -> None:
    """Faint text gives other edges; the worst part agrees between 0.5 and 0.6."""
    assert len(_find(_button(DISABLED, "Print"), _screen(BLUE, Print=PLACE))) == 1


@pytest.mark.parametrize("find_all", [False, True])
def test_only_the_searched_one_of_two_buttons_is_returned(find_all: bool) -> None:
    save = _button(GREEN, "Save")
    screen = _screen(GREEN_ON_DARK, Print=OTHER_PLACE, Save=PLACE)
    assert _score_at(screen, save, OTHER_PLACE) >= THRESHOLD

    (match,) = _find(save, screen, find_all)

    assert abs(match.x - PLACE[0]) <= 1 and abs(match.y - PLACE[1]) <= 1


def _tile(style, label: str) -> np.ndarray:
    """A toolbar button with an icon above its label."""
    _, face, text, border = style
    pixels = np.full((64, 72, 3), face, np.uint8)
    cv2.rectangle(pixels, (0, 0), (71, 63), border, 1)
    cv2.rectangle(pixels, (25, 9), (47, 33), text, 2)
    cv2.line(pixels, (30, 21), (42, 21), text, 2)
    (width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    corner = ((72 - width) // 2, 54)
    cv2.putText(pixels, label, corner, cv2.FONT_HERSHEY_SIMPLEX, 0.45, text, 1, cv2.LINE_AA)
    return pixels


def _with_icon(style, label: str) -> np.ndarray:
    """A button with an icon beside its label."""
    _, face, text, border = style
    pixels = np.full((40, 120, 3), face, np.uint8)
    cv2.rectangle(pixels, (0, 0), (119, 39), border, 1)
    cv2.rectangle(pixels, (10, 9), (32, 31), text, 2)
    cv2.line(pixels, (15, 20), (27, 20), text, 2)
    cv2.putText(pixels, label, (42, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text, 1, cv2.LINE_AA)
    return pixels


def _row(style, title: str) -> np.ndarray:
    """A button with a title and a second line that every row of the list has."""
    _, face, text, border = style
    pixels = np.full((72, 200, 3), face, np.uint8)
    cv2.rectangle(pixels, (0, 0), (199, 71), border, 1)
    cv2.putText(pixels, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text, 1, cv2.LINE_AA)
    cv2.putText(
        pixels, "Invoice 12", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, text, 1, cv2.LINE_AA
    )
    return pixels


def _thick(style, label: str) -> np.ndarray:
    """A button with a thick border, whose corners are a little rounded."""
    pixels = _button((*style[:3], style[1]), label)
    cv2.rectangle(pixels, (4, 4), (175, 51), style[3], 8)
    return pixels


def _shown(style, button: np.ndarray) -> np.ndarray:
    screen = _screen(style)
    x, y = PLACE
    screen[y : y + button.shape[0], x : x + button.shape[1]] = button
    return screen


@pytest.mark.parametrize(
    ("draw", "label", "other"),
    [
        (_tile, "Save", "Safe"),
        (_tile, "Save", "Send"),
        (_tile, "Open", "Save"),
        (_with_icon, "Save", "Safe"),
        (_with_icon, "Save", "Send"),
        (_with_icon, "Saved", "Save"),
        (_row, "Delete", "Detail"),
    ],
)
def test_an_icon_or_a_second_line_does_not_hide_another_label(draw, label, other) -> None:
    image = draw(LIGHT, label)
    screen = _shown(HOVERED, draw(HOVERED, other))
    assert _score_at(screen, image, PLACE) >= THRESHOLD

    assert _find(image, screen) == []
    assert len(_find(image, _shown(HOVERED, draw(HOVERED, label)))) == 1


@pytest.mark.parametrize("move", [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_a_button_whose_label_moved_one_pixel_is_found(move: tuple[int, int]) -> None:
    pressed = _button(HOVERED, "Save")
    pressed[4:-4, 4:-4] = np.roll(pressed[4:-4, 4:-4], move, axis=(0, 1))

    assert len(_find(_button(LIGHT, "Save"), _shown(HOVERED, pressed))) == 1


@pytest.mark.parametrize(("label", "found"), [("Safe", 0), ("Save", 1)])
def test_a_thick_border_is_all_frame(label: str, found: int) -> None:
    """The image was cut out with some of the screen around the button."""
    image = _shown(LIGHT, _thick(LIGHT, "Save"))
    x, y = PLACE
    image = image[y - 4 : y + 60, x - 4 : x + 184]
    screen = _shown(HOVERED, _thick(HOVERED, label))
    assert _score_at(screen, image, (x - 4, y - 4)) >= THRESHOLD

    assert len(_find(image, screen)) == found


def test_the_label_of_a_small_button_with_a_thick_border_is_compared() -> None:
    """Its border takes so much room that its inner edge is no frame by the image's size."""

    def draw(style, label: str) -> np.ndarray:
        pixels = np.full((36, 98, 3), style[0], np.uint8)
        pixels[4:32, 4:94] = style[3]
        pixels[9:27, 9:89] = style[1]
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        corner = (4 + (90 - width) // 2, 4 + (28 + height) // 2)
        cv2.putText(pixels, label, corner, cv2.FONT_HERSHEY_SIMPLEX, 0.4, style[2], 1, cv2.LINE_AA)
        return pixels

    image, screen = draw(LIGHT, "Save"), _shown(HOVERED, draw(HOVERED, "Send"))
    assert _score_at(screen, image, PLACE) >= THRESHOLD

    assert _find(image, screen) == []


def test_a_dot_beside_the_label_does_not_make_the_parts_tiny() -> None:
    def draw(style) -> np.ndarray:
        pixels = np.full((40, 120, 3), style[1], np.uint8)
        cv2.rectangle(pixels, (0, 0), (119, 39), style[3], 1)
        cv2.putText(
            pixels, "Save", (30, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, style[2], 1, cv2.LINE_AA
        )
        pixels[31:33, 60:62] = style[2]
        return pixels

    assert len(_find(draw(LIGHT), _shown(DISABLED, draw(DISABLED)))) == 1


def test_a_few_stray_edge_pixels_do_not_refuse_the_match() -> None:
    edges = np.zeros((40, 120), np.uint8)
    cv2.rectangle(edges, (10, 10), (30, 30), 255)
    seen = edges.copy()
    seen[20, 80:85] = 255

    assert edge_template_backend._Content(edges).is_at(seen, 0, 0)


def test_rounded_corners_do_not_refuse_the_match() -> None:
    image = _thick(LIGHT, "Save")

    assert len(_find(image, _shown(HOVERED, _thick(HOVERED, "Save")))) == 1


def _rounded(style, label: str) -> np.ndarray:
    """A button with a thin border and round corners, cut out right at its edge."""
    background, face, text, border = style
    big = np.full((128, 400, 3), background, np.uint8)  # drawn larger to smooth the corners
    for inset, color in ((0, border), (4, face)):
        for x in (24, 375):
            for y in (24, 103):
                cv2.circle(big, (x, y), 24 - inset, color, -1)
        cv2.rectangle(big, (24, inset), (375, 127 - inset), color, -1)
        cv2.rectangle(big, (inset, 24), (399 - inset, 103), color, -1)
    pixels = cv2.resize(big, (100, 32), interpolation=cv2.INTER_AREA)
    cv2.putText(pixels, label, (30, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text, 1, cv2.LINE_AA)
    return pixels


def test_a_round_button_cut_out_at_its_edge_is_found() -> None:
    screen = _shown(BLUE, _rounded(BLUE, "Open"))

    assert len(_find(_rounded(LIGHT, "Open"), screen)) == 1


def test_an_icon_in_the_corner_of_the_image_is_no_rounded_corner() -> None:
    edges = np.zeros((40, 120), np.uint8)
    cv2.rectangle(edges, (60, 12), (90, 28), 255)
    seen = edges.copy()
    cv2.rectangle(edges, (1, 1), (24, 30), 255)

    assert not edge_template_backend._Content(edges).is_at(seen, 0, 0)


@pytest.mark.parametrize(("label", "other"), [("On", "Off"), ("OK", "On"), ("OK", "Off")])
def test_a_short_label_is_not_taken_for_another(label: str, other: str) -> None:
    image = _button(LIGHT, label)
    screen = _shown(HOVERED, _button(HOVERED, other))
    assert _score_at(screen, image, PLACE) >= THRESHOLD

    assert _find(image, screen) == []
    assert len(_find(image, _shown(HOVERED, _button(HOVERED, label)))) == 1


def test_an_image_with_edges_of_its_own_in_an_empty_frame_is_found() -> None:
    def draw(style) -> np.ndarray:
        """A small box in a larger one; their edges are too close to tell apart."""
        pixels = np.full((33, 34, 3), style[0], np.uint8)
        cv2.rectangle(pixels, (5, 21), (24, 11), style[2], 1)
        cv2.rectangle(pixels, (4, 8), (29, 26), style[2], 1)
        return pixels

    assert len(_find(draw(LIGHT), _shown(LIGHT, draw(LIGHT)))) == 1
    assert len(_find(draw(LIGHT), _shown(GREEN_ON_DARK, draw(GREEN_ON_DARK)))) == 1


def _field(style, content: str) -> np.ndarray:
    """A text field, or a small box with or without a tick."""
    _, face, text, border = style
    height, width = (20, 20) if content in ("tick", "no tick") else (36, 220)
    pixels = np.full((height, width, 3), face, np.uint8)
    cv2.rectangle(pixels, (0, 0), (width - 1, height - 1), border, 1)
    if content == "tick":
        cv2.polylines(pixels, [np.array([(5, 10), (9, 14), (15, 6)])], False, text, 2)
    elif content != "no tick":
        cv2.putText(pixels, content, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text, 1, cv2.LINE_AA)
    return pixels


@pytest.mark.parametrize(
    ("content", "other"), [("no tick", "tick"), ("tick", "no tick"), ("", "john smith")]
)
def test_an_empty_frame_is_not_taken_for_a_filled_one(content: str, other: str) -> None:
    margin = ((4, 4), (4, 4), (0, 0))
    image = np.pad(_field(LIGHT, content), margin, constant_values=LIGHT[0][0])
    screen = _shown(HOVERED, _field(HOVERED, other))
    place = (PLACE[0] - 4, PLACE[1] - 4)
    assert _score_at(screen, image, place) >= THRESHOLD

    assert _find(image, screen) == []
    assert len(_find(image, _shown(HOVERED, _field(HOVERED, content)))) == 1


def test_the_corners_of_an_inner_outline_do_not_hide_a_missing_tick() -> None:
    white = ((255, 255, 255), (255, 255, 255), (30, 30, 30), (120, 120, 120))
    margin = ((4, 4), (4, 4), (0, 0))
    image = np.pad(_field(white, "tick"), margin, constant_values=255)
    screen = _shown(white, _field(white, "no tick"))
    assert _score_at(screen, image, (PLACE[0] - 4, PLACE[1] - 4)) >= THRESHOLD

    assert _find(image, screen) == []
    assert len(_find(image, _shown(white, _field(white, "tick")))) == 1


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_pixels_of_another_type_are_an_error_and_not_a_miss(dtype) -> None:
    image = _button(LIGHT, "Save")

    with pytest.raises(TypeError, match="cannot search"):
        _find(image, _screen(HOVERED, Save=PLACE).astype(dtype))


def test_edges_on_the_border_of_the_image_do_not_refuse_the_match() -> None:
    """The image does not show whether there is an edge, but the screen does."""
    screen = _shown(YELLOW, _tile(YELLOW, "Save"))

    assert len(_find(_tile(LIGHT, "Save"), screen)) == 1


def test_text_that_only_the_screen_has_refuses_the_match() -> None:
    save = _button(LIGHT, "Save")
    more = _button(HOVERED, "Save")
    cv2.putText(more, "as", (130, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, HOVERED[2], 1, cv2.LINE_AA)
    screen = _shown(HOVERED, more)
    assert _score_at(screen, save, PLACE) >= THRESHOLD

    assert _find(save, screen) == []


@pytest.mark.parametrize("corner", ["top left", "bottom right"])
def test_another_button_in_the_corner_of_the_screen_is_refused(corner: str) -> None:
    """There is no place one pixel further out to compare."""
    screen = _screen(HOVERED, Safe=(0, 0) if corner == "top left" else (520, 344))

    assert _find(_button(LIGHT, "Save"), screen) == []


def test_a_part_that_is_all_edges_agrees_with_itself() -> None:
    edges = np.zeros((40, 40), np.uint8)
    edges[8:32, 8:32] = 255

    assert edge_template_backend._Content(edges).is_at(edges, 0, 0)


def test_the_edges_of_a_low_image_are_the_same_each_time() -> None:
    pixels = np.random.default_rng(1).integers(0, 255, (20, 400), np.uint8)
    backend = EdgeTemplateMatchBackend()

    # cv2.GaussianBlur varies on many threads only, and OpenCVMatcher sets 4 for the process
    threads = cv2.getNumThreads()
    cv2.setNumThreads(32)
    try:
        seen = {backend._to_edges(pixels).tobytes() for _ in range(200)}
    finally:
        cv2.setNumThreads(threads)

    assert len(seen) == 1


def test_blurs_as_opencv_does() -> None:
    pixels = np.random.default_rng(1).integers(0, 255, (100, 100), np.uint8)

    blurred = edge_template_backend._blur(pixels)

    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)  # on many threads the result of cv2.GaussianBlur varies
    try:
        expected = cv2.GaussianBlur(pixels, (5, 5), 0)
    finally:
        cv2.setNumThreads(threads)
    np.testing.assert_array_equal(blurred, expected)


@pytest.mark.parametrize("cut_short", [False, True])
def test_says_that_buttons_were_left_unchecked(monkeypatch, caplog, cut_short: bool) -> None:
    find_best_positions = edge_template_backend.find_best_positions
    monkeypatch.setattr(
        edge_template_backend,
        "find_best_positions",
        lambda *args: (find_best_positions(*args)[0], cut_short),
    )

    assert _find(_button(GREEN, "Save"), _screen(YELLOW, Print=PLACE)) == []

    assert ("more matches than were checked" in caplog.text) == cut_short


def _find_action(monkeypatch, label: str):
    """Find a green Save where only a yellow button is, with the real cascade."""
    shown = FakeScreen([])
    shown.desktop[:] = YELLOW[0]
    shown.draw(*PLACE, _button(YELLOW, label)[:, :, ::-1])  # FakeScreen holds RGB
    monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *_, **__: shown)
    save = Pattern.from_image(_button(GREEN, "Save"), name="save")

    (result,) = asyncio.run(
        RealFindImplementation().execute([save], FindOptions(similarity=THRESHOLD))
    )
    return [m.target.region for m in result.matches.to_list()]


def test_a_find_action_does_not_act_on_another_button(monkeypatch) -> None:
    assert _find_action(monkeypatch, "Print") == []


def test_a_find_action_acts_on_the_searched_button(monkeypatch) -> None:
    (region,) = _find_action(monkeypatch, "Save")

    assert abs(region.x - PLACE[0]) <= 1 and abs(region.y - PLACE[1]) <= 1
