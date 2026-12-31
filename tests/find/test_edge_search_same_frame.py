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
DARK = ((250, 250, 250), (60, 60, 60), (230, 230, 230), (180, 180, 180))
YELLOW = ((240, 240, 240), (90, 210, 240), (20, 20, 20), (90, 90, 90))
WHITE = ((243, 243, 243), (255, 255, 255), (26, 26, 26), (200, 200, 200))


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


# Where a mark is in a box of size 1: the radius of a dot, or a line and its thickness
_MARKS = {
    "dot": (1 / 4,),
    "large dot": (0.3,),
    "tick": ([(1 / 4, 1 / 2), (7 / 16, 11 / 16), (3 / 4, 5 / 16)], 1 / 8),
    "dash": ([(1 / 4, 1 / 2), (3 / 4, 1 / 2)], 1 / 8),
    "thin dash": ([(0.28, 1 / 2), (0.72, 1 / 2)], 0.07),
}


def _choice(
    style, side: int, border: int, shape: str, mark: str, margin: int = 2, move=(0, 0)
) -> np.ndarray:
    """A check box or a radio button with some of the screen around it.

    The mark can be moved by a part of a pixel, to the right and down.
    """
    background, face, color, edge = style
    size = 8 * side
    big = np.full((size, size, 3), background, np.uint8)  # drawn larger to smooth it
    for inset, fill in ((0, edge), (8 * border, face)):
        if shape == "round":
            cv2.circle(big, (size // 2, size // 2), size // 2 - inset, fill, -1)
        else:
            cv2.rectangle(big, (inset, inset), (size - 1 - inset, size - 1 - inset), fill, -1)
    if mark.endswith("dot"):
        center = [round(size / 2 + 8 * by) for by in move]
        cv2.circle(big, center, round(_MARKS[mark][0] * size), color, -1)
    elif mark:
        points, thickness = _MARKS[mark]
        line = np.round(np.array(points) * size + 8 * np.array(move)).astype(np.int32)
        cv2.polylines(big, [line], False, color, round(thickness * size))
    pixels = np.full((side + 2 * margin, side + 2 * margin, 3), background, np.uint8)
    pixels[margin : margin + side, margin : margin + side] = cv2.resize(
        big, (side, side), interpolation=cv2.INTER_AREA
    )
    return pixels


@pytest.mark.parametrize(
    ("side", "border", "shape", "chosen", "before", "after"),
    [
        (14, 1, "round", True, LIGHT, HOVERED),
        (14, 2, "square", False, LIGHT, HOVERED),
        (14, 2, "square", True, YELLOW, HOVERED),
        (16, 2, "round", True, GREEN, BLUE),
        (16, 2, "round", False, GREEN, BLUE),
        (20, 2, "square", True, LIGHT, HOVERED),
        (24, 2, "square", True, LIGHT, GREEN_ON_DARK),
        (24, 2, "round", False, LIGHT, HOVERED),
        (24, 3, "round", False, LIGHT, YELLOW),
        (28, 3, "round", False, GREEN, HOVERED),
    ],
)
def test_a_box_in_another_state_is_not_returned(side, border, shape, chosen, before, after) -> None:
    mark = "dot" if shape == "round" else "tick"
    same, other = (mark, "") if chosen else ("", mark)
    image = _choice(before, side, border, shape, same)
    screen = _shown(after, _choice(after, side, border, shape, other))
    assert _score_at(screen, image, PLACE) >= THRESHOLD

    assert _find(image, screen) == []
    assert len(_find(image, _shown(after, _choice(after, side, border, shape, same)))) == 1


@pytest.mark.parametrize(
    ("side", "border", "shape", "mark", "margin", "move", "before", "after"),
    [
        # The mark is half a pixel or a whole one beside its place
        (22, 1, "round", "large dot", 2, (1, 0), GREEN_ON_DARK, GREEN_ON_DARK),
        (28, 1, "round", "large dot", 4, (-1, 0), GREEN, GREEN),
        (28, 1, "round", "large dot", 2, (0.5, 0), GREEN, GREEN),
        (18, 3, "square", "thin dash", 4, (0.5, 0), BLUE, GREEN_ON_DARK),
        (14, 3, "round", "dot", 2, (1, 1), BLUE, HOVERED),
        (28, 2, "round", "large dot", 2, (0, 0.5), BLUE, BLUE),
        (24, 3, "round", "dot", 4, (0, -0.5), YELLOW, HOVERED),
        # Each of the two looks has a value that is two values in the other one
        (14, 3, "square", "thin dash", 4, (0.5, 0), YELLOW, GREEN),
        (14, 3, "square", "thin dash", 4, (0, 0), GREEN, GREEN_ON_DARK),
        (16, 3, "round", "dot", 4, (0, 0.5), HOVERED, GREEN_ON_DARK),
        # The dot almost fills the middle, or leaves little of the face in it
        (24, 3, "round", "large dot", 4, (0, 0.5), DISABLED, BLUE),
        (18, 1, "round", "large dot", 4, (-1, 0), DISABLED, DISABLED),
        (28, 3, "round", "large dot", 4, (0.5, 0), DISABLED, HOVERED),
        # The border reaches into the middle, or the middle is narrow
        (18, 2, "round", "dot", 4, (1, 0), DISABLED, DISABLED),
        (14, 2, "square", "thin dash", 4, (0.5, 0), GREEN, GREEN_ON_DARK),
        (16, 3, "round", "dot", 4, (0, 0), GREEN, YELLOW),
        (18, 3, "round", "dot", 2, (-0.5, 0), HOVERED, LIGHT),
        # The dot fills the middle, or there is nothing in it
        (28, 3, "round", "large dot", 2, (0, 0), LIGHT, GREEN),
        (14, 1, "square", "", 4, (0, 0), LIGHT, GREEN),
        # The outline has a gap, or only pieces of it are in the image
        (14, 3, "round", "large dot", 2, (0, -0.5), HOVERED, YELLOW),
        (28, 2, "round", "dot", 1, (0, 0), HOVERED, YELLOW),
        # The image is cut out right at the box, or the box is small in it
        (18, 2, "round", "", 0, (0, 0), BLUE, GREEN),
        (14, 3, "square", "tick", 0, (0, 1), GREEN, DISABLED),
        (14, 1, "round", "dot", 6, (0, 0), BLUE, GREEN_ON_DARK),
    ],
)
def test_a_box_whose_mark_looks_a_little_different_is_found(
    side, border, shape, mark, margin, move, before, after
) -> None:
    image = _choice(before, side, border, shape, mark, margin)
    shown = _choice(after, side, border, shape, mark, margin, move)

    assert len(_find(image, _shown(after, shown))) == 1


@pytest.mark.parametrize(
    ("side", "border", "shape", "mark", "other", "margin", "move", "before", "after"),
    [
        (14, 2, "square", "dash", "tick", 4, (0, 0), HOVERED, HOVERED),
        (16, 2, "square", "dash", "tick", 4, (0, 0), LIGHT, YELLOW),
        (14, 2, "square", "", "thin dash", 2, (0, 0), YELLOW, GREEN_ON_DARK),
        (14, 2, "square", "", "dash", 4, (0, 0), HOVERED, LIGHT),
        (16, 2, "round", "large dot", "", 2, (0, 0), LIGHT, GREEN),
        (18, 3, "square", "", "thin dash", 4, (0, 0), DARK, DARK),
        (28, 2, "round", "", "large dot", 2, (0, 0), LIGHT, YELLOW),
        (20, 3, "round", "", "large dot", 1, (0, 0), GREEN, BLUE),
        # The border makes up much of the middle, and the mark is one pixel beside its place
        (14, 3, "square", "tick", "dash", 4, (0, 1), GREEN_ON_DARK, GREEN),
    ],
)
def test_a_box_with_another_mark_is_not_returned(
    side, border, shape, mark, other, margin, move, before, after
) -> None:
    image = _choice(before, side, border, shape, mark, margin)
    screen = _shown(after, _choice(after, side, border, shape, other, margin, move))
    assert _score_at(screen, image, PLACE) >= THRESHOLD

    assert _find(image, screen) == []


def _shaded(pixels: np.ndarray, by: float) -> np.ndarray:
    """The image lighter at the top and darker at the bottom."""
    shade = np.linspace(by / 2, -by / 2, pixels.shape[0])[:, None, None]
    return np.clip(np.round(pixels + shade), 0, 255).astype(np.uint8)


@pytest.mark.parametrize(("width", "height"), [(120, 30), (20, 20)])
@pytest.mark.parametrize(("before", "after"), [(12, 0), (0, 12), (20, 0), (0, 20)])
def test_an_empty_field_with_a_shaded_face_is_found(width, height, before, after) -> None:
    def draw(style, by: float) -> np.ndarray:
        background, face, _, border = style
        field = _shaded(np.full((height, width, 3), face, np.uint8), by)
        cv2.rectangle(field, (0, 0), (width - 1, height - 1), border, 1)
        return cv2.copyMakeBorder(field, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=background)

    assert len(_find(draw(LIGHT, before), _shown(HOVERED, draw(HOVERED, after)))) == 1


@pytest.mark.parametrize(("before", "after"), [(24, 0), (0, 24)])
def test_a_label_on_a_shaded_face_is_found(before: float, after: float) -> None:
    image = _shaded(_with_icon(GREEN_ON_DARK, "Text"), before)
    shown = _shaded(_with_icon(BLUE, "Text"), after)

    assert len(_find(image, _shown(BLUE, shown))) == 1


def test_one_letter_in_the_middle_of_a_word_makes_it_another_word() -> None:
    def draw(style, label: str) -> np.ndarray:
        _, face, text, border = style
        big = np.zeros((8 * 24, 8 * 60), np.uint8)
        cv2.putText(big, label, (48, 144), cv2.FONT_HERSHEY_SIMPLEX, 4, 255, 8, cv2.LINE_AA)
        covered = cv2.resize(big, (60, 24), interpolation=cv2.INTER_AREA)[:, :, None] / 255
        pixels = np.round(face + covered * (np.array(text) - face)).astype(np.uint8)
        cv2.rectangle(pixels, (0, 0), (59, 23), border, 1)
        return pixels

    image, screen = draw(DISABLED, "Text"), _shown(BLUE, draw(BLUE, "Test"))
    assert _score_at(screen, image, PLACE) >= THRESHOLD

    assert _find(image, screen) == []
    assert len(_find(image, _shown(BLUE, draw(BLUE, "Text")))) == 1


# How much of each pixel the letters cover, from 0 to f: Liberation Sans, 16 px
_COVERAGE = {
    "On": """
        ..........6beed81...................
        .........af9446de3..................
        ........6f5....1dc..................
        ........db......4f4.e67eeb1.........
        .......2f6.......f8.dc824e9.........
        .......3f5.......da.dc...9c.........
        .......3f5.......da.d8...8d.........
        .......1f7.......f8.d8...8d.........
        ........cb......4f4.d8...8d.........
        ........6f6....1dc..d8...8d.........
        .........9f9446dd2..d8...8d.........
        ..........5beed81...d8...8d.........""",
    "Off": """
        ..........6beed81...2cf7.2cf7.......
        .........af9446de3..8e31.8e31.......
        ........6f5....1dc..9d...9d.........
        ........db......4f4cfff7cfff7.......
        .......2f6.......f8.9d...9d.........
        .......3f5.......da.9c...9c.........
        .......3f5.......da.9c...9c.........
        .......1f7.......f8.9c...9c.........
        ........cb......4f4.9c...9c.........
        ........6f6....1dc..9c...9c.........
        .........9f9446dd2..9c...9c.........
        ..........5beed81...9c...9c.........""",
}


def _switch(style, label: str, shift: float = 0) -> np.ndarray:
    """The label of a switch on its face, up to a pixel further to the right."""
    rows = [[int(c.replace(".", "0"), 16) for c in row] for row in _COVERAGE[label].split()]
    covered = np.pad(np.array(rows) / 15, 6)[:, 6:-6]
    covered = (1 - shift) * covered + shift * np.roll(covered, 1, axis=1)
    _, face, text, _ = style
    pixels = np.array(face) + covered[:, :, None] * (np.array(text) - np.array(face))
    return np.round(pixels).astype(np.uint8)


def _with_margin(style, pixels: np.ndarray, margin: int) -> np.ndarray:
    sides = [margin] * 4
    return cv2.copyMakeBorder(pixels, *sides, cv2.BORDER_CONSTANT, value=[int(v) for v in style[0]])


def _shown_switch(style, label: str, shift: float = 0) -> np.ndarray:
    return _shown((style[1], *style[1:]), _switch(style, label, shift))


LOOKS = [LIGHT, HOVERED, DISABLED, BLUE, GREEN, GREEN_ON_DARK, YELLOW]


@pytest.mark.parametrize(("label", "other"), [("On", "Off"), ("Off", "On")])
@pytest.mark.parametrize("after", [LIGHT, HOVERED, BLUE, GREEN_ON_DARK])
def test_on_is_not_taken_for_off_in_a_real_font(label: str, other: str, after) -> None:
    image = _switch(LIGHT, label)
    screen = _shown_switch(after, other)
    assert _score_at(screen, image, PLACE) >= THRESHOLD

    assert _find(image, screen) == []


@pytest.mark.parametrize("label", ["On", "Off"])
@pytest.mark.parametrize("after", LOOKS)
def test_a_label_in_a_real_font_is_found_in_each_look(label: str, after) -> None:
    assert len(_find(_switch(LIGHT, label), _shown_switch(after, label))) == 1


@pytest.mark.parametrize("shift", [0.25, 0.5])
def test_a_label_that_lies_part_of_a_pixel_beside_its_place_is_found(shift: float) -> None:
    assert len(_find(_switch(LIGHT, "On"), _shown_switch(HOVERED, "On", shift))) == 1


def test_a_label_is_compared_in_a_gray_image_too() -> None:
    def gray(pixels: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)

    image = gray(_switch(LIGHT, "On"))

    assert _find(image, gray(_shown_switch(BLUE, "Off"))) == []
    assert len(_find(image, gray(_shown_switch(BLUE, "On")))) == 1


@pytest.mark.parametrize(("label", "other"), [("On", "Off"), ("Off", "On")])
def test_a_label_with_soft_edges_in_a_frame_is_still_compared_as_text(label, other) -> None:
    """Between two pixels its strokes are two pixels wide, of a colour between the two."""

    def draw(style, text: str) -> np.ndarray:
        pixels = _switch(style, text, 0.5)
        height, width, _ = pixels.shape
        cv2.rectangle(pixels, (0, 0), (width - 1, height - 1), style[3], 2)
        return pixels

    image, screen = draw(DARK, label), _shown(LIGHT, draw(LIGHT, other))
    assert _score_at(screen, image, PLACE) >= THRESHOLD

    assert _find(image, screen) == []
    assert len(_find(image, _shown(LIGHT, draw(LIGHT, label)))) == 1


@pytest.mark.parametrize(
    ("before", "after"), [(DISABLED, BLUE), (GREEN, DISABLED), (GREEN_ON_DARK, DISABLED)]
)
def test_a_button_whose_icon_keeps_its_colours_is_found(before, after) -> None:
    """A folder stays yellow in every theme, so its grey values do not follow the text's."""

    def draw(style) -> np.ndarray:
        pixels = _with_icon(style, "Save")
        pixels[8:33, 9:34] = style[1]
        cv2.rectangle(pixels, (10, 10), (32, 30), (60, 190, 240), -1)
        cv2.rectangle(pixels, (10, 10), (20, 14), (20, 120, 200), -1)
        cv2.circle(pixels, (24, 22), 5, (180, 60, 40), -1)
        return pixels

    assert len(_find(draw(before), _shown(after, draw(after)))) == 1


@pytest.mark.parametrize("after", [HOVERED, YELLOW])
def test_a_button_whose_icon_has_three_tones_is_found(after) -> None:
    """A folder with a dot on it: what is dark beside it in one theme is light in the other."""

    def draw(style) -> np.ndarray:
        _, face, _, border = style
        pixels = np.full((26, 66, 3), face, np.uint8)
        pixels[1:25, 23:59] = _switch(style, "On")
        cv2.rectangle(pixels, (0, 0), (65, 25), border, 2)
        cv2.rectangle(pixels, (9, 6), (24, 20), (60, 190, 240), -1)
        cv2.rectangle(pixels, (9, 6), (16, 9), (20, 120, 200), -1)
        cv2.circle(pixels, (18, 13), 3, (180, 60, 40), -1)
        return pixels

    assert len(_find(draw(DARK), _shown(after, draw(after)))) == 1


def _tile_with(style, icon: np.ndarray) -> np.ndarray:
    """A toolbar button with a colored icon above its label."""
    _, face, _, border = style
    pixels = np.full((44, 56, 3), face, np.uint8)
    shows = icon.any(axis=2)
    pixels[5:24, 19:38][shows] = icon[shows]
    pixels[24:40, 12:44] = _switch(style, "On")[4:20, 2:34]
    cv2.rectangle(pixels, (0, 0), (55, 43), border, 2)
    return pixels


@pytest.mark.parametrize(("before", "after"), [(DARK, WHITE), (DARK, GREEN_ON_DARK)])
def test_a_tile_with_a_round_status_icon_is_found(before, after) -> None:
    """Its disc has fewer pixels than the smoothed edges of a label can have."""
    icon = np.zeros((19, 19, 3), np.uint8)
    cv2.circle(icon, (9, 9), 9, (80, 170, 60), -1)
    tick = np.array([(5, 9), (8, 12), (13, 6)])
    cv2.polylines(icon, [tick], False, (255, 255, 255), 2)
    assert len(_find(_tile_with(before, icon), _shown(after, _tile_with(after, icon)))) == 1


@pytest.mark.parametrize(
    ("before", "after"), [(LIGHT, WHITE), (HOVERED, YELLOW), (WHITE, GREEN_ON_DARK)]
)
def test_a_tile_with_a_white_page_on_it_is_found(before, after) -> None:
    """The page keeps its colors, so its grey values do not follow those of the label."""
    icon = np.zeros((19, 19, 3), np.uint8)
    cv2.rectangle(icon, (2, 0), (16, 18), (60, 60, 60), -1)
    cv2.rectangle(icon, (3, 1), (15, 17), (255, 255, 255), -1)
    for y in (6, 9, 12):
        cv2.line(icon, (5, y), (13, y), (60, 60, 60), 1)
    assert len(_find(_tile_with(before, icon), _shown(after, _tile_with(after, icon)))) == 1


@pytest.mark.parametrize("margin", [0, 4])
@pytest.mark.parametrize(
    ("color", "label", "before", "after"),
    [
        ((180, 60, 40), "Off", LIGHT, GREEN_ON_DARK),
        ((80, 170, 60), "Save", GREEN, BLUE),
        ((80, 170, 60), "Open", GREEN_ON_DARK, BLUE),
    ],
)
def test_a_button_whose_round_icon_keeps_its_colour_is_found(
    color, label, before, after, margin: int
) -> None:
    """The text of these is too thin to have a pixel of its own colour all around."""

    def draw(style) -> np.ndarray:
        pixels = _with_icon(style, label)
        pixels[8:33, 9:34] = style[1]
        cv2.circle(pixels, (21, 20), 8, color, -1)
        return _with_margin(style, pixels, margin)

    assert len(_find(draw(before), _shown(after, draw(after)))) == 1


@pytest.mark.parametrize("margin", [0, 4])
@pytest.mark.parametrize("color", [(0, 0, 0), (255, 255, 255)])
def test_a_button_whose_icon_and_text_are_black_and_white_is_found(color, margin: int) -> None:
    """Its face lies between these two, as the smoothed edges of white text on black do."""

    def draw(style) -> np.ndarray:
        _, face, text, border = style
        pixels = np.full((28, 44, 3), face, np.uint8)
        cv2.rectangle(pixels, (0, 0), (43, 27), border, 1)
        cv2.circle(pixels, (14, 14), 9, color, -1)
        cv2.putText(pixels, "2", (28, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.35, text, 1, cv2.LINE_AA)
        return _with_margin(style, pixels, margin)

    assert len(_find(draw(BLUE), _shown(HOVERED, draw(HOVERED)))) == 1


@pytest.mark.parametrize("channels", [1, 2, 4])
def test_finds_in_images_with_other_channels(channels: int) -> None:
    def convert(pixels: np.ndarray) -> np.ndarray:
        if channels == 4:
            return cv2.cvtColor(pixels, cv2.COLOR_BGR2BGRA)
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        return np.dstack([gray, np.full_like(gray, 255)][:channels])  # the second is alpha

    image = convert(_switch(LIGHT, "On"))

    assert len(_find(image, convert(_shown_switch(BLUE, "On")))) == 1
    assert _find(image, convert(_shown_switch(BLUE, "Off"))) == []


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


def _act_on(monkeypatch, image: np.ndarray, background, shown: np.ndarray):
    """Find the image with the real cascade on a screen that shows only this."""
    screen = FakeScreen([])
    screen.desktop[:] = background
    screen.draw(*PLACE, shown[:, :, ::-1])  # FakeScreen holds RGB
    monkeypatch.setattr(HALFactory, "get_screen_capture", lambda *_, **__: screen)
    pattern = Pattern.from_image(image, name="searched")

    (result,) = asyncio.run(
        RealFindImplementation().execute([pattern], FindOptions(similarity=THRESHOLD))
    )
    return [m.target.region for m in result.matches.to_list()]


def _find_action(monkeypatch, label: str):
    """Find a green Save where only a yellow button is, with the real cascade."""
    return _act_on(monkeypatch, _button(GREEN, "Save"), YELLOW[0], _button(YELLOW, label))


def test_a_find_action_does_not_act_on_another_button(monkeypatch) -> None:
    assert _find_action(monkeypatch, "Print") == []


def test_a_find_action_acts_on_the_searched_button(monkeypatch) -> None:
    (region,) = _find_action(monkeypatch, "Save")

    assert abs(region.x - PLACE[0]) <= 1 and abs(region.y - PLACE[1]) <= 1


@pytest.mark.parametrize("shown_ticked", [False, True])
def test_a_find_action_does_not_act_on_a_box_in_another_state(
    monkeypatch, shown_ticked: bool
) -> None:
    ticked = _choice(LIGHT, 24, 2, "square", "tick")
    shown = _choice(GREEN_ON_DARK, 24, 2, "square", "tick" if shown_ticked else "")

    assert len(_act_on(monkeypatch, ticked, GREEN_ON_DARK[0], shown)) == shown_ticked


@pytest.mark.parametrize("label", ["On", "Off"])
def test_a_find_action_does_not_act_on_a_switch_in_another_state(monkeypatch, label: str) -> None:
    shown = _switch(GREEN_ON_DARK, label)

    found = _act_on(monkeypatch, _switch(LIGHT, "On"), GREEN_ON_DARK[1], shown)

    assert len(found) == (label == "On")


@pytest.mark.parametrize(
    ("image", "background", "shown"),
    [
        (
            _choice(LIGHT, 24, 2, "square", "tick"),
            GREEN_ON_DARK[0],
            _choice(GREEN_ON_DARK, 24, 2, "square", ""),
        ),
        (_switch(LIGHT, "On"), GREEN_ON_DARK[1], _switch(GREEN_ON_DARK, "Off")),
    ],
)
def test_only_the_edge_search_can_take_these_for_each_other(
    monkeypatch, image, background, shown
) -> None:
    """So the find actions above fail if it does."""
    screen = _shown((background, *GREEN_ON_DARK[1:]), shown)
    assert _score_at(screen, image, PLACE) >= THRESHOLD
    edge_searches = []
    monkeypatch.setattr(
        EdgeTemplateMatchBackend, "find", lambda *args: edge_searches.append(args) or []
    )

    assert _act_on(monkeypatch, image, background, shown) == []
    assert len(edge_searches) == 1  # The cascade gets here only if nothing was found before
