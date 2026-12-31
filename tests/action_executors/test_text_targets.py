"""FIND, VANISH and mouse actions locate text on the screen.

The capture and the OCR packages are fakes; no screen is read and no engine runs.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import sys
import threading
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from qontinui.action_executors.mouse import MouseActionExecutor
from qontinui.action_executors.text_search import locate_state_strings
from qontinui.actions.basic.find.implementations.find_text import OCRResult
from qontinui.actions.data_operations import VariableContext
from qontinui.config import Action, StateStringTarget, get_typed_config
from qontinui.config.framework_settings import FrameworkSettings
from qontinui.exceptions import ActionExecutionError
from qontinui.find.screenshot.pure_actions_provider import PureActionsScreenshotProvider
from qontinui.json_executor.config_parser import ConfigParser
from qontinui.mock import mock_state_management
from qontinui.mock.mock_state_management import MockStateManagement
from qontinui.model.element import Region

from .test_mouse_targets import HERE, LAST, PRIMARY, Rig, desktop, rig, state_model

__all__ = ["desktop", "rig", "state_model"]

TEXT_SEARCH = "qontinui.action_executors.text_search"
# Height and width of every captured frame. A capture of all monitors shows the
# top left of the desktop fixture, with a strip of monitor 1 from x = 1920
FRAME = (1000, 2500)
ORIGINS = {None: (-1920, 0), 0: (-1920, 700), 1: (0, 0)}  # of the desktop fixture
# The monitors of the desktop fixture. Above the left one there is none
AREAS = {0: (-1920, 700, 1920, 1080), 1: (0, 0, 3840, 2160)}


@functools.cache
def position_frame() -> np.ndarray:
    """A BGR frame whose pixels tell their own position, so a crop does too."""
    y, x = np.indices(FRAME)
    return np.dstack([x % 256, y % 256, x // 256 * 16 + y // 256]).astype(np.uint8)


class TesseractNotFoundError(EnvironmentError):
    """As pytesseract raises it when the tesseract program is missing."""


class Screen:
    """What is written on each monitor, and the OCR packages that read it."""

    def __init__(self) -> None:
        self.frame = position_frame()
        self.scaled = False
        self.cut_lengthwise: str | None = None  # what a part of the height reads as
        self.lines: dict[int | None, list[tuple[Any, ...]]] = {}
        self.captured: list[int | None] = []
        self.capture_error: str | None = None
        self.ocr_error: str | None = None
        self.loaded: list[tuple[str, str]] = []  # engine and language
        self.options: list[Any] = []  # character lists or Tesseract configuration
        self.images: list[np.ndarray] = []
        self.threads: list[threading.Thread] = []

    def write(
        self,
        text: str,
        x: int,
        y: int,
        *,
        width: int | None = None,
        monitor: int | None = None,
        confidence: float = 0.9,
    ) -> None:
        """Write a line, 10 pixels per character unless a width is given."""
        line = (text, x, y, width or 10 * len(text), 20, confidence)
        self.lines.setdefault(monitor, []).append(line)

    # The capture

    def capture(self, monitor: int | None = None) -> np.ndarray:
        if self.capture_error:
            raise RuntimeError(self.capture_error)
        self.captured.append(monitor)
        return self.frame

    def frame_origin(self, monitor: int | None = None) -> tuple[int, int]:
        return ORIGINS[monitor]

    def monitor_area(self, monitor: int) -> Region:
        if monitor not in AREAS:
            raise ValueError(f"the rig has no monitor {monitor}")
        return Region(*AREAS[monitor])

    # The OCR packages

    def read(self, image: np.ndarray, *, rgb: bool = False) -> list[tuple[Any, ...]]:
        """The lines in the image, in its own coordinates.

        An edge of the image cuts a line off: the letters outside it are missing.
        A line cut lengthwise is read in full unless cut_lengthwise is set.
        """
        self.images.append(image)
        self.threads.append(threading.current_thread())
        if self.ocr_error:
            raise RuntimeError(self.ocr_error)
        height, width = image.shape[:2]
        left = top = 0
        scale = 1.0
        if not self.scaled and (height, width) != FRAME:
            b, g, r = (int(v) for v in (image[0, 0, ::-1] if rgb else image[0, 0]))
            left, top = b + r // 16 * 256, g + r % 16 * 256
        else:
            scale = width / FRAME[1]
        right, bottom = left + width / scale, top + height / scale
        lines = []
        for text, x, y, w, h, confidence in self.lines.get(self.captured[-1], []):
            letter = w / len(text)
            inside = [
                i
                for i in range(len(text))
                if left <= x + i * letter and x + (i + 1) * letter <= right
                if text[i] != " "
            ]
            upper, lower = max(y, top), min(y + h, bottom)
            if not inside or upper >= lower:
                continue
            first, end = inside[0], inside[-1] + 1
            seen = text[first:end]
            if lower - upper < h:
                seen = self.cut_lengthwise or seen
            box = (
                x + first * letter - left,
                upper - top,
                (end - first) * letter,
                lower - upper,
            )
            lines.append((seen, *(v * scale for v in box), confidence))
        return lines

    def easyocr(self) -> SimpleNamespace:
        screen = self

        class Reader:
            def __init__(self, languages: list[str], verbose: bool) -> None:
                if not set(languages) <= {"en", "fr", "ar"}:
                    raise ValueError(f"{languages} is not supported")
                screen.loaded.extend(("easyocr", language) for language in languages)
                self.model_lang = "arabic" if "ar" in languages else "english"

            def readtext(self, image: Any, allowlist: Any, blocklist: Any) -> Any:
                assert self.model_lang != "arabic", "would lose the places"
                screen.options.append((allowlist, blocklist))
                return [
                    ([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], text, c)
                    for text, x, y, w, h, c in screen.read(image)
                ]

        return SimpleNamespace(Reader=Reader)

    def paddleocr(self) -> SimpleNamespace:
        screen = self

        class PaddleOCR:
            def __init__(self, lang: str, **_options: Any) -> None:
                screen.loaded.append(("paddleocr", lang))

            def predict(self, image: Any) -> Any:
                lines = screen.read(image)
                return [
                    {
                        "rec_texts": [line[0] for line in lines],
                        "rec_scores": [line[5] for line in lines],
                        "rec_polys": [
                            [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
                            for _, x, y, w, h, _ in lines
                        ],
                    }
                ]

        return SimpleNamespace(PaddleOCR=PaddleOCR)

    def pytesseract(self) -> SimpleNamespace:
        def image_to_data(image: Any, lang: str, config: str, output_type: str) -> Any:
            self.loaded.append(("tesseract", lang))
            self.options.append(config)
            rows = []
            for number, (text, x, y, _w, h, c) in enumerate(self.read(image, rgb=True)):
                # The spaces are wider than the letters, so that an estimate from
                # the characters differs from the word boxes
                left = x
                for word in text.split():
                    rows.append(
                        (word, c * 100, left, y, 10 * len(word), h, 1, 1, number)
                    )
                    left += 10 * len(word) + 50
            names = "text conf left top width height block_num par_num line_num"
            return {
                name: [int(row[i]) if 0 < i else row[i] for row in rows]
                for i, name in enumerate(names.split())
            }

        return SimpleNamespace(
            image_to_data=image_to_data,
            Output=SimpleNamespace(DICT="dict"),
            TesseractNotFoundError=TesseractNotFoundError,
        )


def forget_engines() -> None:
    """Drop the loaded engines, which would keep the fakes of another test."""
    module = sys.modules.get(TEXT_SEARCH)
    for value in list(vars(module).values()) if module else []:
        if hasattr(value, "cache_clear"):
            value.cache_clear()


@pytest.fixture(autouse=True)
def screen(monkeypatch: pytest.MonkeyPatch) -> Iterator[Screen]:
    screen = Screen()
    provider: dict[str, Any] = {
        "__init__": lambda self: None,
        "capture": lambda self, monitor=None: screen.capture(monitor),
        "frame_origin": lambda self, monitor=None: screen.frame_origin(monitor),
        "monitor_area": lambda self, monitor: screen.monitor_area(monitor),
    }
    for name, method in provider.items():
        monkeypatch.setattr(PureActionsScreenshotProvider, name, method)
    for package in ("easyocr", "paddleocr", "pytesseract"):
        monkeypatch.setitem(sys.modules, package, getattr(screen, package)())
    forget_engines()
    yield screen
    forget_engines()


@pytest.fixture
def failures(rig: Rig) -> list[str]:
    """What the failed actions reported."""
    failures: list[str] = []
    rig.context.emit_action_event = lambda _type, _id, ok, data: (
        None if ok else failures.append(str(data))
    )
    return failures


def text(wanted: str, *, regions: Any = None, **options: Any) -> dict[str, Any]:
    target: dict[str, Any] = {"type": "text", "text": wanted}
    if options:
        target["textOptions"] = options
    if regions:
        names = ("x", "y", "width", "height")
        target["searchOptions"] = {
            "searchRegions": [dict(zip(names, r, strict=True)) for r in regions]
        }
    return target


def found(rig: Rig, target: dict[str, Any]) -> list[tuple[str, int, int]]:
    """What a FIND found: the recognised text and its centre in the frame."""
    if not rig.run("FIND", target=target):
        return []
    return [
        (match.match_object.ocr_text, match.x, match.y)
        for match in rig.context.last_action_result.matches
    ]


def why_not(rig: Rig, target: dict[str, Any]) -> str:
    """Why a click on the target failed."""
    with pytest.raises(ActionExecutionError) as error:
        rig.run("CLICK", target=target)
    assert rig.mouse.log == []
    return str(error.value)


def click(rig: Rig, target: dict[str, Any]) -> bool:
    action = Action(id="a1", type="CLICK", config={"target": target})
    executor = MouseActionExecutor(rig.context)
    return asyncio.run(executor.execute(action, get_typed_config(action)))


# Variables


def set_variables(rig: Rig, **values: Any) -> VariableContext:
    rig.context.variable_context = VariableContext()
    for name, value in values.items():
        rig.context.variable_context.set(name, value)
    return rig.context.variable_context


def test_click_lands_on_the_value_of_a_variable(rig: Rig, screen: Screen):
    set_variables(rig, name="Save", kind=2)
    screen.write("${name} ${kind}", 100, 200)
    screen.write("Save 2", 300, 400)
    assert click(rig, text("${name} ${kind}")) is True
    assert rig.mouse.moves == [(330 - 1920, 410)]


def test_the_value_of_a_variable_is_read_at_every_search(rig: Rig, screen: Screen):
    variables = set_variables(rig, name="Save")
    screen.write("Save", 300, 400)
    screen.write("Quit", 500, 400)
    assert found(rig, text("${name}")) == [("Save", 320, 410)]
    variables.set("name", "Quit")
    assert found(rig, text("${name}")) == [("Quit", 520, 410)]


def test_a_value_in_a_regex_stands_for_itself(rig: Rig, screen: Screen):
    set_variables(rig, price="1.5")
    screen.write("125 EUR", 100, 100)
    screen.write("1.5 EUR", 100, 200)
    assert found(rig, text(r"${price} \w+", matchType="REGEX")) == [
        ("1.5 EUR", 135, 210)
    ]


@pytest.mark.parametrize("known", [None, {}, {"name": None}], ids=str)
def test_a_variable_without_a_value_is_not_a_missing_text(
    rig: Rig, screen: Screen, failures: list[str], known: dict[str, Any] | None
):
    if known is not None:
        set_variables(rig, **known)
    target = text("Hello ${name}")
    assert rig.run("VANISH", target=target, maxWaitTime=1) is False
    assert "variables without a value: 'name'" in failures[0]
    assert "'name'" in why_not(rig, target)
    assert screen.captured == []


def test_type_enters_the_value_of_a_variable(
    rig: Rig, caplog: pytest.LogCaptureFixture
):
    set_variables(rig, name="${other}", other="x", nothing=None)
    assert rig.run("TYPE", text="${name} ${nothing} ${missing}") is True
    assert rig.typed == ["${other} ${nothing} ${missing}"]
    assert "'missing' not found" in caplog.text


# Where the actions act


def test_click_lands_on_the_text(rig: Rig, screen: Screen):
    screen.write("Save as", 300, 400)
    assert click(rig, text("save as")) is True
    assert rig.mouse.moves == [(335 - 1920, 410)]
    assert ("down", HERE) in rig.mouse.log


@pytest.mark.parametrize(
    "monitor, point", [(0, (335 - 1920, 410 + 700)), (1, (335, 410))]
)
def test_the_context_s_monitor_is_searched(
    rig: Rig, screen: Screen, monitor: int, point: tuple[int, int]
):
    rig.context.monitor_index = monitor
    screen.write("Save as", 300, 400, monitor=monitor)
    screen.write("Save as", 900, 900)
    assert rig.run("CLICK", target=text("Save as")) is True
    assert screen.captured == [monitor]
    assert rig.mouse.moves == [point]


def test_find_then_click_last_find_result(rig: Rig, screen: Screen):
    rig.context.monitor_index = 0
    screen.write("Save as", 300, 400, monitor=0)
    assert rig.run("FIND", target=text("Save as")) is True
    assert rig.run("CLICK", target=LAST) is True
    assert rig.mouse.moves == [(335 - 1920, 1110)]


@pytest.mark.parametrize(
    "action_type, config",
    [
        ("DOUBLE_CLICK", {}),
        ("RIGHT_CLICK", {}),
        ("MOUSE_MOVE", {}),
        ("MOUSE_DOWN", {}),
        ("SCROLL", {"direction": "up"}),
        ("HIGHLIGHT", {}),
        ("TYPE", {"text": "hi"}),
        ("DRAG", {"destination": {"x": 1, "y": 2}}),
    ],
)
def test_every_action_reaches_the_text_or_does_nothing(
    rig: Rig, screen: Screen, action_type: str, config: dict[str, Any]
):
    name = {"TYPE": "clickTarget", "DRAG": "source"}.get(action_type, "target")
    config = config | {name: text("OK")}

    assert rig.fails(action_type, **config)
    assert (rig.mouse.log, rig.highlights, rig.typed) == ([], [], [])

    screen.write("OK", 300, 400)
    assert rig.run(action_type, **config) is True
    point = (310 - 1920, 410)
    acted = [e[1] if e[0] in ("down", "up") else e[1:] for e in rig.mouse.log]
    assert (rig.highlights + [place for place in acted if place != HERE])[0] == point


@pytest.mark.parametrize("engine", ["EASYOCR", "PADDLEOCR", "TESSERACT"])
def test_two_matches_in_one_line_are_two_places(rig: Rig, screen: Screen, engine: str):
    screen.write("Yes No Yes", 100, 200)
    places = found(rig, text("yes", ocrEngine=engine))
    # Tesseract says where the words are; the others only where the line is
    second = 100 + 30 + 50 + 20 + 50 + 15 if engine == "TESSERACT" else 185
    assert places == [("Yes", 115, 210), ("Yes", second, 210)]


def test_a_match_over_two_words_covers_both(rig: Rig, screen: Screen):
    screen.write("A Sign in B", 100, 200)
    assert rig.run("FIND", target=text("sign in", ocrEngine="TESSERACT")) is True
    [match] = rig.context.last_action_result.matches
    region = match.region
    assert (region.x, region.y, region.width, region.height) == (160, 200, 110, 20)


def test_a_match_of_only_a_space(rig: Rig, screen: Screen):
    screen.write("A B", 100, 200)
    target = text(r"\s", matchType="REGEX", ocrEngine="TESSERACT")
    # The words end at 110 and start at 160
    assert found(rig, target) == [(" ", 134, 210)]


def test_a_match_after_changed_characters(rig: Rig, screen: Screen):
    # The ligature is one character wide, and the spaces are on the screen
    screen.write("\ufb01le  S a v e", 100, 200)
    expected = [("S a v e", 100 + 50 + 35, 210)]
    assert found(rig, text("save", ignoreWhitespace=True)) == expected
    assert found(rig, text("s a v e")) == expected
    assert found(rig, text("file")) == [("\ufb01le", 115, 210)]


def test_a_right_to_left_line_starts_on_the_right(rig: Rig, screen: Screen):
    screen.write("\u05d0\u05d1 \u05d2\u05d3\u05d4", 100, 200)
    assert found(rig, text("\u05d0\u05d1")) == [("\u05d0\u05d1", 150, 210)]


@pytest.mark.parametrize(
    "line, wanted, start, end",
    [
        # Drawn as: DGB Save BA, where the capitals stand for the Hebrew letters
        ("\u05d0\u05d1 Save \u05d2\u05d3\u05d4", "Save", 4, 8),
        ("\u05d0\u05d1 Save \u05d2\u05d3\u05d4", "\u05d0\u05d1", 9, 11),
        ("\u05d0\u05d1 Save \u05d2\u05d3\u05d4", "\u05d2\u05d3\u05d4", 0, 3),
        # Save DGB BA
        ("Save \u05d0\u05d1 \u05d2\u05d3\u05d4", "\u05d0\u05d1", 9, 11),
        ("Save \u05d0\u05d1 \u05d2\u05d3\u05d4", "Save", 0, 4),
        # The two words are apart; the longer one is meant
        ("Save \u05d0\u05d1 \u05d2\u05d3\u05d4", "Save \u05d0\u05d1", 0, 5),
        # Numbers run left to right: 1.5 BA, and % 50 with Arabic letters
        ("\u05d0\u05d1 1.5", "1.5", 0, 3),
        ("\u05d0\u05d1 1.5", "1", 0, 1),
        ("\u05d0 50% x", "50%", 2, 5),
        ("\u062d 50% x", "50", 3, 5),
        # Save (BA) DGB: the brackets keep the words in the order of the line
        ("Save (\u05d0\u05d1) \u05d2\u05d3\u05d4", "\u05d0\u05d1", 6, 8),
        # Arabic digits, and a vowel mark that is drawn with its letter
        ("\u062d \u0661\u0662:\u0663\u0660", "\u0661\u0662", 0, 2),
        ("\u062d\u064e\u062f x", "\u062d\u064e", 3, 5),
    ],
)
def test_places_in_a_line_that_mixes_directions(
    rig: Rig, screen: Screen, line: str, wanted: str, start: int, end: int
):
    screen.write(line, 100, 200)
    assert click(rig, text(wanted)) is True
    assert rig.mouse.moves == [(100 + 5 * (start + end) - 1920, 210)]


@pytest.mark.parametrize(
    "drawn, start, end",
    [("PDF \u062f\u062c\u062b", 0, 3), ("\u062f\u062c\u062b PDF", 4, 7)],
)
def test_easyocr_tells_on_which_side_of_arabic_a_word_is(
    rig: Rig, screen: Screen, drawn: str, start: int, end: int
):
    # The model reads from left to right; both lines have the same text
    screen.write(drawn, 100, 200)
    assert click(rig, text("PDF", language="ar")) is True
    assert rig.mouse.moves == [(100 + 5 * (start + end) - 1920, 210)]
    arabic = 7 - end, 7 - start  # The other word
    assert click(rig, text("\u062b\u062c\u062f", language="ar")) is True
    assert rig.mouse.moves[1:] == [(100 + 5 * sum(arabic) - 1920, 210)]


def test_paddleocr_gives_an_arabic_line_in_reading_order(
    rig: Rig, screen: Screen, monkeypatch: pytest.MonkeyPatch
):
    # What paddleocr 3.5.0 with arabic_PP-OCRv5_mobile_rec read from a line that is
    # drawn, from left to right, as: now, Report, file, open (in Arabic but Report)
    line = "\u0627\u0641\u062a\u062d \u0645\u0644\u0641 Report \u0627\u0644\u0622\u0646"
    page = {
        "rec_texts": [line],
        "rec_scores": [0.9856],
        "rec_polys": [[[40, 37], [495, 43], [494, 103], [39, 97]]],
    }
    paddleocr = SimpleNamespace(
        PaddleOCR=lambda **_: SimpleNamespace(predict=lambda _image: [page])
    )
    monkeypatch.setitem(sys.modules, "paddleocr", paddleocr)

    def where(wanted: str) -> int:
        [(_, x, _y)] = found(rig, text(wanted, ocrEngine="PADDLEOCR", language="ar"))
        return x

    opened, file, report, now = (where(word) for word in line.split())
    assert now < report < file < opened
    # Report covers characters 5 to 11 of the 20 that are drawn
    assert report == pytest.approx(39 + 456 * 8 / 20, abs=2)


def test_a_match_does_not_cover_a_word_that_is_drawn_inside_it():
    from qontinui.action_executors.text_search import _region_of

    # Drawn as: Save ED CBA, and the wanted words are "Save ABC"
    words = [
        ("Save", Region(0, 0, 40, 20)),
        ("\u05d0\u05d1\u05d2", Region(80, 0, 30, 20)),
        ("\u05d3\u05d4", Region(50, 0, 20, 20)),
    ]
    line = OCRResult(" ".join(w for w, _ in words), 0.9, Region(0, 0, 110, 20), words)
    assert _region_of(line, 0, 8) == Region(0, 0, 40, 20)
    assert _region_of(line, 5, 11) == Region(50, 0, 60, 20)


def test_matches_are_ordered_by_score_then_place(rig: Rig, screen: Screen):
    # The confidence of the OCR changes between runs, so it does not count
    screen.write("Save as", 500, 600, confidence=0.99)
    screen.write("Save as", 700, 300, confidence=0.6)
    screen.write("Save as", 200, 300, confidence=0.7)
    screen.write("Sove as", 100, 100, confidence=1.0)
    assert found(rig, text("Save as", matchType="FUZZY")) == [
        ("Save as", 235, 310),
        ("Save as", 735, 310),
        ("Save as", 535, 610),
        ("Sove as", 135, 110),
    ]


# VANISH


def test_vanish_waits_for_the_text_to_go(rig: Rig, screen: Screen):
    screen.write("Loading", 300, 400)
    assert rig.run("VANISH", target=text("Loading"), maxWaitTime=1) is False
    screen.lines.clear()
    assert rig.run("VANISH", target=text("Loading"), maxWaitTime=1) is True


@pytest.mark.parametrize(
    "break_it, reason",
    [
        (lambda s, m: setattr(s, "ocr_error", "out of memory"), "out of memory"),
        (lambda s, m: setattr(s, "capture_error", "no display"), "no display"),
        (lambda s, m: m.setitem(sys.modules, "easyocr", None), "pip install"),
    ],
    ids=["ocr", "capture", "package"],
)
def test_a_search_that_failed_is_not_a_missing_text(
    rig: Rig,
    screen: Screen,
    failures: list[str],
    monkeypatch: pytest.MonkeyPatch,
    break_it: Callable[..., None],
    reason: str,
):
    break_it(screen, monkeypatch)
    assert rig.run("VANISH", target=text("OK"), maxWaitTime=1) is False
    assert rig.run("FIND", target=text("OK")) is False
    failures.append(why_not(rig, text("OK")))
    assert len(failures) >= 3
    for failure in failures:
        assert "Could not tell whether the text 'OK' is on screen" in failure
        assert reason in failure


# The options


@pytest.mark.parametrize(
    "options, engine",
    [
        ({}, ("easyocr", "en")),
        ({"language": "fr"}, ("easyocr", "fr")),
        ({"ocrEngine": "TESSERACT"}, ("tesseract", "eng")),
        ({"ocrEngine": "TESSERACT", "language": "fra"}, ("tesseract", "fra")),
        ({"ocrEngine": "PADDLEOCR"}, ("paddleocr", "en")),
        ({"ocrEngine": "PADDLEOCR", "language": "ch"}, ("paddleocr", "ch")),
    ],
)
def test_the_engine_and_language(
    rig: Rig, screen: Screen, options: dict[str, Any], engine: tuple[str, str]
):
    screen.write("OK", 300, 400)
    assert found(rig, text("OK", **options)) == [("OK", 310, 410)]
    assert screen.loaded == [engine]


def test_a_language_the_engine_rejects(rig: Rig):
    reason = why_not(rig, text("OK", language="eng"))
    assert "EasyOCR failed with language 'eng'" in reason


@pytest.mark.parametrize(
    "options, passed",
    [
        ({}, (None, None)),
        ({"whitelistChars": "OK"}, ("OK", None)),
        ({"blacklistChars": "0"}, (None, "0")),
        ({"whitelistChars": "OK0", "blacklistChars": "0"}, ("OK", None)),
        ({"ocrEngine": "TESSERACT"}, "--psm 3 --oem 3"),
        (
            {"ocrEngine": "TESSERACT", "psmMode": 11, "oemMode": 1},
            "--psm 11 --oem 1",
        ),
        (
            {"ocrEngine": "TESSERACT", "whitelistChars": "OK"},
            "--psm 3 --oem 3 -c tessedit_char_whitelist=OK",
        ),
        (
            {"ocrEngine": "TESSERACT", "blacklistChars": "0"},
            "--psm 3 --oem 3 -c tessedit_char_blacklist=0",
        ),
    ],
)
def test_the_options_of_the_engine(
    rig: Rig, screen: Screen, options: dict[str, Any], passed: Any
):
    found(rig, text("OK", **options))
    assert screen.options == [passed]


@pytest.mark.parametrize("match_type", [None, "CONTAINS"])
def test_a_part_of_a_line_matches(rig: Rig, screen: Screen, match_type: str | None):
    screen.write("Accept Decline", 100, 200)
    options = {"matchType": match_type} if match_type else {}
    assert found(rig, text("decline", **options)) == [("Decline", 205, 210)]


@pytest.mark.parametrize(
    "wanted, options, places",
    [
        ("save", {"matchType": "EXACT"}, ["SAVE"]),
        ("save", {"matchType": "STARTS_WITH"}, ["Save", "SAVE"]),
        ("save", {"matchType": "ENDS_WITH"}, ["save", "SAVE"]),
        ("Save", {"caseSensitive": True}, ["Save"]),
        (r"s\w+e a\w", {"matchType": "REGEX"}, ["Save as"]),
        (r"S\w+", {"matchType": "REGEX", "caseSensitive": True}, ["Save", "SAVE"]),
        (r"x*", {"matchType": "FUZZY", "fuzzyThreshold": 1}, []),
        ("Sove as", {"matchType": "FUZZY"}, ["Save as"]),
        ("Sove as", {"matchType": "FUZZY", "fuzzyThreshold": 0.9}, []),
        ("Sove as", {"matchType": "FUZZY", "editDistance": 0}, []),
        ("Sove as", {"matchType": "FUZZY", "editDistance": 1}, ["Save as"]),
        ("Saveas", {}, []),
        ("Saveas", {"ignoreWhitespace": True}, ["Save as"]),
        ("\uff33ave as", {}, ["Save as"]),
        ("\uff33ave as", {"normalizeUnicode": False}, []),
        ("Save\uff0ba", {"matchType": "REGEX"}, []),
    ],
)
def test_how_the_text_is_matched(
    rig: Rig, screen: Screen, wanted: str, options: dict[str, Any], places: list[str]
):
    screen.write("Save as", 100, 100)
    screen.write("Do save", 100, 200)
    screen.write("SAVE", 100, 300)
    assert [place for place, _, _ in found(rig, text(wanted, **options))] == places


def test_the_confidence_filters(rig: Rig, screen: Screen):
    screen.write("OK", 100, 100, confidence=0.4)
    screen.write("OK", 100, 200, confidence=0.6)
    assert found(rig, text("OK")) == [("OK", 110, 210)]
    assert len(found(rig, text("OK", confidenceThreshold=0.3))) == 2
    assert found(rig, text("OK", confidenceThreshold=0.7)) == []


@pytest.mark.parametrize("scale", [0.5, 2.0])
@pytest.mark.parametrize("engine", ["EASYOCR", "TESSERACT"])
def test_scaling_does_not_move_the_match(
    rig: Rig, screen: Screen, scale: float, engine: str
):
    screen.scaled = True
    screen.write("Save as", 300, 400)
    target = text("save", scaleFactor=scale, ocrEngine=engine)
    [(_, x, y)] = found(rig, target)
    assert screen.images[-1].shape[:2] == (FRAME[0] * scale, FRAME[1] * scale)
    # The fake words of Tesseract are 10 pixels per letter in the scaled image
    assert (x, y) == (320 if engine == "EASYOCR" else 300 + 20 / scale, 410)


@pytest.mark.parametrize(
    "steps, dimensions, values",
    [
        (["NONE"], 3, None),
        (["GRAYSCALE"], 2, None),
        (["BINARIZE"], 2, [0, 255]),
        (["GRAYSCALE", "DENOISE", "ENHANCE"], 2, None),
    ],
)
def test_preprocessing(
    rig: Rig, screen: Screen, steps: list[str], dimensions: int, values: Any
):
    screen.write("OK", 300, 400)
    for engine in ("EASYOCR", "TESSERACT"):
        target = text("OK", preprocessing=steps, ocrEngine=engine)
        assert found(rig, target) == [("OK", 310, 410)]
        image = screen.images[-1]
        assert image.ndim == dimensions
        assert values is None or np.unique(image).tolist() == values


def test_character_lists_share_the_loaded_model(rig: Rig, screen: Screen):
    for characters in ("OK", "0123"):
        found(rig, text("OK", whitelistChars=characters))
    assert len(screen.options) == 2
    assert screen.loaded == [("easyocr", "en")]


def test_a_search_region_needs_an_area(rig: Rig, screen: Screen):
    for region in ((10, 20, 0, 30), (10, 20, 30, 0)):
        assert "has no area" in why_not(rig, text("OK", regions=[region]))
    assert screen.captured == []


def test_tesseract_reads_rgb_and_the_others_bgr(rig: Rig, screen: Screen):
    for engine in ("EASYOCR", "PADDLEOCR", "TESSERACT"):
        found(rig, text("OK", ocrEngine=engine))
    easyocr, paddleocr, tesseract = screen.images
    assert np.array_equal(easyocr, screen.frame)
    assert np.array_equal(paddleocr, screen.frame)
    assert np.array_equal(tesseract, screen.frame[..., ::-1])


@pytest.mark.parametrize(
    "wanted, options, reason",
    [
        ("OK", {"ocrEngine": "NATIVE"}, "NATIVE is not implemented"),
        ("OK", {"ocrEngine": "PADDLEOCR", "whitelistChars": "a"}, "PADDLEOCR takes no"),
        ("OK", {"ocrEngine": "PADDLEOCR", "blacklistChars": "a"}, "PADDLEOCR takes no"),
        ("OK", {"whitelistChars": "a", "blacklistChars": "ab"}, "forbids every"),
        ("(", {"matchType": "REGEX"}, "Invalid regular expression"),
        ("a*", {"matchType": "REGEX"}, "empty text"),
        ("a", {"matchType": "REGEX", "ignoreWhitespace": True}, "ignore_whitespace"),
        ("OK", {"fuzzyThreshold": 1.1, "matchType": "FUZZY"}, "must be from 0 to 1"),
        ("OK", {"fuzzyThreshold": -0.1, "matchType": "FUZZY"}, "must be from 0 to 1"),
        ("OK", {"editDistance": -1, "matchType": "FUZZY"}, "must not be negative"),
        ("OK", {"editDistance": 1}, "edit_distance is for"),
        ("OK", {"fuzzyThreshold": 0.8, "matchType": "EXACT"}, "fuzzy_threshold is for"),
        ("OK", {"preprocessing": ["DESKEW"]}, "DESKEW"),
        ("OK", {"preprocessing": ["SHARPEN"]}, "SHARPEN"),
        ("OK", {"scaleFactor": 0}, "scale_factor"),
        ("OK", {"psmMode": 6}, "psm_mode"),
        ("OK", {"oemMode": 1, "ocrEngine": "PADDLEOCR"}, "oem_mode"),
        ("OK", {"psmMode": 0, "ocrEngine": "TESSERACT"}, "recognises no text"),
        ("OK", {"psmMode": 2, "ocrEngine": "TESSERACT"}, "recognises no text"),
        ("OK", {"confidenceThreshold": 50}, "confidence_threshold"),
        ("", {}, "empty"),
        (" ", {"ignoreWhitespace": True}, "empty"),
    ],
)
@pytest.mark.parametrize("mock", [False, True])
def test_a_target_that_cannot_be_searched_for(
    rig: Rig,
    screen: Screen,
    monkeypatch: pytest.MonkeyPatch,
    wanted: str,
    options: dict[str, Any],
    reason: str,
    mock: bool,
):
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", mock)
    target = text(wanted, **options)
    assert reason in why_not(rig, target)
    assert rig.run("VANISH", target=target, maxWaitTime=1) is False
    assert screen.captured == []


@pytest.mark.parametrize("options", [{}, {"ocrEngine": "PADDLEOCR"}])
def test_options_with_the_default_value_are_accepted(
    rig: Rig, screen: Screen, options: dict[str, Any]
):
    screen.write("OK", 300, 400)
    defaults = {"psmMode": 3, "oemMode": 3, "whitelistChars": "", "blacklistChars": ""}
    assert found(rig, text("OK", **defaults, **options)) == [("OK", 310, 410)]


# The search regions


@pytest.mark.parametrize("engine", ["EASYOCR", "TESSERACT"])
def test_a_search_region_of_a_monitor(rig: Rig, screen: Screen, engine: str):
    rig.context.monitor_index = 0
    screen.write("OK", 100, 100, monitor=0)
    screen.write("OK", 700, 600, monitor=0)
    target = text("OK", regions=[(600, 500, 400, 300)], ocrEngine=engine)
    assert rig.run("CLICK", target=target) is True
    assert screen.images[0].shape == (300, 400, 3)
    assert rig.mouse.moves == [(710 - 1920, 610 + 700)]


def test_a_search_region_without_a_monitor_is_absolute(rig: Rig, screen: Screen):
    screen.write("OK", 100, 100)
    screen.write("OK", 700, 600)
    target = text("OK", regions=[(600 - 1920, 500, 400, 300)])
    assert found(rig, target) == [("OK", 710, 610)]


def test_a_match_in_two_search_regions_counts_once(rig: Rig, screen: Screen):
    screen.write("Save as", 500, 400)
    screen.write("Save as", 100, 400)
    rig.context.monitor_index = 1
    screen.lines[1] = screen.lines[None]
    target = text("Save", regions=[(400, 300, 400, 300), (0, 300, 700, 300)])
    assert found(rig, target) == [("Save", 120, 410), ("Save", 520, 410)]


@pytest.mark.parametrize("match_type", ["EXACT", "STARTS_WITH"])
def test_a_line_that_a_search_region_cuts_off_is_not_matched(
    rig: Rig, screen: Screen, match_type: str
):
    rig.context.monitor_index = 1
    screen.write("Unsaved Save", 340, 400, monitor=1)
    regions = [(420, 300, 400, 300), (0, 300, 700, 300)]
    assert found(rig, text("Save", regions=regions, matchType=match_type)) == []


@pytest.mark.parametrize("wanted", ["Unsaved", "d Save"])
def test_two_search_regions_that_cut_different_ends_are_both_read(
    rig: Rig, screen: Screen, wanted: str
):
    rig.context.monitor_index = 1
    screen.write("Unsaved Save", 340, 400, monitor=1)
    regions = [(0, 300, 410, 300), (400, 300, 400, 300)]
    target = text(wanted, regions=regions, matchType="EXACT")
    assert [match[0] for match in found(rig, target)] == [wanted]


def test_a_search_region_off_the_screen_fails(rig: Rig):
    reason = why_not(rig, text("OK", regions=[(9000, 0, 10, 10)]))
    assert "does not overlap the captured screen" in reason


def test_search_options_without_effect_are_named(
    rig: Rig, screen: Screen, caplog: pytest.LogCaptureFixture
):
    screen.write("OK", 300, 400)
    target = text("OK", regions=[(-1920, 0, 1000, 1000)])
    with caplog.at_level(logging.WARNING, TEXT_SEARCH):
        assert found(rig, target) == [("OK", 310, 410)]
        assert not caplog.records
        target["searchOptions"] |= {"similarity": 0.8, "maxMatchesToActOn": 5}
        assert found(rig, target) == [("OK", 310, 410)]
    [warning] = {record.getMessage() for record in caplog.records}
    assert warning.endswith(": max_matches_to_act_on, similarity")


def test_a_text_match_is_adjusted_and_keeps_its_text(rig: Rig, screen: Screen):
    screen.write("OK", 300, 400)
    target = text("OK")
    target["searchOptions"] = {"adjustment": {"addX": 200, "targetOffset": {"x": 0, "y": 5}}}
    assert found(rig, target) == [("OK", 510, 415)]


def test_as_many_texts_are_clicked_as_the_options_say(rig: Rig, screen: Screen):
    for left in (100, 300, 500):
        screen.write("OK", left, 400)
    target = text("OK")
    target["searchOptions"] = {"maxMatchesToActOn": 2}
    assert rig.run("CLICK", target=target) is True
    assert rig.mouse.moves == [(-1810, 410), (-1610, 410)]


# The engine


def test_the_engine_is_loaded_once_and_runs_in_a_worker(rig: Rig, screen: Screen):
    for wanted in ("OK", "Cancel"):
        assert rig.fails("CLICK", target=text(wanted))
    assert screen.loaded == [("easyocr", "en")]
    assert len(screen.images) == 2
    assert threading.main_thread() not in screen.threads


# Mock mode


def test_a_mock_run_does_not_read_the_screen(
    rig: Rig, screen: Screen, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", True)
    rig.context.monitor_index = 1
    [(shown, x, y)] = found(rig, text("OK", regions=[(100, 200, 100, 50)]))
    assert shown == "OK"
    assert 100 <= x <= 300 and 200 <= y <= 300
    assert rig.run("CLICK", target=text("OK")) is True
    [(x, y)] = rig.mouse.moves
    assert 0 <= x < PRIMARY["width"] and 0 <= y < PRIMARY["height"]
    assert screen.captured == [] and screen.loaded == []


# The strings of a state


@pytest.fixture
def strings(rig: Rig) -> Callable[..., None]:
    """Configure the strings of a state, in the form the web app exports them."""

    def strings(*exported: dict[str, Any]) -> None:
        rig.context.config = ConfigParser().parse_config(
            {
                "version": "2.0.0",
                "metadata": {},
                "images": [],
                "states": [
                    {
                        "id": "s",
                        "name": "S",
                        "description": "",
                        "stateImages": [],
                        "regions": [],
                        "locations": [],
                        "strings": [
                            {
                                "name": string["id"],
                                "identifier": False,
                                "inputText": False,
                                "expectedText": True,
                            }
                            | string
                            for string in exported
                        ],
                        "position": {"x": 0, "y": 0},
                    }
                ],
                "workflows": [],
                "transitions": [],
            }
        )

    return strings


def state_string(
    *string_ids: str, state_id: str = "s", **config: Any
) -> dict[str, Any]:
    return {
        "type": "stateString",
        "stateId": state_id,
        "stringIds": list(string_ids),
    } | config


SAVE = {"id": "save", "value": "Save", "regexPattern": False}
QUIT = {"id": "quit", "value": "Quit", "regexPattern": False}


def test_click_lands_on_the_state_string(rig: Rig, screen: Screen, strings: Any):
    strings(SAVE, QUIT)
    screen.write("Save", 300, 400)
    screen.write("Quit", 500, 400)
    assert click(rig, state_string("quit")) is True
    assert rig.mouse.moves == [(520 - 1920, 410)]


@pytest.mark.parametrize(
    "monitors, searched, top, point",
    [
        (None, 1, 400, (320, 410)),
        ([], 1, 400, (320, 410)),
        ([0], 0, 400, (320 - 1920, 1110)),
        # On a capture of all monitors, monitor 0 starts at a height of 700
        ([0, 1], None, 800, (320 - 1920, 810)),
        ([1, 0], None, 800, (320 - 1920, 810)),
        ([-1], None, 400, (320 - 1920, 410)),
    ],
)
def test_a_string_is_searched_where_it_is_configured(
    rig: Rig,
    screen: Screen,
    strings: Any,
    monitors: Any,
    searched: int | None,
    top: int,
    point: tuple[int, int],
):
    rig.context.monitor_index = 1
    strings(SAVE if monitors is None else SAVE | {"monitors": monitors})
    screen.write("Save", 300, top, monitor=searched)
    assert rig.run("CLICK", target=state_string("save")) is True
    assert screen.captured == [searched]
    assert rig.mouse.moves == [point]


@pytest.mark.parametrize("pattern_key", ["regexPattern", "regex"])
def test_a_string_can_be_a_regex(
    rig: Rig, screen: Screen, strings: Any, pattern_key: str
):
    strings({"id": "page", "value": r"page \d+", pattern_key: True})
    screen.write("Page x Page 12", 100, 200)
    assert found(rig, state_string("page")) == [("Page 12", 205, 210)]


def test_a_string_can_use_a_variable(
    rig: Rig, screen: Screen, strings: Any, failures: list[str]
):
    strings(
        {"id": "page", "value": r"${label} \d+", "regexPattern": True},
        {"id": "plain", "value": "${label}"},
    )
    screen.write("Page? 12", 100, 200)
    assert rig.run("VANISH", target=state_string("page"), maxWaitTime=1) is False
    assert "without a value: 'label'" in failures[0]
    set_variables(rig, label="page?")
    assert found(rig, state_string("page")) == [("Page? 12", 140, 210)]
    assert found(rig, state_string("plain")) == [("Page?", 125, 210)]


def test_a_string_is_no_regex_by_default(rig: Rig, screen: Screen, strings: Any):
    strings({"id": "page", "value": "1.5"})
    screen.write("125", 100, 100)
    screen.write("1.5", 100, 200)
    assert found(rig, state_string("page")) == [("1.5", 115, 210)]


@pytest.mark.parametrize(
    "target, reason",
    [
        (state_string("save", state_id="other"), "'other' is not configured"),
        (state_string("other"), "no string 'other'"),
        (state_string("save", "other"), "no string 'other'"),
        (state_string(), "No strings"),
        (state_string("blank"), "'blank' of state 'S' has no text"),
        (state_string("save", "blank"), "'blank' of state 'S' has no text"),
        (state_string("broken"), "Invalid regular expression"),
    ],
)
def test_strings_that_cannot_be_searched_for(
    rig: Rig, screen: Screen, strings: Any, target: dict[str, Any], reason: str
):
    strings(
        SAVE,
        {"id": "blank", "value": ""},
        {"id": "broken", "value": "(", "regexPattern": True},
    )
    screen.write("Save", 300, 400)
    assert reason in why_not(rig, target)
    assert rig.run("VANISH", target=target, maxWaitTime=1) is False
    assert screen.captured == []


def test_the_first_string_that_is_found_counts(rig: Rig, screen: Screen, strings: Any):
    strings(SAVE, QUIT, {"id": "open", "value": "Open"})
    screen.write("Save", 300, 400)
    screen.write("Quit", 500, 400)
    # In the order of the target, not of the state
    target = state_string("open", "quit", "save")
    assert found(rig, target) == [("Quit", 520, 410)]
    # The strings are on one monitor, which is read once
    assert len(screen.images) == 1


def test_use_all_finds_every_string(
    rig: Rig, screen: Screen, strings: Any, caplog: pytest.LogCaptureFixture
):
    strings(SAVE, QUIT, {"id": "open", "value": "Open"})
    screen.write("Save", 300, 400)
    screen.write("Quit", 500, 400)
    screen.write("Quit", 500, 600)
    with caplog.at_level(logging.WARNING, TEXT_SEARCH):
        both = state_string("quit", "save", useAll=True)
        assert found(rig, both) == [
            ("Quit", 520, 410),
            ("Quit", 520, 610),
            ("Save", 320, 410),
        ]
        assert not caplog.records
        assert len(found(rig, state_string("open", "save", useAll=True))) == 1
    [warning] = {record.getMessage() for record in caplog.records}
    assert "'open'" in warning and "'save'" not in warning


def test_vanish_waits_for_all_strings(rig: Rig, screen: Screen, strings: Any):
    strings(SAVE, QUIT)
    target = state_string("save", "quit", useAll=True)
    screen.write("Quit", 500, 400)
    assert rig.run("VANISH", target=target, maxWaitTime=1) is False
    screen.lines.clear()
    assert rig.run("VANISH", target=target, maxWaitTime=1) is True


def test_strings_on_two_monitors_are_in_one_result(
    rig: Rig, screen: Screen, strings: Any
):
    strings(SAVE | {"monitors": [1]}, QUIT | {"monitors": [0]})
    screen.write("Save", 300, 400, monitor=1)
    screen.write("Quit", 500, 400, monitor=0)
    target = state_string("save", "quit", useAll=True)
    assert rig.run("FIND", target=target) is True
    result = rig.context.last_action_result
    assert result.in_screen_coordinates
    assert [(m.x, m.y) for m in result.matches] == [(320, 410), (520 - 1920, 1110)]
    # The region moves with the position
    region = result.matches[1].region
    assert (region.x, region.y) == (500 - 1920, 400 + 700)

    quit_match = {"type": "resultIndex", "index": 1}
    assert rig.run("CLICK", target=quit_match) is True
    assert rig.mouse.moves == [(520 - 1920, 1110)]


def test_a_string_on_several_monitors_is_not_found_on_another_one(
    rig: Rig, screen: Screen, strings: Any
):
    strings(SAVE | {"monitors": [0, 1]})
    screen.write("Save", 300, 400)  # above monitor 0, on none
    assert found(rig, state_string("save")) == []
    assert screen.captured == [None]

    screen.write("Save", 300, 800)  # on monitor 0
    assert found(rig, state_string("save")) == [("Save", 320, 810)]


@pytest.mark.parametrize("monitors", [[0, 1], [1, 0]], ids=str)
def test_a_string_is_found_on_the_second_of_its_monitors(
    rig: Rig, screen: Screen, strings: Any, monitors: list[int]
):
    strings(SAVE | {"monitors": monitors})
    screen.write("Save", 2000, 400)  # on monitor 1
    assert found(rig, state_string("save")) == [("Save", 2020, 410)]


@pytest.mark.parametrize("monitors", [[0, 1], [1, 0]], ids=str)
def test_a_string_across_two_of_its_monitors_is_found(
    rig: Rig, screen: Screen, strings: Any, monitors: list[int]
):
    strings(SAVE | {"monitors": monitors})
    screen.write("Save", 1900, 800)  # monitor 1 starts at 1920
    assert found(rig, state_string("save")) == [("Save", 1920, 810)]


def regex(pattern: str, monitors: list[int]) -> dict[str, Any]:
    return {
        "id": "regex",
        "value": pattern,
        "regexPattern": True,
        "monitors": monitors,
    }


def test_a_line_cut_off_at_an_edge_is_not_matched(
    rig: Rig, screen: Screen, strings: Any
):
    strings(regex("^Save", [0, 1]))
    screen.write("Unsaved Save", 1840, 800)  # monitor 1 starts at 1920
    target = StateStringTarget(state_id="s", string_ids=["regex"])
    states = rig.context.config.state_map
    assert asyncio.run(locate_state_strings(target, states, None, {})) is None


# Monitor 1 starts at 1920: between the words, or 5 pixels before the second one
@pytest.mark.parametrize("left", [1840, 1845])
@pytest.mark.parametrize("pattern", ["^Save", "^Save$"])
@pytest.mark.parametrize("monitors", [[0, 1], [1, 0]], ids=str)
def test_the_end_of_a_line_across_two_monitors_is_not_found(
    rig: Rig,
    screen: Screen,
    strings: Any,
    monitors: list[int],
    pattern: str,
    left: int,
):
    strings(regex(pattern, monitors))
    screen.write("Unsaved Save", left, 800)
    assert found(rig, state_string("regex")) == []


@pytest.mark.parametrize("monitors", [[0, 1], [1, 0]], ids=str)
def test_a_line_across_two_monitors_is_matched_whole(
    rig: Rig, screen: Screen, strings: Any, monitors: list[int]
):
    strings(regex(r"\d+", monitors))
    screen.write("123456", 1880, 800)
    assert found(rig, state_string("regex")) == [("123456", 1910, 810)]


@pytest.mark.parametrize(
    "pattern, matches",
    [
        ("Unsaved$", []),
        ("^Save", []),
        ("^Unsaved Save$", [("Unsaved Save", 1900, 310)]),
    ],
)
@pytest.mark.parametrize("monitors", [[0, 1], [1, 0]], ids=str)
def test_neither_part_of_a_line_across_two_monitors_is_matched(
    rig: Rig,
    screen: Screen,
    strings: Any,
    monkeypatch: pytest.MonkeyPatch,
    monitors: list[int],
    pattern: str,
    matches: list[tuple[str, int, int]],
):
    # Each monitor is read on its own as well as together with the other
    monkeypatch.setitem(AREAS, 0, (-1920, 100, 1920, 700))
    monkeypatch.setitem(AREAS, 1, (0, 0, 3840, 500))
    strings(regex(pattern, monitors))
    screen.write("Unsaved Save", 1840, 300)
    assert found(rig, state_string("regex")) == matches


@pytest.mark.parametrize("monitors", [[0, 1], [1, 0]], ids=str)
def test_a_line_cut_lengthwise_is_not_matched(
    rig: Rig, screen: Screen, strings: Any, monitors: list[int]
):
    strings(regex("Save|5aue", monitors))
    screen.cut_lengthwise = "5aue"
    screen.write("Save", 2000, 690)  # the area of both monitors starts at 700
    assert found(rig, state_string("regex")) == [("Save", 2020, 700)]


@pytest.mark.parametrize(
    "left, top",
    [
        (1880, 800),  # ends where monitor 1 starts
        (1870, 800),
        (1920, 800),  # starts there
        (1920, 400),  # above the area of both monitors
        (1925, 400),
    ],
)
@pytest.mark.parametrize("monitors", [[0, 1], [1, 0]], ids=str)
def test_a_whole_line_near_an_edge_is_matched(
    rig: Rig, screen: Screen, strings: Any, monitors: list[int], left: int, top: int
):
    strings(regex("^Save$", monitors))
    screen.write("Save", left, top)
    assert found(rig, state_string("regex")) == [("Save", left + 20, top + 10)]


@pytest.mark.parametrize("monitors", [[0, 1], [1, 0]], ids=str)
def test_a_cut_line_that_no_area_shows_whole_is_matched(
    rig: Rig,
    screen: Screen,
    strings: Any,
    monkeypatch: pytest.MonkeyPatch,
    monitors: list[int],
):
    monkeypatch.setitem(AREAS, 1, (20, 0, 3820, 2160))  # a gap between the two
    strings(regex("^Save$", monitors))
    screen.write("Unsaved Save", 1860, 800)
    assert found(rig, state_string("regex")) == [("Save", 1960, 810)]


@pytest.mark.parametrize("monitors", [[0, 1], [1, 0]], ids=str)
def test_a_cut_line_is_matched_if_the_whole_one_lacks_half_its_height(
    rig: Rig, screen: Screen, strings: Any, monitors: list[int]
):
    strings(regex("^Save$", monitors))
    screen.cut_lengthwise = "illegible"
    screen.write("Unsaved Save", 1840, 690)  # the area of both starts at 700
    assert found(rig, state_string("regex")) == [("Save", 1940, 700)]


def left_of(*readings: tuple[Region, Region]) -> list[int]:
    """Which lines are left, of one in each area."""
    # Here, so that the other tests of this file can still run without it
    from qontinui.action_executors.text_search import _without_cut_off_lines

    areas = [area for area, _ in readings]
    reading = [[OCRResult("text", 0.9, line)] for _, line in readings]
    lines = _without_cut_off_lines(areas, reading)
    return [number for number, kept in enumerate(lines) if kept]


# In an area from (100, 100) to (300, 200). The other line is 20 pixels high
@pytest.mark.parametrize(
    "line, other, is_cut_off",
    [
        # At each edge
        ((100, 140, 110, 20), (90, 140, 120, 20), True),
        ((190, 140, 110, 20), (190, 140, 120, 20), True),
        ((147, 100, 80, 8), (150, 88, 80, 20), True),
        ((150, 192, 80, 8), (150, 192, 80, 20), True),
        # Read some pixels higher than the other one
        ((100, 139, 200, 23), (90, 140, 210, 20), True),
        # The other one does not go on past the edge
        ((110, 140, 110, 20), (100, 140, 120, 20), False),
        ((180, 140, 110, 20), (180, 140, 120, 20), False),
        ((150, 102, 80, 18), (150, 100, 80, 20), False),
        ((150, 180, 80, 18), (150, 180, 80, 20), False),
        # Ends less than the height of a line before the edge, or not
        ((119, 140, 60, 20), (60, 140, 119, 20), True),
        ((120, 140, 60, 20), (60, 140, 120, 20), False),
        ((200, 140, 81, 20), (200, 140, 140, 20), True),
        ((200, 140, 80, 20), (200, 140, 140, 20), False),
        # Ends less than half the height before the edge, or not
        ((150, 109, 80, 15), (150, 99, 80, 20), True),
        ((150, 110, 80, 14), (150, 99, 80, 20), False),
        ((150, 176, 80, 15), (150, 181, 80, 20), True),
        ((150, 176, 80, 14), (150, 181, 80, 20), False),
        # The other one covers it up to 5 pixels, or not
        ((100, 140, 110, 20), (60, 140, 145, 20), True),
        ((100, 140, 110, 20), (60, 140, 144, 20), False),
        ((190, 140, 110, 20), (195, 140, 140, 20), True),
        ((190, 140, 110, 20), (196, 140, 140, 20), False),
        ((100, 140, 110, 20), (90, 145, 120, 20), True),
        ((100, 140, 110, 20), (90, 146, 120, 20), False),
        ((100, 140, 110, 20), (90, 135, 120, 20), True),
        ((100, 140, 110, 20), (90, 134, 120, 20), False),
    ],
)
def test_which_lines_are_cut_off(
    line: tuple[int, ...], other: tuple[int, ...], is_cut_off: bool
):
    area, everything = Region(100, 100, 200, 100), Region(0, 0, 600, 300)
    readings = (area, Region(*line)), (everything, Region(*other))
    assert left_of(*readings) == ([1] if is_cut_off else [0, 1])
    assert left_of(*reversed(readings)) == ([0] if is_cut_off else [0, 1])


def test_one_of_two_lines_that_cut_each_other_off_stays():
    # One area cuts off the first letter, and the other a strip of the height
    side = Region(100, 0, 300, 300), Region(100, 97, 116, 20)
    top = Region(0, 100, 400, 200), Region(96, 100, 120, 17)
    assert left_of(side, top) == [1]
    assert left_of(top, side) == [0]
    # One area cuts off a strip above, and the other a larger one below
    above = Region(0, 100, 400, 200), Region(150, 100, 80, 17)
    below = Region(0, 0, 400, 113), Region(150, 97, 80, 16)
    assert left_of(above, below) == [0]
    assert left_of(below, above) == [1]


def test_a_line_whose_box_reaches_out_of_its_area_stays():
    line = Region(98, 140, 110, 20)
    assert left_of((Region(100, 100, 200, 100), line)) == [0]


def test_strings_on_the_same_monitors_share_a_reading(
    rig: Rig, screen: Screen, strings: Any
):
    strings(SAVE | {"monitors": [0, 1]}, QUIT | {"monitors": [1, 0]})
    screen.write("Save", 300, 800)  # on monitor 0
    screen.write("Quit", 2000, 400)  # on monitor 1
    target = state_string("save", "quit", useAll=True)
    assert found(rig, target) == [("Save", 320, 810), ("Quit", 2020, 410)]
    assert screen.captured == [None]


@pytest.mark.parametrize("monitors", [[-1], [0, -1], [-1, 0]], ids=str)
def test_a_string_on_every_monitor_is_found_on_any(
    rig: Rig, screen: Screen, strings: Any, monitors: list[int]
):
    strings(SAVE | {"monitors": monitors})
    screen.write("Save", 300, 400)  # above monitor 0, on none
    assert found(rig, state_string("save")) == [("Save", 320, 410)]


@pytest.mark.parametrize("string_ids", [("save", "quit"), ("quit", "save")])
def test_strings_share_no_reading_of_other_monitors(
    rig: Rig, screen: Screen, strings: Any, string_ids: tuple[str, str]
):
    strings(SAVE | {"monitors": [0, 1]}, QUIT | {"monitors": [-1]})
    screen.write("Save", 300, 400)  # both above monitor 0, on none
    screen.write("Quit", 500, 400)
    target = state_string(*string_ids, useAll=True)
    assert found(rig, target) == [("Quit", 520, 410)]


def test_a_string_on_a_monitor_that_does_not_exist_is_not_absent(
    rig: Rig, screen: Screen, strings: Any
):
    strings(SAVE | {"monitors": [0, 5]})
    screen.write("Save", 300, 800)
    # The search fails with what the provider says, and the text is not absent
    reason = why_not(rig, state_string("save"))
    assert "Could not tell whether the text 'Save' is on screen" in reason
    assert "the rig has no monitor 5" in reason
    assert screen.images == []


def test_a_monitor_that_cannot_be_read(
    rig: Rig, screen: Screen, strings: Any, monkeypatch: pytest.MonkeyPatch
):
    strings(SAVE | {"monitors": [0]}, QUIT | {"monitors": [1]})

    def capture(monitor: int | None = None) -> np.ndarray:
        if monitor == 0:
            raise RuntimeError("no such monitor")
        screen.captured.append(monitor)
        return screen.frame

    monkeypatch.setattr(screen, "capture", capture)
    target = state_string("save", "quit")
    # Whether the first string is on screen is unknown
    assert "no such monitor" in why_not(rig, target)
    assert rig.run("VANISH", target=target, maxWaitTime=1) is False
    # That does not hide the second one
    screen.write("Quit", 500, 400, monitor=1)
    assert rig.run("CLICK", target=target) is True
    assert rig.mouse.moves == [(520, 410)]


def test_a_mock_screen_shows_the_strings_of_active_states(
    rig: Rig, screen: Screen, strings: Any, monkeypatch: pytest.MonkeyPatch
):
    states = MockStateManagement()
    monkeypatch.setattr(
        mock_state_management, "get_mock_state_management", lambda: states
    )
    monkeypatch.setattr(FrameworkSettings.get_instance().core, "mock", True)
    strings(SAVE)

    states.activate_state("S")
    assert [shown for shown, _, _ in found(rig, state_string("save"))] == ["Save"]
    states.set_state_probabilities(0, "S")
    states.activate_state("S")
    assert found(rig, state_string("save")) == []
    states.set_state_probabilities(100, "S")
    states.deactivate_state("S")
    assert found(rig, state_string("save")) == []
    assert rig.run("VANISH", target=state_string("save"), maxWaitTime=1) is True
    assert screen.captured == []


def test_a_find_left_of_the_primary_monitor_keeps_its_position(rig: Rig):
    point = {"type": "coordinates", "coordinates": {"x": -100, "y": -5}}
    assert rig.run("FIND", target=point) is True
    assert rig.run("CLICK", target=LAST) is True
    assert rig.mouse.moves == [(-100, -5)]
