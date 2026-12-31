"""Finds text on the screen for the text and stateString targets, and reads it.

The screen is captured and read by one of the ``find_text`` OCR engines, and
every place where the text occurs is a match. A text that is not found and a
screen that could not be read are different answers: the second raises.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache
from itertools import groupby
from typing import TYPE_CHECKING, Any

import cv2

from ..actions.action_result import ActionResult, ActionResultBuilder
from ..actions.basic.find.implementations.find_text import (
    BaseMatcher,
    BaseOCREngine,
    ContainsMatcher,
    EasyOCREngine,
    EndsWithMatcher,
    ExactMatcher,
    FuzzyMatcher,
    ImagePreprocessor,
    OCRResult,
    PaddleOCREngine,
    RegexMatcher,
    StartsWithMatcher,
    TesseractEngine,
)
from ..actions.basic.find.implementations.find_text.writing_direction import (
    columns,
)
from ..actions.basic.find.options.text_find_options import TextPreprocessing
from ..actions.find.find_options import FindOptions
from ..actions.find.mock_find_implementation import MockFindImplementation
from ..config import StateStringTarget, TextTarget
from ..config.framework_settings import FrameworkSettings
from ..config.models.search import SearchOptions, TextSearchOptions
from ..configured_search import SearchedMonitors, monitor_to_search
from ..coordinates import CoordinateService
from ..exceptions import OCRUnavailableError, PermanentSearchError, VisualSearchError
from ..execution.variable_utils import substitute_variables
from ..find.filters import merge_areas
from ..find.match import Match as FindMatch
from ..find.screenshot.pure_actions_provider import PureActionsScreenshotProvider
from ..find.search_frame import crop_to_search_regions, to_bgr
from ..model.element import Location, Region
from ..model.match import Match as ModelMatch
from .search_options import enough_matches

if TYPE_CHECKING:
    from ..json_executor.config_parser import State

logger = logging.getLogger(__name__)

# The engines keep loaded models, and are not made for use by several threads
_reading = threading.Lock()

# Tesseract modes that look at the page but recognise no text
_PSM_MODES_WITHOUT_TEXT = (0, 2)

type _Reading = list[list[OCRResult]]
"""The lines read in each searched area, in the coordinates of the frame."""
type _Readings = dict[SearchedMonitors, _Reading]
"""What was read, by the monitor that was captured and the monitors read on it."""


@cache
def _tesseract(psm: int, oem: int, whitelist: str, blacklist: str) -> BaseOCREngine:
    return TesseractEngine(psm, oem, whitelist, blacklist, return_lines=True)


@cache
def _easyocr_readers() -> dict[str, Any]:
    """The EasyOCR model of each language, whatever the character lists are."""
    return {}


@cache
def _easyocr(whitelist: str, blacklist: str) -> BaseOCREngine:
    return EasyOCREngine(whitelist, blacklist, _easyocr_readers())


@cache
def _paddleocr() -> BaseOCREngine:
    return PaddleOCREngine()


@dataclass(frozen=True)
class _Settings:
    """TextSearchOptions with the value of every option that is not set."""

    language: str  # Each engine has its own code for English
    ocr_engine: str = "EASYOCR"
    whitelist_chars: str = ""
    blacklist_chars: str = ""
    match_type: str = "CONTAINS"
    case_sensitive: bool = False
    ignore_whitespace: bool = False
    normalize_unicode: bool = True
    fuzzy_threshold: float = 0.8
    edit_distance: int | None = None
    preprocessing: tuple[str, ...] | list[str] = ()
    scale_factor: float = 1.0
    psm_mode: int = 3
    oem_mode: int = 3
    confidence_threshold: float = 0.5

    def __post_init__(self) -> None:
        for name in ("fuzzy_threshold", "confidence_threshold"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(
                    f"{name} must be from 0 to 1, not {getattr(self, name)}"
                )
        if self.edit_distance is not None and self.edit_distance < 0:
            raise ValueError(
                f"edit_distance must not be negative, but is {self.edit_distance}"
            )

    @classmethod
    def of(cls, options: TextSearchOptions | None) -> _Settings:
        """Get the settings that the options of a text ask for."""
        given = options.model_dump(exclude_none=True) if options else {}
        if given.get("match_type") != "FUZZY":
            for name in ("fuzzy_threshold", "edit_distance"):
                if name in given:
                    raise ValueError(f"{name} is for the match type FUZZY only")
        english = "eng" if given.get("ocr_engine") == "TESSERACT" else "en"
        return cls(**({"language": english} | given))

    def engine(self) -> BaseOCREngine:
        """Get the engine, which is shared by all searches with these settings."""
        if self.ocr_engine == "TESSERACT":
            if self.psm_mode in _PSM_MODES_WITHOUT_TEXT:
                raise ValueError(f"psm_mode {self.psm_mode} recognises no text")
            return _tesseract(
                self.psm_mode, self.oem_mode, self.whitelist_chars, self.blacklist_chars
            )
        for name in ("psm_mode", "oem_mode"):
            if getattr(self, name) != 3:
                raise ValueError(f"{name} is for TESSERACT, not {self.ocr_engine}")
        if self.ocr_engine == "EASYOCR":
            return _easyocr(self.whitelist_chars, self.blacklist_chars)
        if self.ocr_engine == "PADDLEOCR":
            if self.whitelist_chars or self.blacklist_chars:
                raise ValueError("PADDLEOCR takes no whitelist or blacklist")
            return _paddleocr()
        raise ValueError(f"The OCR engine {self.ocr_engine} is not implemented")

    def matcher(self) -> BaseMatcher:
        """Build the matcher for the match type."""
        if self.match_type == "REGEX":
            if self.ignore_whitespace:
                raise ValueError(
                    "ignore_whitespace would change the meaning of a REGEX"
                )
            return RegexMatcher(self.case_sensitive, self.normalize_unicode)
        changes = (self.case_sensitive, self.ignore_whitespace, self.normalize_unicode)
        if self.match_type == "FUZZY":
            return FuzzyMatcher(*changes, self.fuzzy_threshold, self.edit_distance)
        literal: dict[str, type[BaseMatcher]] = {
            "EXACT": ExactMatcher,
            "CONTAINS": ContainsMatcher,
            "STARTS_WITH": StartsWithMatcher,
            "ENDS_WITH": EndsWithMatcher,
        }
        return literal[self.match_type](*changes)

    def preprocessor(self) -> ImagePreprocessor:
        """Build the preprocessor for the captured image."""
        unknown = set(self.preprocessing) - set(TextPreprocessing.__members__)
        if unknown:
            raise ValueError(f"Unknown preprocessing: {', '.join(sorted(unknown))}")
        steps = [TextPreprocessing[name] for name in self.preprocessing]
        return ImagePreprocessor(steps, self.scale_factor)


@dataclass(frozen=True)
class _Found:
    """One place where the text occurs."""

    region: Region
    similarity: float
    text: str
    line_top: int

    def to_match(self, search_text: str) -> ModelMatch:
        return ModelMatch(
            score=self.similarity,
            target=Location(
                x=self.region.x + self.region.width // 2,
                y=self.region.y + self.region.height // 2,
                region=self.region,
            ),
            name=search_text,
            ocr_text=self.text,
        )


def _pieces(places: list[int]) -> list[list[int]]:
    """Split places into those that are next to each other."""
    groups = groupby(enumerate(sorted(places)), lambda place: place[1] - place[0])
    return [[place for _, place in group] for _, group in groups]


def _region_of(line: OCRResult, start: int, end: int) -> Region:
    """Get the region of some characters of a recognised line.

    Without word boxes, and inside a word, the place is estimated from the
    position of the characters. Where writing directions tear the characters
    apart, their longest piece counts, so that nothing between them is covered.
    """
    boxes = line.word_boxes or [(line.text, line.region)]
    parts: dict[int, Region] = {}
    word_start = 0
    for index, (word, box) in enumerate(boxes):
        first = max(start - word_start, 0)
        last = min(end - word_start, len(word))
        if first < last:
            places = (not line.word_boxes and line.columns) or columns(word)
            piece = max(_pieces(places[first:last]), key=len)
            left = box.x + box.width * piece[0] // len(word)
            right = box.x + box.width * (piece[-1] + 1) // len(word)
            parts[index] = Region(left, box.y, max(1, right - left), box.height)
        word_start += len(word) + 1  # and the space after it

    if not parts:
        # Only a space between two words, which has no box of its own
        return _region_of(replace(line, word_boxes=None), start, end)

    order = sorted(range(len(boxes)), key=lambda index: boxes[index][1].x)
    groups = [
        [parts[order[place]] for place in piece]
        for piece in _pieces([order.index(index) for index in parts])
    ]
    group = max(groups, key=lambda group: sum(part.width for part in group))
    top = min(part.top for part in group)
    left = min(part.left for part in group)
    right = max(part.right for part in group)
    bottom = max(part.bottom for part in group)
    return Region(left, top, right - left, bottom - top)


def _is_cut_off(line: Region, area: Region, other: Region) -> bool:
    """Whether an edge of its area cut a line off that was read further elsewhere.

    The other line covers this one, and goes on past an edge of the area at
    which this one ends. If a side edge falls in the space between two words,
    this one ends at the word before it, which is less than the height of a line
    away. An edge above or below can cut only the tall letters, and the others
    begin less than half the height away.
    """
    height = other.height
    margin = height / 4  # allows for a small difference between two readings
    if not (
        other.left <= line.left + margin
        and other.top <= line.top + margin
        and other.right >= line.right - margin
        and other.bottom >= line.bottom - margin
    ):
        return False
    return (
        (other.left < area.left and line.left - area.left < height)
        or (other.top < area.top and line.top - area.top < height / 2)
        or (other.right > area.right and area.right - line.right < height)
        or (other.bottom > area.bottom and area.bottom - line.bottom < height / 2)
    )


def _without_cut_off_lines(areas: list[Region], reading: _Reading) -> _Reading:
    """Drop the lines that an edge of their area cuts off, if they were read further.

    The areas can overlap, and a cut-off line is not on the screen as such. The
    narrowest lines go first, and only a line that is left can replace another, so
    one of several readings of a line always stays.

    Only the places are compared. A complete text at the edge of its area is
    dropped too if another area shows it joined to its neighbour, or misread.
    """
    kept = [list(lines) for lines in reading]
    order = [(number, line) for number, lines in enumerate(reading) for line in lines]
    order.sort(key=lambda item: (item[1].region.width, item[1].region.height))
    for number, line in order:
        if any(
            _is_cut_off(line.region, areas[number], other.region)
            for elsewhere, others in enumerate(kept)
            if elsewhere != number
            for other in others
        ):
            kept[number] = [other for other in kept[number] if other is not line]
    return kept


class _ScreenReader:
    """Reads the text on the screen with the engine of the settings."""

    def __init__(self, settings: _Settings) -> None:
        self._settings = settings
        self._engine = settings.engine()
        self._preprocessor = settings.preprocessor()

    def read(
        self,
        monitor: int | None,
        regions: list[Region],
        *,
        are_absolute: bool = False,
        only_monitors: tuple[int, ...] = (),
    ) -> _Reading:
        """Capture the screen and read the lines of text in it.

        Args:
            monitor: Monitor to capture (None = all monitors)
            regions: Where to read, everywhere if there are none
            are_absolute: Whether the regions are absolute, even on a monitor
            only_monitors: The monitors to read on a capture of all monitors,
                empty for all of them
        """
        provider = PureActionsScreenshotProvider()
        frame = to_bgr(provider.capture(monitor=monitor))
        crops = crop_to_search_regions(
            frame,
            regions,
            provider,
            monitor,
            regions_are_absolute=are_absolute,
            only_monitors=only_monitors,
        )
        height, width = frame.shape[:2]
        areas = [area or Region(0, 0, width, height) for _, area in crops]
        reading = [
            self._read_area(image, area.x, area.y)
            for (image, _), area in zip(crops, areas, strict=True)
        ]
        return _without_cut_off_lines(areas, reading)

    def _read_area(self, image: Any, left: int, top: int) -> list[OCRResult]:
        """Read one part of the frame, whose top-left pixel is given."""
        prepared = self._preprocessor.preprocess(image)
        tesseract = self._settings.ocr_engine == "TESSERACT"
        if tesseract and prepared.ndim == 3:
            prepared = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)
        height, width = prepared.shape[:2]
        with _reading:
            lines = self._engine.extract_text(
                prepared,
                Region(0, 0, width, height),
                self._settings.language,
                self._settings.confidence_threshold,
            )

        def on_frame(region: Region) -> Region:
            source = self._preprocessor.to_source(region)
            return Region(source.x + left, source.y + top, source.width, source.height)

        return [
            OCRResult(
                text=line.text,
                confidence=line.confidence,
                region=on_frame(line.region),
                word_boxes=[(w, on_frame(r)) for w, r in line.word_boxes or []],
                columns=line.columns,
            )
            for line in lines
        ]


class TextSearch:
    """Searches the screen for the text of a target.

    Everything about the target that cannot be carried out raises here, before
    the screen is read, and in a mock run too.
    """

    def __init__(
        self,
        target: TextTarget,
        owner_state_name: str | None = None,
        *,
        text_as_configured: str,
    ) -> None:
        """Check the target and prepare the search.

        Args:
            target: Text with its options
            owner_state_name: Name of the state that owns the text, if any
            text_as_configured: Text to name in errors, where the ${name} references
                are not replaced by values, which can be secret

        Raises:
            ValueError: If the text is empty, or an option is invalid or cannot
                be honoured by the engine
        """
        settings = _Settings.of(target.text_options)
        self._text = target.text
        self._text_as_configured = text_as_configured
        self._owner_state_name = owner_state_name
        self._regions = self._search_regions(target)
        self._reader = _ScreenReader(settings)
        self._matcher = settings.matcher()
        try:
            self._matcher.prepare(self._text)
        except ValueError as e:
            message = f"Cannot search for the text '{text_as_configured}'"
            if self._text == text_as_configured:
                raise ValueError(f"{message}: {e}") from e
            # The error of a regular expression can hold a value: a group's name
            raise ValueError(
                f"{message}: with its values it is empty, an invalid regular "
                "expression or one that matches the empty text"
            ) from None

    @staticmethod
    def _search_regions(target: TextTarget) -> list[Region]:
        options = target.search_options
        regions = (options and options.search_regions) or []
        for region in regions:
            # Region would take the size of the screen instead
            if region.width <= 0 or region.height <= 0:
                raise ValueError(f"The search region {region} has no area")
        return [Region(r.x, r.y, r.width, r.height) for r in regions]

    async def find(
        self,
        monitor: int | None,
        readings: _Readings | None = None,
        only_monitors: tuple[int, ...] = (),
    ) -> list[FindMatch]:
        """Find every occurrence of the text on a monitor.

        Args:
            monitor: Monitor to search (None = all monitors)
            readings: What was already read, by where it was read. Searches
                that differ only in the text and how it is matched can share it.
            only_monitors: The monitors to search on a capture of all monitors,
                empty for all of them. Not applied in mock mode, which has no
                screen.

        Returns:
            Matches in the coordinates of the captured monitor, the best first,
            then from top to bottom and from left to right

        Raises:
            PermanentSearchError: If the OCR engine is not installed
            VisualSearchError: If the screen could not be captured or read
        """
        if FrameworkSettings.get_instance().core.mock:
            options = FindOptions(search_regions=self._regions, monitor_index=monitor)
            matches = MockFindImplementation().find_text(
                self._text, self._owner_state_name, options
            )
            return [FindMatch(match_object=match) for match in matches]

        readings = {} if readings is None else readings
        # The same monitors are read whatever order they are named in
        read = SearchedMonitors(monitor, tuple(sorted(only_monitors)))
        try:
            if read not in readings:
                readings[read] = await asyncio.to_thread(
                    self._reader.read,
                    monitor,
                    self._regions,
                    only_monitors=only_monitors,
                )
        except Exception as e:
            is_permanent = isinstance(e, OCRUnavailableError)
            raise (PermanentSearchError if is_permanent else VisualSearchError)(
                f"Could not tell whether the text '{self._text_as_configured}' is on "
                f"screen: {e}"
            ) from e

        found = merge_areas(
            [
                [place for line in lines for place in self._places(line)]
                for lines in readings[read]
            ],
            find_all=True,
        )
        found.sort(key=lambda f: (-f.similarity, f.line_top, f.region.x))
        return [FindMatch(match_object=place.to_match(self._text)) for place in found]

    def _places(self, line: OCRResult) -> list[_Found]:
        """Find the text in one recognised line."""
        return [
            _Found(
                region=_region_of(line, occurrence.start, occurrence.end),
                similarity=occurrence.score,
                text=line.text[occurrence.start : occurrence.end],
                line_top=line.region.y,
            )
            for occurrence in self._matcher.find(self._text, line.text)
        ]


def _with_values(text: str, variables: Mapping[str, Any], regex: bool) -> str:
    """Put the values of variables into a text to search for.

    An unknown variable raises. Its reference would be searched for as it is
    written, and VANISH would succeed because that is never on screen.
    """
    result, unknown = substitute_variables(text, variables, for_regex=regex)
    if unknown:
        names = ", ".join(f"'{name}'" for name in unknown)
        raise ValueError(f"The text '{text}' uses variables without a value: {names}")
    return result


def _as_text(lines: list[OCRResult]) -> str:
    """Join lines in reading order: from top to bottom, side by side with a space."""
    rows: list[list[OCRResult]] = []
    for line in sorted(lines, key=lambda line: line.region.y + line.region.height / 2):
        middle = line.region.y + line.region.height / 2
        if rows and middle < rows[-1][0].region.bottom:
            rows[-1].append(line)
        else:
            rows.append([line])
    return "\n".join(
        " ".join(line.text for line in sorted(row, key=lambda line: line.region.x))
        for row in rows
    )


async def read_text(monitor: int | None, region: Region | None = None) -> str:
    """Read the text on the screen.

    Lines that were read with too little confidence are left out, with a warning.

    Args:
        monitor: Monitor to read (None = all monitors)
        region: Absolute region to read in, None for the whole monitor

    Returns:
        The lines from top to bottom, empty if there is no text

    Raises:
        VisualSearchError: If the screen could not be captured or read
    """
    settings = _Settings.of(None)
    threshold = settings.confidence_threshold
    # The engine would leave out lines without a word
    reader = _ScreenReader(replace(settings, confidence_threshold=0))
    try:
        areas = await asyncio.to_thread(
            reader.read, monitor, [region] if region else [], are_absolute=True
        )
    except Exception as e:
        raise VisualSearchError(f"Could not read the text on the screen: {e}") from e
    lines = [line for area in areas for line in area]
    sure = [line for line in lines if line.confidence >= threshold]
    if dropped := len(lines) - len(sure):
        logger.warning(
            f"The text read from the screen lacks {dropped} of {len(lines)} lines, "
            f"whose confidence is below the threshold of {threshold}"
        )
    return _as_text(sure)


async def locate_text(
    target: TextTarget, monitor: int | None, variables: Mapping[str, Any]
) -> ActionResult | None:
    """Locate a text target on a monitor.

    Args:
        target: Text to look for
        monitor: Monitor to search (None = all monitors)
        variables: Values for the ${name} references in the text

    Returns:
        ActionResult with every occurrence, or None if the text is not on screen,
        or less often than minMatches

    Raises:
        ValueError: If the target cannot be searched for, or uses a variable that
            has no value
        PermanentSearchError: If the OCR engine is not installed
        VisualSearchError: If the screen could not be captured or read
    """
    options = target.text_options
    regex = options is not None and options.match_type == "REGEX"
    text = _with_values(target.text, variables, regex)
    search = TextSearch(
        target.model_copy(update={"text": text}), text_as_configured=target.text
    )
    matches = await search.find(monitor)
    if not enough_matches(matches, target.search_options):
        return None
    return _result(matches).with_monitor_index(monitor).build()


async def locate_state_strings(
    target: StateStringTarget,
    states: Mapping[str, State],
    monitor: int | None,
    variables: Mapping[str, Any],
) -> ActionResult | None:
    """Locate the strings of a state.

    Args:
        target: State and the IDs of its strings
        states: Configured states by ID
        monitor: Monitor to search for a string that has none (None = all monitors)
        variables: Values for the ${name} references in the strings

    Returns:
        ActionResult with every occurrence of the first string that is on screen,
        or of all of them with use_all. None if none of them is on screen, or less
        often than minMatches: the first string, or all together with use_all.

    Raises:
        ValueError: If the state or a string is not configured, has no text,
            uses a variable that has no value, or cannot be searched for
        PermanentSearchError: If no string can ever be searched for
        VisualSearchError: If the strings were not found and one could not be
            searched for
    """
    state = states.get(target.state_id)
    if state is None:
        raise ValueError(f"State '{target.state_id}' is not configured")
    if not target.string_ids:
        raise ValueError(f"No strings of state '{state.name}' to search for")
    searches = [
        _state_string_search(
            state, string_id, monitor, variables, target.search_options
        )
        for string_id in dict.fromkeys(target.string_ids)
    ]

    readings: _Readings = {}
    found: list[tuple[int | None, list[FindMatch]]] = []
    missing: list[str] = []
    errors: list[str] = []
    can_succeed = False  # whether a later look can still find a string
    for string_id, search, searched in searches:
        searched_monitor = searched.capture
        try:
            matches = await search.find(searched_monitor, readings, searched.only)
        except VisualSearchError as e:
            errors.append(f"string '{string_id}': {e}")
            can_succeed |= not isinstance(e, PermanentSearchError)
            continue
        can_succeed = True
        if not matches:
            missing.append(f"string '{string_id}': not on screen")
            continue
        if target.use_all:
            found.append((searched_monitor, matches))
        elif enough_matches(matches, target.search_options):
            found = [(searched_monitor, matches)]
            break

    result = _one_result(found)
    if result is None or not enough_matches(result.matches, target.search_options):
        if errors:
            error = VisualSearchError if can_succeed else PermanentSearchError
            raise error("; ".join(errors))
        return None
    if target.use_all and (missing or errors):
        logger.warning(
            f"Not all strings of state '{state.name}' were found: "
            f"{'; '.join(missing + errors)}"
        )
    return result


def _one_result(
    found: list[tuple[int | None, list[FindMatch]]],
) -> ActionResult | None:
    """Put the matches of each monitor into a result, which has one coordinate space."""
    if not found:
        return None
    if len({searched_monitor for searched_monitor, _ in found}) == 1:
        [(only_monitor, _), *_] = found
        all_matches = [match for _, matches in found for match in matches]
        return _result(all_matches).with_monitor_index(only_monitor).build()
    on_screen = [_on_screen(match, m) for m, matches in found for match in matches]
    return _result(on_screen).with_screen_coordinates().build()


def _state_string_search(
    state: State,
    string_id: str,
    monitor: int | None,
    variables: Mapping[str, Any],
    search_options: SearchOptions | None,
) -> tuple[str, TextSearch, SearchedMonitors]:
    """Prepare the search for one string: its ID, the search and its monitors."""
    string = next((s for s in state.state_strings if s.id == string_id), None)
    if string is None:
        raise ValueError(f"State '{state.name}' has no string '{string_id}'")
    if not string.value:
        raise ValueError(f"String '{string_id}' of state '{state.name}' has no text")
    options = TextSearchOptions(match_type="REGEX" if string.regex else "CONTAINS")
    search = TextSearch(
        TextTarget(
            text=_with_values(string.value, variables, string.regex),
            search_options=search_options,
            text_options=options,
        ),
        owner_state_name=state.name,
        text_as_configured=string.value,
    )
    return (
        string_id,
        search,
        monitor_to_search(string.monitors or [], None, default=monitor),
    )


def _on_screen(match: FindMatch, monitor: int | None) -> FindMatch:
    """Move a match from the coordinates of a monitor to those of the screen."""
    point = CoordinateService.get_instance().to_screen(match.x, match.y, monitor)
    found = match.match_object
    region = match.region
    if region is not None:
        region = region.offset(point.x - match.x, point.y - match.y)
    found.target = Location(x=point.x, y=point.y, region=region)
    return FindMatch(match_object=found)


def _result(matches: list[FindMatch]) -> ActionResultBuilder:
    """Start the result that holds the matches."""
    builder = ActionResultBuilder().with_success(True)
    for match in matches:
        builder.add_match(match)
    return builder
