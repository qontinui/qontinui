"""Finds text on the screen for the text and stateString targets.

The screen is captured and read by one of the ``find_text`` OCR engines, and
every place where the text occurs is a match. A text that is not found and a
screen that could not be read are different answers: the second raises.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import unicodedata
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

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
from ..actions.basic.find.options.text_find_options import TextPreprocessing
from ..actions.find.find_options import FindOptions
from ..actions.find.mock_find_implementation import MockFindImplementation
from ..config import TextTarget
from ..config.framework_settings import FrameworkSettings
from ..find.filters import merge_areas
from ..find.match import Match as FindMatch
from ..find.screenshot.pure_actions_provider import PureActionsScreenshotProvider
from ..find.search_frame import crop_to_search_regions, to_bgr
from ..model.element import Location, Region
from ..model.match import Match as ModelMatch
from ..navigation_visibility import VisualSearchError

logger = logging.getLogger(__name__)

# The engines keep loaded models, and are not made for use by several threads
_reading = threading.Lock()

# Tesseract modes that look at the page but recognise no text
_PSM_MODES_WITHOUT_TEXT = (0, 2)

type _Reading = list[list[OCRResult]]
"""The lines read in each searched area, in the coordinates of the frame."""


@cache
def _tesseract(psm: int, oem: int, whitelist: str, blacklist: str) -> BaseOCREngine:
    return TesseractEngine(psm, oem, whitelist, blacklist, return_lines=True)


@cache
def _easyocr(whitelist: str, blacklist: str) -> BaseOCREngine:
    return EasyOCREngine(whitelist, blacklist)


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


def _is_right_to_left(text: str) -> bool:
    """Whether the first letter belongs to a right-to-left script."""
    directions = (unicodedata.bidirectional(char) for char in text)
    return next((d for d in directions if d in ("L", "R", "AL")), "L") != "L"


def _region_of(line: OCRResult, start: int, end: int) -> Region:
    """Get the region of some characters of a recognised line.

    Without word boxes, and inside a word, the place is estimated from the
    position of the characters.
    """
    parts: list[Region] = []
    word_start = 0
    for word, box in line.word_boxes or [(line.text, line.region)]:
        first = max(start - word_start, 0)
        last = min(end - word_start, len(word))
        if first < last:
            if _is_right_to_left(word):
                first, last = len(word) - last, len(word) - first
            left = box.x + box.width * first // len(word)
            right = box.x + box.width * last // len(word)
            parts.append(Region(left, box.y, max(1, right - left), box.height))
        word_start += len(word) + 1  # and the space after it

    if not parts:
        # Only a space between two words, which has no box of its own
        return _region_of(replace(line, word_boxes=None), start, end)

    top = min(part.top for part in parts)
    left = min(part.left for part in parts)
    right = max(part.right for part in parts)
    bottom = max(part.bottom for part in parts)
    return Region(left, top, right - left, bottom - top)


class TextSearch:
    """Searches the screen for the text of a target.

    Everything about the target that cannot be carried out raises here, before
    the screen is read, and in a mock run too.
    """

    def __init__(self, target: TextTarget, owner_state_name: str | None = None) -> None:
        """Check the target and prepare the search.

        Args:
            target: Text with its options
            owner_state_name: Name of the state that owns the text, if any

        Raises:
            ValueError: If the text is empty, or an option is invalid or cannot
                be honoured by the engine
        """
        options = target.text_options
        given = options.model_dump(exclude_none=True) if options else {}
        english = "eng" if given.get("ocr_engine") == "TESSERACT" else "en"
        self._settings = _Settings(**({"language": english} | given))
        self._text = target.text
        self._owner_state_name = owner_state_name
        self._regions = self._search_regions(target)
        self._engine = self._settings.engine()
        self._preprocessor = self._settings.preprocessor()
        self._matcher = self._settings.matcher()
        self._matcher.prepare(self._text)

    @staticmethod
    def _search_regions(target: TextTarget) -> list[Region]:
        """Get the search regions, and name the options that have no effect."""
        if target.search_options is None:
            return []
        given = target.search_options.model_dump(exclude_none=True).keys()
        if unused := sorted(given - {"search_regions"}):
            logger.warning(
                f"Search options without effect on a text: {', '.join(unused)}"
            )
        return [
            Region(region.x, region.y, region.width, region.height)
            for region in target.search_options.search_regions or []
        ]

    async def find(
        self, monitor: int | None, readings: dict[int | None, _Reading] | None = None
    ) -> list[FindMatch]:
        """Find every occurrence of the text on a monitor.

        Args:
            monitor: Monitor to search (None = all monitors)
            readings: What was already read, by monitor. Searches that differ
                only in the text and how it is matched can share it.

        Returns:
            Matches in the coordinates of the captured monitor, the best first,
            then from top to bottom and from left to right

        Raises:
            VisualSearchError: If the screen could not be captured or read
        """
        if FrameworkSettings.get_instance().core.mock:
            options = FindOptions(search_regions=self._regions, monitor_index=monitor)
            matches = MockFindImplementation().find_text(
                self._text, self._owner_state_name, options
            )
            return [FindMatch(match_object=match) for match in matches]

        readings = {} if readings is None else readings
        try:
            if monitor not in readings:
                readings[monitor] = await asyncio.to_thread(self._read, monitor)
        except Exception as e:
            raise VisualSearchError(
                f"Could not tell whether the text '{self._text}' is on screen: {e}"
            ) from e

        found = merge_areas(
            [
                [place for line in lines for place in self._places(line)]
                for lines in readings[monitor]
            ],
            find_all=True,
        )
        found.sort(key=lambda f: (-f.similarity, f.line_top, f.region.x))
        return [FindMatch(match_object=place.to_match(self._text)) for place in found]

    def _read(self, monitor: int | None) -> _Reading:
        """Capture the screen and read the lines of text in the search regions."""
        provider = PureActionsScreenshotProvider()
        frame = to_bgr(provider.capture(monitor=monitor))
        crops = crop_to_search_regions(frame, self._regions, provider, monitor)
        return [
            self._read_area(image, area.x if area else 0, area.y if area else 0)
            for image, area in crops
        ]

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
            )
            for line in lines
        ]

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


async def locate_text(target: TextTarget, monitor: int | None) -> ActionResult | None:
    """Locate a text target on a monitor.

    Args:
        target: Text to look for
        monitor: Monitor to search (None = all monitors)

    Returns:
        ActionResult with every occurrence, or None if the text is not on screen

    Raises:
        ValueError: If the target cannot be searched for
        VisualSearchError: If the screen could not be captured or read
    """
    matches = await TextSearch(target).find(monitor)
    if not matches:
        return None
    builder = ActionResultBuilder().with_success(True).with_monitor_index(monitor)
    for match in matches:
        builder.add_match(match)
    return builder.build()
