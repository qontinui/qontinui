"""The library has no search options model of its own."""

import qontinui_schemas.config.models.search as schemas

from qontinui.config import models


def test_the_search_options_are_those_of_the_schemas():
    names = [
        "MatchAdjustment",
        "PatternOptions",
        "PollingConfig",
        "SearchOptions",
        "SearchStrategy",
        "TextSearchOptions",
    ]
    assert [n for n in names if getattr(models, n) is not getattr(schemas, n)] == []
