"""What the App Router and the Pages Router read from files in the same way."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from qontinui.extraction.models.static import RouteParam
from qontinui.extraction.static.typescript import FileParseResult, FunctionInfo

_EXTENSIONS = {".tsx", ".ts", ".jsx", ".js"}

# [id], [...slug] and [[...slug]]
_DYNAMIC_SEGMENT = re.compile(
    r"\[\[\.\.\.(?P<optional>[^\]]+)\]\]|\[\.\.\.(?P<catch_all>[^\]]+)\]|\[(?P<single>[^\]]+)\]"
)


def source_files(directory: Path) -> Iterator[Path]:
    """Give the source files under a directory in a stable order, without .d.ts files."""
    for path in sorted(directory.rglob("*")):
        if path.name.endswith(".d.ts"):
            continue
        if path.suffix in _EXTENSIONS and path.is_file():
            yield path


def route_params(segments: Iterable[str]) -> list[RouteParam]:
    """Give the parameters that the segments of a route path declare."""
    params = []
    for segment in segments:
        match = _DYNAMIC_SEGMENT.fullmatch(segment)
        if match is None:
            continue
        optional, catch_all, single = match.group("optional", "catch_all", "single")
        params.append(
            RouteParam(
                name=optional or catch_all or single,
                optional=optional is not None,
                catch_all=single is None,
            )
        )
    return params


def default_component_id(file_path: Path, parse_results: dict[Path, FileParseResult]) -> str | None:
    """Give the ID of the component that a file exports by default, if it defines one."""
    result = parse_results.get(file_path)
    if result is None:
        return None
    for export in result.exports:
        if export.type == "default" and export.component:
            return f"{file_path}:{export.component}"
    return None


def function_metadata(function: FunctionInfo | None) -> dict:
    """
    Describe a function that runs on the server.

    Every value is None when the file does not show the function, as when it comes
    from another module or is the result of a call.
    """
    if function is None:
        return {"is_async": None, "parameters": None, "requests": None}
    return {
        "is_async": function.is_async,
        "parameters": function.parameters,
        "requests": [
            {
                "caller": request.caller,
                "method": request.method,
                "url": request.url,
                "line": request.line,
            }
            for request in function.requests
        ],
    }
