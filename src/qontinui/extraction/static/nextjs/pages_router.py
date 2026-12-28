"""
Pages Router (pages/) extraction for Next.js.

Handles the traditional Pages Router including:
- Index routes (index.tsx)
- Dynamic routes: [id].tsx, [...slug].tsx, [[...slug]].tsx
- API routes: pages/api/
- Data fetching: getServerSideProps, getStaticProps
"""

from __future__ import annotations

from pathlib import Path

from qontinui.extraction.models.static import (
    APICallDefinition,
    APICallType,
    RouteDefinition,
    RouteType,
)
from qontinui.extraction.static.typescript import FileParseResult

from .source_files import default_component_id, function_metadata, route_params, source_files


def extract_pages_routes(
    pages_dir: Path, parse_results: dict[Path, FileParseResult]
) -> list[RouteDefinition]:
    """
    Extract routes from pages/ directory structure.

    Handles:
    - Index routes (index.tsx)
    - Dynamic routes: [id].tsx, [...slug].tsx, [[...slug]].tsx
    - API routes: pages/api/

    _app.tsx, _document.tsx and _error.tsx are not routes.

    Args:
        pages_dir: Path to the pages/ directory
        parse_results: What the parser found, by file

    Returns:
        List of route definitions
    """
    routes: list[RouteDefinition] = []

    for file_path in source_files(pages_dir):
        if file_path.name.startswith("_"):
            continue

        is_api = _is_api_route(file_path, pages_dir)
        route_path = _pages_file_to_route(file_path, pages_dir)
        routes.append(
            RouteDefinition(
                id=f"pages:{file_path.relative_to(pages_dir).as_posix()}",
                path=route_path,
                file_path=file_path,
                route_type=RouteType.API if is_api else RouteType.PAGE,
                params=route_params(route_path.split("/")),
                component=(None if is_api else default_component_id(file_path, parse_results)),
                metadata={
                    "router": "pages",
                    "relative_path": file_path.relative_to(pages_dir).as_posix(),
                    "is_server_component": False,
                },
            )
        )

    return routes


def extract_get_server_side_props(
    pages_dir: Path, parse_results: dict[Path, FileParseResult]
) -> list[APICallDefinition]:
    """
    Extract getServerSideProps data fetching.

    getServerSideProps runs on the server on every request.

    Args:
        pages_dir: Path to the pages/ directory
        parse_results: What the parser found, by file

    Returns:
        One definition per page that exports the function. See _data_functions.
    """
    return _data_functions("getServerSideProps", "request", pages_dir, parse_results)


def extract_get_static_props(
    pages_dir: Path, parse_results: dict[Path, FileParseResult]
) -> list[APICallDefinition]:
    """
    Extract getStaticProps data fetching.

    getStaticProps runs at build time to pre-render pages.

    Args:
        pages_dir: Path to the pages/ directory
        parse_results: What the parser found, by file

    Returns:
        One definition per page that exports the function. See _data_functions.
    """
    return _data_functions("getStaticProps", "build", pages_dir, parse_results)


def _data_functions(
    name: str,
    runs_at: str,
    pages_dir: Path,
    parse_results: dict[Path, FileParseResult],
) -> list[APICallDefinition]:
    """
    Find the pages that export a data fetching function.

    The endpoint is the route of the page that gets the data. The metadata lists the
    requests that the function makes and the props that it returns; both are None when
    the page does not show the function, as when it comes from another module, which
    `metadata["source"]` then names. An `export * from` is not looked at: Next.js
    refuses it in a page.
    """
    calls: list[APICallDefinition] = []

    for file_path, result in parse_results.items():
        if not file_path.is_relative_to(pages_dir) or _is_api_route(file_path, pages_dir):
            continue
        for export in result.exports:
            if export.name != name or export.is_type:
                continue
            function = export.function
            line = function.line if function else export.line
            calls.append(
                APICallDefinition(
                    id=f"{file_path}:{line}:{name}",
                    file_path=file_path,
                    line_number=line,
                    method="GET",
                    endpoint=_pages_file_to_route(file_path, pages_dir),
                    call_type=APICallType.PAGE_DATA,
                    metadata={
                        "framework": "nextjs",
                        "name": name,
                        "runs_at": runs_at,
                        "source": export.source,
                        "returned_props": function.returned_props if function else None,
                        **function_metadata(function),
                    },
                )
            )

    return calls


def _is_api_route(file_path: Path, pages_dir: Path) -> bool:
    """Whether a file is in the pages/api/ directory, or is pages/api.ts itself."""
    return _pages_file_to_route(file_path, pages_dir).split("/")[1] == "api"


def _pages_file_to_route(file_path: Path, pages_dir: Path) -> str:
    """
    Convert pages/ file path to route path.

    Examples:
    - pages/index.tsx -> /
    - pages/about.tsx -> /about
    - pages/users/[id].tsx -> /users/[id]
    - pages/blog/[...slug].tsx -> /blog/[...slug]
    - pages/api/users.ts -> /api/users

    Args:
        file_path: Path to the file
        pages_dir: Path to the pages/ directory

    Returns:
        Route path string
    """
    relative_path = file_path.relative_to(pages_dir)
    parts = [*relative_path.parts[:-1], file_path.stem]
    if parts[-1] == "index":
        parts.pop()
    return "/" + "/".join(parts)
