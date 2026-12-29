"""
App Router (app/) extraction for Next.js 13+.

Handles the App Router file-system based routing including:
- page.tsx, layout.tsx, loading.tsx, error.tsx, not-found.tsx
- Dynamic routes: [id], [...slug], [[...slug]]
- Route groups: (group)
- Parallel routes: @modal
- Intercepting routes: (.)photo, (..)photo, (...)photo
- Route handlers: route.ts
- Server Components and Server Actions
"""

from __future__ import annotations

import re
from pathlib import Path

from qontinui.extraction.models.static import (
    APICallDefinition,
    APICallType,
    ComponentDefinition,
    ComponentType,
    RouteDefinition,
    RouteType,
)
from qontinui.extraction.static.typescript import FileParseResult, FunctionInfo

from .source_files import default_component_id, function_metadata, route_params, source_files

# Next.js App Router special file names
SPECIAL_FILES = {
    "page",
    "layout",
    "loading",
    "error",
    "not-found",
    "template",
    "default",
}

# What a route handler can export; other exports of its file are settings
HTTP_METHODS = {"GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"}

ROUTE_GROUP_PATTERN = re.compile(r"\([^)]+\)")

# (.)photo, (..)photo, (..)(..)photo and (...)photo
INTERCEPTION_PATTERN = re.compile(r"(?P<marker>\(\.\)|(?:\(\.\.\))+|\(\.\.\.\))(?P<segment>.+)")


def extract_app_routes(
    app_dir: Path, parse_results: dict[Path, FileParseResult]
) -> list[RouteDefinition]:
    """
    Extract routes from app/ directory structure.

    Handles:
    - page.tsx files
    - layout.tsx files
    - loading.tsx files
    - error.tsx files
    - not-found.tsx files
    - Dynamic routes: [id], [...slug], [[...slug]]
    - Route groups: (group)
    - Parallel routes: @modal
    - Intercepting routes: (.)photo
    - Route handlers: route.ts

    Args:
        app_dir: Path to the app/ directory
        parse_results: What the parser found, by file

    Returns:
        List of route definitions. In their metadata:
        - `slots` are the parallel slots that a route is in, such as "modal".
        - `beside_page` is whether a page in a slot shows beside another page of the same
          path. Of pages that are all in slots, the first one stands for the path. A
          catch-all in a slot, such as `@modal/[...rest]`, never stands for a path, even
          if there is no page outside the slots.
        - `intercepts` is the path that an intercepting route takes over, and None for
          any other. It is also the path of the route.
        - `methods` are the HTTP methods of a route handler, and None for another route
          or if the file does not name them all.
        - `is_server_component` is None for a file that was not parsed.
    """
    routes: list[RouteDefinition] = []

    for file_path in source_files(app_dir):
        special_file = file_path.stem
        relative_path = file_path.relative_to(app_dir)
        is_handler = special_file == "route"
        if special_file not in SPECIAL_FILES and not is_handler or _is_private(relative_path):
            continue

        folders = relative_path.parts[:-1]
        is_intercepting = any(INTERCEPTION_PATTERN.fullmatch(folder) for folder in folders)
        route_path = parse_route_path(file_path, app_dir)
        result = parse_results.get(file_path)
        route_type = RouteType.LAYOUT if special_file == "layout" else RouteType.PAGE
        routes.append(
            RouteDefinition(
                id=f"app:{relative_path.as_posix()}",
                path=route_path,
                file_path=file_path,
                route_type=RouteType.API if is_handler else route_type,
                params=route_params(route_path.split("/")),
                component=(None if is_handler else default_component_id(file_path, parse_results)),
                metadata={
                    "router": "app",
                    "relative_path": relative_path.as_posix(),
                    "special_file": special_file,
                    "slots": [folder[1:] for folder in folders if folder.startswith("@")],
                    "intercepts": route_path if is_intercepting else None,
                    "methods": _handler_methods(result) if is_handler else None,
                    "is_server_component": (
                        None if result is None else not is_handler and _is_server_module(result)
                    ),
                },
            )
        )

    pages = [
        route
        for route in routes
        if route.metadata["special_file"] == "page" and not route.metadata["intercepts"]
    ]
    paths: set[str] = set()
    for page in sorted(pages, key=lambda page: bool(page.metadata["slots"])):
        is_catch_all = page.path.rpartition("/")[2].startswith(("[...", "[[..."))
        page.metadata["beside_page"] = bool(page.metadata["slots"]) and (
            is_catch_all or page.path in paths
        )
        paths.add(page.path)

    return routes


def extract_server_components(
    app_dir: Path, parse_results: dict[Path, FileParseResult]
) -> list[ComponentDefinition]:
    """
    Extract the components in app/ that render on the server.

    Components there are Server Components unless their file has the 'use client'
    directive. A file without it that only client files import is rendered on the
    client too; this function does not follow imports, so it gives those as well.

    Args:
        app_dir: Path to the app/ directory
        parse_results: What the parser found, by file

    Returns:
        List of server component definitions
    """
    components: list[ComponentDefinition] = []

    for file_path, result in parse_results.items():
        # A route handler exports functions named GET or POST, which are no components
        if not file_path.is_relative_to(app_dir) or file_path.stem == "route":
            continue
        if not _is_server_module(result):
            continue

        default_id = default_component_id(file_path, parse_results)
        for component in result.components:
            component_id = f"{file_path}:{component.name}"
            components.append(
                ComponentDefinition(
                    id=component_id,
                    name=component.name,
                    file_path=file_path,
                    line_number=component.line,
                    component_type=ComponentType.SERVER,
                    framework="nextjs",
                    child_components=component.children,
                    props={prop.name: "any" for prop in component.props},
                    metadata={
                        "router": "app",
                        "type": "server_component",
                        "is_default_export": component_id == default_id,
                    },
                )
            )

    return components


def extract_server_actions(
    parse_results: dict[Path, FileParseResult],
) -> list[APICallDefinition]:
    """
    Extract 'use server' functions (Server Actions).

    Server Actions are async functions that client components can call. The directive
    is either at the top of a file, where it covers everything the file exports, or
    in the body of one function.

    Args:
        parse_results: What the parser found, by file

    Returns:
        List of server action definitions. `metadata["name"]` is None for an
        anonymous function.

    Raises:
        NotImplementedError: If a 'use server' file has an `export * from`, whose
            names the parser cannot give. Next.js does not build such a file.
    """
    actions: list[APICallDefinition] = []

    for file_path, result in parse_results.items():
        seen: set[tuple[int, int]] = set()

        if "use server" in result.directives:
            for export in result.exports:
                if export.is_type:
                    continue
                if export.type == "all":
                    raise NotImplementedError(
                        f"{file_path}:{export.line}: `export * from '{export.source}'` "
                        "in a 'use server' file is not supported"
                    )
                if export.function is not None:
                    seen.add((export.function.line, export.function.column))
                actions.append(
                    _server_action(
                        file_path,
                        name=export.name,
                        line=export.function.line if export.function else export.line,
                        function=export.function,
                        source=export.source,
                    )
                )

        for inline in result.directive_functions:
            function = inline.function
            if "use server" in inline.directives and (function.line, function.column) not in seen:
                actions.append(_server_action(file_path, inline.name, function.line, function))

    return actions


def parse_route_path(file_path: Path, app_dir: Path) -> str:
    """
    Convert file path to route path.

    Examples:
    - app/page.tsx -> /
    - app/about/page.tsx -> /about
    - app/users/[id]/page.tsx -> /users/[id]
    - app/blog/[...slug]/page.tsx -> /blog/[...slug]
    - app/(marketing)/about/page.tsx -> /about (route groups ignored)
    - app/@modal/login/page.tsx -> /login (parallel slots ignored)
    - app/feed/(.)photo/page.tsx -> /feed/photo (the path that it intercepts)
    - app/feed/(..)photo/page.tsx -> /photo
    - app/feed/likes/(...)photo/page.tsx -> /photo

    Args:
        file_path: Path to the file
        app_dir: Path to the app/ directory

    Returns:
        Route path string
    """
    segments: list[str] = []
    for folder in file_path.relative_to(app_dir).parts[:-1]:
        if folder.startswith("@") or ROUTE_GROUP_PATTERN.fullmatch(folder):
            continue
        if match := INTERCEPTION_PATTERN.fullmatch(folder):
            marker, folder = match.group("marker", "segment")
            if marker == "(...)":
                segments = []
            else:
                levels_up = marker.count("(..)")
                segments = segments[: max(0, len(segments) - levels_up)]
        segments.append(folder)
    return "/" + "/".join(segments)


def _handler_methods(result: FileParseResult | None) -> list[str] | None:
    """Give the HTTP methods that a route handler exports a function for."""
    if result is None or any(export.type == "all" for export in result.exports):
        return None
    return [
        export.name
        for export in result.exports
        if export.name in HTTP_METHODS and export.type == "named" and not export.is_type
    ]


def _server_action(
    file_path: Path,
    name: str | None,
    line: int,
    function: FunctionInfo | None,
    source: str | None = None,
) -> APICallDefinition:
    column = function.column if function else 0
    return APICallDefinition(
        id=f"{file_path}:{line}:{name or f'anonymous_{column}'}",
        file_path=file_path,
        line_number=line,
        method="POST",
        endpoint="",  # The browser posts to the page it is on; an action has no address
        call_type=APICallType.SERVER_ACTION,
        metadata={
            "framework": "nextjs",
            "name": name,
            "source": source,
            **function_metadata(function),
        },
    )


def _is_server_module(result: FileParseResult) -> bool:
    return "use client" not in result.directives


def _is_private(relative_path: Path) -> bool:
    """Whether a folder on the way starts with "_", which keeps it out of routing."""
    return any(part.startswith("_") for part in relative_path.parts[:-1])
