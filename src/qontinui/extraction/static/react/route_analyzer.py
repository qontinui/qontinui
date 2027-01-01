"""
Route Analyzer for React.

Handles route extraction and API call detection.
"""

from __future__ import annotations

import logging
from pathlib import Path

from qontinui.extraction.static.models import (
    APICallDefinition,
    APICallType,
    RouteDefinition,
    RouteType,
)
from qontinui.extraction.static.typescript import FileParseResult

from .handlers import api_call_id

logger = logging.getLogger(__name__)


class RouteAnalyzer:
    """Analyzer for extracting routes and API calls."""

    def __init__(self) -> None:
        """Initialize the route analyzer."""
        self.routes: list[RouteDefinition] = []
        self.api_calls: list[APICallDefinition] = []
        self.navigation_links: list[dict] = []

    def extract_routes(
        self, file_path: Path
    ) -> list[RouteDefinition]:
        """
        Extract route definitions (Next.js App Router, Pages Router, etc.).

        Args:
            file_path: Source file path

        Returns:
            List of RouteDefinition objects
        """
        routes: list[RouteDefinition] = []

        # Check if this is a Next.js page/route file
        path_str = str(file_path)

        # Next.js App Router: app/path/page.tsx
        if "/app/" in path_str and (
            path_str.endswith("page.tsx")
            or path_str.endswith("page.ts")
            or path_str.endswith("page.jsx")
            or path_str.endswith("page.js")
        ):
            route_path = self._extract_app_router_path(file_path)
            routes.append(
                RouteDefinition(
                    id=f"{file_path.stem}:{route_path}",
                    path=route_path,
                    file_path=file_path,
                    route_type=RouteType.PAGE,
                    metadata={"router": "app", "is_server_component": True},
                )
            )

        # Next.js Pages Router: pages/path.tsx
        elif (
            "/pages/" in path_str
            and not path_str.endswith("/_app.tsx")
            and not path_str.endswith("/_document.tsx")
        ):
            route_path = self._extract_pages_router_path(file_path)
            routes.append(
                RouteDefinition(
                    id=f"{file_path.stem}:{route_path}",
                    path=route_path,
                    file_path=file_path,
                    route_type=RouteType.PAGE,
                    metadata={"router": "pages"},
                )
            )

        self.routes.extend(routes)
        return routes

    def extract_api_calls(
        self, parsed: FileParseResult, file_path: Path
    ) -> list[APICallDefinition]:
        """
        Extract the fetch and axios calls of the file.

        Args:
            parsed: What the parser found in the file
            file_path: Source file path

        Returns:
            List of APICallDefinition objects. An endpoint that is no string is given as
            its source text, and a method that the code does not write out as None.
        """
        api_calls = [
            APICallDefinition(
                id=api_call_id(file_path, request),
                file_path=file_path,
                line_number=request.line,
                method=request.method,
                endpoint=request.url or "",
                call_type=(
                    APICallType.AXIOS if request.caller == "axios" else APICallType.FETCH
                ),
                metadata={"name": request.function},
            )
            for request in parsed.requests
        ]

        self.api_calls.extend(api_calls)
        return api_calls

    def extract_navigation_links(self, parsed: FileParseResult, file_path: Path) -> None:
        """
        Extract navigation links from parse result.

        Args:
            parsed: What the parser found in the file
            file_path: Source file path
        """
        for link in parsed.navigation_links:
            self.navigation_links.append(
                {
                    "type": link.type,
                    "target": link.target,
                    "line": link.line,
                    "component": link.component,
                    "file": str(file_path),
                }
            )

    def _extract_app_router_path(self, file_path: Path) -> str:
        """
        Extract route path from Next.js App Router file path.

        Args:
            file_path: File path

        Returns:
            Route path
        """
        path_str = str(file_path)
        app_index = path_str.rfind("/app/")

        if app_index == -1:
            return "/"

        # Get everything after /app/ and before /page.*
        route_part = path_str[app_index + 5 :]
        route_part = route_part.split("/page.")[0]

        # Convert to route path
        if not route_part:
            return "/"

        # Handle dynamic segments
        route_part = route_part.replace("[", ":").replace("]", "")

        return "/" + route_part

    def _extract_pages_router_path(self, file_path: Path) -> str:
        """
        Extract route path from Next.js Pages Router file path.

        Args:
            file_path: File path

        Returns:
            Route path
        """
        path_str = str(file_path)
        pages_index = path_str.rfind("/pages/")

        if pages_index == -1:
            return "/"

        # Get everything after /pages/
        route_part = path_str[pages_index + 7 :]

        # Remove file extension
        for ext in [".tsx", ".ts", ".jsx", ".js"]:
            if route_part.endswith(ext):
                route_part = route_part[: -len(ext)]
                break

        # Handle index files
        if route_part.endswith("/index"):
            route_part = route_part[:-6]

        # Convert to route path
        if not route_part:
            return "/"

        # Handle dynamic segments
        route_part = route_part.replace("[", ":").replace("]", "")

        return "/" + route_part

    def get_routes(self) -> list[RouteDefinition]:
        """Get all extracted routes."""
        return self.routes

    def get_api_calls(self) -> list[APICallDefinition]:
        """Get all extracted API calls."""
        return self.api_calls

    def get_navigation_links(self) -> list[dict]:
        """Get all extracted navigation links."""
        return self.navigation_links

    def reset(self) -> None:
        """Reset the analyzer state."""
        self.routes = []
        self.api_calls = []
        self.navigation_links = []
