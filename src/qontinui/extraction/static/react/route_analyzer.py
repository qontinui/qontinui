"""
Route Analyzer for React.

Finds API calls and the links between pages.
"""

from __future__ import annotations

from pathlib import Path

from qontinui.extraction.static.models import (
    APICallDefinition,
    APICallType,
    RouteDefinition,
)
from qontinui.extraction.static.typescript import FileParseResult

from .handlers import api_call_id


class RouteAnalyzer:
    """Analyzer for API calls and links. A framework on top of React adds the routes."""

    def __init__(self) -> None:
        """Initialize the route analyzer."""
        self.routes: list[RouteDefinition] = []
        self.api_calls: list[APICallDefinition] = []
        self.navigation_links: list[dict] = []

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
