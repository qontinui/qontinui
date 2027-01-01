"""
Next.js static code analyzer.

Extends ReactStaticAnalyzer with Next.js specific features including:
- App Router (app/) and Pages Router (pages/), alone or side by side
- Server Components and Server Actions
- File-system based routing
- Data fetching functions and routing hooks
"""

from __future__ import annotations

from pathlib import Path

from qontinui.extraction.config import FrameworkType
from qontinui.extraction.models.static import RouteType
from qontinui.extraction.static.models import StaticAnalysisResult, StaticConfig
from qontinui.extraction.static.react.analyzer import ReactStaticAnalyzer

from .app_router import (
    HTTP_METHODS,
    extract_app_routes,
    extract_server_actions,
    extract_server_components,
)
from .hooks import (
    extract_use_params,
    extract_use_pathname,
    extract_use_router,
    extract_use_search_params,
)
from .pages_router import (
    extract_get_server_side_props,
    extract_get_static_props,
    extract_pages_routes,
)


class NextJSStaticAnalyzer(ReactStaticAnalyzer):
    """
    Extended React analyzer with Next.js specific features.

    Handles both App Router (app/) and Pages Router (pages/).
    """

    async def analyze(self, config: StaticConfig) -> StaticAnalysisResult:
        """Analyze a Next.js project, with what its configuration says about its URLs."""
        result = await super().analyze(config)
        await self._read_next_config(config.source_root, result)
        return result

    async def _read_next_config(self, source_root: Path, result: StaticAnalysisResult) -> None:
        """Read the base path and the locales, and warn of those that the file computes."""
        # Next.js reads the first of these that exists
        files = [source_root / f"next.config.{suffix}" for suffix in ("js", "mjs", "ts")]
        file = next((file for file in files if file.is_file()), None)
        if file is None:
            return
        assert self.parser is not None  # Created by the analysis
        parsed = await self.parser.parse_files(
            [file], extract=[], settings=["basePath", "i18n.locales"]
        )
        [found] = parsed.files.values()
        if found.error:
            self._warn(f"{file} was not parsed: {found.error}")
            return
        result.base_path = (found.settings.get("basePath") or "").rstrip("/")
        result.locales = found.settings.get("i18n.locales") or []
        if found.computed_settings:
            self._warn(
                f"{file} does not show the value of {' and '.join(found.computed_settings)}. "
                "Pages whose URL begins with it may not be matched to their routes."
            )

    def _add_framework_results(self, config: StaticConfig) -> None:
        """
        Add what the conventions of Next.js say about the parsed files.

        The routes come from the file system, so they replace those that the React
        analyzer reads from the path of each file.
        """
        router_root = _find_router_root(config.source_root)
        app_dir = router_root / "app"
        pages_dir = router_root / "pages"
        parsed = self._parse_results

        app_routes = extract_app_routes(app_dir, parsed)
        routes = app_routes + extract_pages_routes(pages_dir, parsed)
        if not config.analyze_api_routes:
            routes = [route for route in routes if route.route_type != RouteType.API]
        self.route_analyzer.routes = routes

        components = self.component_analyzer.components
        # The functions of a route handler are named as components are, but are none
        handlers = {
            route.file_path
            for route in app_routes
            if route.route_type == RouteType.API
        }
        components[:] = [
            c
            for c in components
            if c.file_path not in handlers or c.name not in HTTP_METHODS
        ]
        if config.analyze_server_components:
            server_components = {
                component.id: component for component in extract_server_components(app_dir, parsed)
            }
            components[:] = [server_components.get(c.id, c) for c in components]

        page_paths = {route.component: route.path for route in routes if route.is_page}
        for component in components:
            component.route_path = page_paths.get(component.id)
        for visibility in self.state_analyzer.visibility_states:
            visibility.parent_route = page_paths.get(visibility.parent_component)

        for file_path, result in parsed.items():
            with self._only_this_file(file_path):
                file = {file_path: result}
                self.route_analyzer.api_calls += [
                    *extract_server_actions(file),
                    *extract_get_server_side_props(pages_dir, file),
                    *extract_get_static_props(pages_dir, file),
                ]
                route_state = [
                    *extract_use_router(file),
                    *extract_use_search_params(file),
                    *extract_use_pathname(file),
                    *extract_use_params(file),
                ]
                # The React analyzer takes them for the state of any custom hook
                ids = {variable.id for variable in route_state}
                variables = self.state_analyzer.state_variables
                variables[:] = [v for v in variables if v.id not in ids] + route_state

    @classmethod
    def supports_framework(cls, framework: FrameworkType) -> bool:
        """Check if this analyzer supports Next.js."""
        # Support both enum naming conventions (NEXT_JS from config, NEXT from base)
        framework_value = framework.value if hasattr(framework, "value") else str(framework)
        return framework_value in ("next_js", "next")


def _find_router_root(source_root: Path) -> Path:
    """
    Find the directory that holds app/ and pages/.

    As in Next.js, src/ counts only when neither directory is in the project root.
    """
    if (source_root / "app").is_dir() or (source_root / "pages").is_dir():
        return source_root
    return source_root / "src"
