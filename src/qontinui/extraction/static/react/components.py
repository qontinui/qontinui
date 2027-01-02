"""
Component extraction utilities.

This module provides functions to extract React components:
- Function components
- Class components
"""

from pathlib import Path

from qontinui.extraction.models import ComponentCategory, ComponentDefinition, ComponentType
from qontinui.extraction.static.typescript import FileParseResult


def extract_components(parsed: FileParseResult, file_path: Path) -> list[ComponentDefinition]:
    """
    Extract function and class component definitions.

    Detects:
    - Function declarations: function MyComponent() { ... }
    - Arrow functions: const MyComponent = () => { ... }
    - Classes: class MyComponent extends React.Component { ... }

    Args:
        parsed: What the parser found in the file
        file_path: Source file path

    Returns:
        List of ComponentDefinition objects
    """
    return [
        ComponentDefinition(
            id=f"{file_path}:{found.name}",
            name=found.name,
            file_path=file_path,
            line_number=found.line,
            component_type=(
                ComponentType.CLASS if found.type == "class" else ComponentType.FUNCTION
            ),
            framework="react",
            props={prop.name: "any" for prop in found.props},
            child_components=found.children,
            metadata=(
                {"type": "class_component", "extends": found.extends}
                if found.type == "class"
                else {"type": f"{found.type}_component", "returns_jsx": found.returns_jsx}
            ),
        )
        for found in parsed.components
    ]


def classify_component(component: ComponentDefinition, source_root: Path) -> ComponentCategory:
    """
    Classify a component as either a STATE (page-level) or WIDGET (UI element).

    Classification heuristics:
    1. Page-level components (STATE):
       - Located in app/*/page.tsx or pages/*.tsx (Next.js routes)
       - Have names like *Page, *Screen, *View
       - Are default exports from route files
       - Have an associated route_path

    2. UI components (WIDGET):
       - Located in components/ directories
       - Have names like Button, Card, Input, Nav*, *Icon, *Link
       - Are reusable UI elements
       - Don't have associated routes

    Args:
        component: ComponentDefinition to classify
        source_root: The root of the project. Folders above it say nothing.

    Returns:
        ComponentCategory.STATE or ComponentCategory.WIDGET
    """
    file_path_str = f"/{component.file_path.relative_to(source_root).as_posix()}"
    name = component.name

    # 1. Check if component has an associated route - strong indicator of STATE
    if component.route_path is not None:
        return ComponentCategory.STATE

    # 2. Check file path for Next.js route patterns
    # Next.js App Router: app/*/page.tsx
    if "/app/" in file_path_str and (
        file_path_str.endswith("/page.tsx")
        or file_path_str.endswith("/page.ts")
        or file_path_str.endswith("/page.jsx")
        or file_path_str.endswith("/page.js")
    ):
        return ComponentCategory.STATE

    # Next.js Pages Router: pages/*.tsx (but not _app, _document, _error)
    if "/pages/" in file_path_str and not any(
        special in file_path_str for special in ["/_app.", "/_document.", "/_error."]
    ):
        # Exclude components in pages/components or pages/api
        if "/components/" not in file_path_str and "/api/" not in file_path_str:
            return ComponentCategory.STATE

    # 3. Check component name patterns for page-level components
    page_suffixes = ["Page", "Screen", "View", "Route", "Layout"]
    if any(name.endswith(suffix) for suffix in page_suffixes):
        # Additional check: not in components directory
        if "/components/" not in file_path_str:
            return ComponentCategory.STATE

    # 4. Check if component is in a components directory - strong indicator of WIDGET
    if "/components/" in file_path_str or "/ui/" in file_path_str:
        return ComponentCategory.WIDGET

    # 5. Check component name patterns for UI widgets
    widget_prefixes = [
        "Button",
        "Input",
        "Card",
        "Modal",
        "Dialog",
        "Form",
        "Nav",
        "Menu",
    ]
    widget_suffixes = [
        "Button",
        "Input",
        "Icon",
        "Link",
        "Card",
        "Modal",
        "Dialog",
        "Menu",
    ]
    widget_keywords = [
        "Header",
        "Footer",
        "Sidebar",
        "Navbar",
        "Toggle",
        "Switch",
        "Slider",
    ]

    if any(name.startswith(prefix) for prefix in widget_prefixes):
        return ComponentCategory.WIDGET
    if any(name.endswith(suffix) for suffix in widget_suffixes):
        return ComponentCategory.WIDGET
    if any(keyword in name for keyword in widget_keywords):
        return ComponentCategory.WIDGET

    # 6. Default heuristic: if it's in src/app or src/pages and not explicitly a widget, likely STATE
    if (
        "/app/" in file_path_str or "/pages/" in file_path_str
    ) and "/components/" not in file_path_str:
        return ComponentCategory.STATE

    # 7. Default to WIDGET (most components are reusable UI elements)
    return ComponentCategory.WIDGET


def classify_components(components: list[ComponentDefinition], source_root: Path) -> None:
    """
    Classify all components in place, updating their category field.

    This function mutates the components list by setting the category field
    on each ComponentDefinition.

    Args:
        components: List of ComponentDefinition objects to classify
    """
    for component in components:
        component.category = classify_component(component, source_root)
