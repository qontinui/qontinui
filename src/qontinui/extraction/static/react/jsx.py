"""
JSX conditional rendering extraction utilities.

This module extracts conditional rendering patterns from JSX:
- Logical AND: {condition && <Component />}
- Ternary: {condition ? <A /> : <B />}
- Early returns: if (condition) return <Component />
- Switch statements
"""

from pathlib import Path

from qontinui.extraction.models import ConditionalPattern, ConditionalRender, StateVariable
from qontinui.extraction.static.typescript import FileParseResult


def extract_conditional_renders(
    parsed: FileParseResult,
    component_name: str,
    file_path: Path,
    state_variables: list[StateVariable],
) -> list[ConditionalRender]:
    """
    Extract what a component renders only under a condition.

    Args:
        parsed: What the parser found in the file
        component_name: Name of the component
        file_path: Source file path
        state_variables: State variables of the component

    Returns:
        One ConditionalRender per pattern, and one per case of a switch statement. Its
        `controlling_variables` are those of the given variables that its condition names.
    """
    return [
        ConditionalRender(
            id=f"{file_path}:{component_name}:{found.line}:{found.column}",
            file_path=file_path,
            line_number=found.line,
            condition=found.condition,
            controlling_variables=[
                var.id for var in state_variables if var.name in found.variables
            ],
            renders_when_true=found.renders_true or found.renders,
            renders_when_false=found.renders_false,
            pattern_type=ConditionalPattern[found.pattern],
            metadata={"component": component_name},
        )
        for found in parsed.conditional_renders
        if found.component == component_name
    ]
