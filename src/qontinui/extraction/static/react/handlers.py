"""
Event handler extraction utilities.

This module extracts the handlers of onClick, onChange, onSubmit and the like, with
the state they change, the page they open and the requests they make.
"""

from pathlib import Path

from qontinui.extraction.models import EventHandler, StateVariable
from qontinui.extraction.static.typescript import FileParseResult, RequestInfo


def extract_event_handlers(
    parsed: FileParseResult,
    component_name: str,
    file_path: Path,
    state_variables: list[StateVariable],
) -> list[EventHandler]:
    """
    Extract onClick, onChange, onSubmit handlers.

    Detects:
    - Inline functions: onClick={() => ...}
    - Function references: onClick={handleClick}
    - Method calls: onClick={this.handleClick}

    Args:
        parsed: What the parser found in the file
        component_name: Name of the component
        file_path: Source file path
        state_variables: State variables of the component

    Returns:
        List of EventHandler objects. What a handler from another module or from a prop
        does is not known, so its effects are empty.
    """
    return [
        EventHandler(
            id=(
                f"{file_path}:{component_name}:{found.line}:{found.column}:"
                f"{found.event}:{found.name}"
            ),
            file_path=file_path,
            line_number=found.line,
            handler_name=found.name,
            event_type=found.event,
            trigger_element=found.element,
            state_changes=[
                var.id
                for var in state_variables
                if var.metadata.get("setter_name") in found.state_changes
            ],
            navigation=found.navigation,
            api_calls=[api_call_id(file_path, request) for request in found.requests],
            metadata={"component": component_name},
        )
        for found in parsed.event_handlers
        if found.component == component_name
    ]


def api_call_id(file_path: Path, request: RequestInfo) -> str:
    """Give the ID of the API call that a request is."""
    return f"{file_path}:{request.line}:{request.caller}:{request.url}"
