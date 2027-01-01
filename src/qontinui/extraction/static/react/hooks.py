"""
React hooks extraction utilities.

This module provides functions to extract state variables from React hooks including:
- useState
- useReducer
- useContext
- Custom hooks (useQuery, useSelector, etc.)
"""

from pathlib import Path

from qontinui.extraction.models import StateScope, StateSourceType, StateVariable
from qontinui.extraction.static.typescript import FileParseResult

_STATE_HOOKS = {"useState", "useReducer", "useContext"}

# What these give is no state: a value computed from it, a reference or a function
_STATELESS_HOOKS = {
    "useCallback",
    "useDispatch",
    "useId",
    "useMemo",
    "useNavigate",
    "useRef",
    "useRouter",
}


def extract_react_state(
    parsed: FileParseResult, component_name: str, file_path: Path
) -> list[StateVariable]:
    """
    Extract the state of useState, useReducer and useContext.

    Patterns detected:
    - const [count, setCount] = useState(0)
    - const [state, dispatch] = useReducer(reducer, initialState)
    - const context = useContext(MyContext)
    - const { user, setUser } = useContext(AuthContext)

    Args:
        parsed: What the parser found in the file
        component_name: Name of the component that calls the hooks
        file_path: Source file path

    Returns:
        One variable per name that holds state. `metadata["setter_name"]` is the function
        that changes it, if the code names one.
    """
    state_vars: list[StateVariable] = []

    for found in parsed.state_variables:
        if found.component != component_name or found.hook not in _STATE_HOOKS or not found.name:
            continue
        is_context = found.hook == "useContext"
        initial_value: str | bool | None = found.initial_value
        if found.type == "boolean":
            initial_value = found.initial_value == "true"
        metadata = {"component": component_name}
        if found.setter:
            metadata["setter_name"] = found.setter
        if found.context:
            metadata["context"] = found.context
        state_vars.append(
            StateVariable(
                id=f"{file_path}:{component_name}:{found.name}",
                name=found.name,
                file_path=file_path,
                line_number=found.line,
                value_type=None if found.type == "unknown" else found.type,
                initial_value=initial_value,
                source_type=StateSourceType.CONTEXT if is_context else StateSourceType.HOOK,
                source_name=found.context or found.hook,
                scope=StateScope.CONTEXT if is_context else StateScope.LOCAL,
                metadata=metadata,
            )
        )

    return state_vars


def extract_custom_hooks(
    parsed: FileParseResult, component_name: str, file_path: Path
) -> list[StateVariable]:
    """
    Extract state from custom hooks (useQuery, useSelector, etc.).

    Patterns detected:
    - const { data, isLoading } = useQuery(...)
    - const user = useSelector(selectUser)
    - const [state, actions] = useCustomHook()

    Args:
        parsed: What the parser found in the file
        component_name: Name of the component that calls the hooks
        file_path: Source file path

    Returns:
        One variable per name that the result is assigned to
    """
    state_vars: list[StateVariable] = []

    for call in parsed.hook_calls:
        if call.component != component_name or call.hook in _STATE_HOOKS | _STATELESS_HOOKS:
            continue
        for name in [call.name, *call.elements, *(prop.name for prop in call.properties)]:
            if not name:
                continue
            state_vars.append(
                StateVariable(
                    id=f"{file_path}:{component_name}:{name}",
                    name=name,
                    file_path=file_path,
                    line_number=call.line,
                    source_type=StateSourceType.HOOK,
                    source_name=call.hook,
                    scope=StateScope.LOCAL,
                    metadata={"component": component_name, "library": call.source},
                )
            )

    return state_vars
