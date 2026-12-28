"""
Next.js specific hooks extraction.

Extracts the route state that components read with the hooks of Next.js:
- useRouter (Pages Router)
- useSearchParams (App Router)
- usePathname (App Router)
- useParams (App Router)

A hook counts only when it is imported from Next.js: other libraries, such as React
Router, export hooks of the same names.
"""

from __future__ import annotations

from pathlib import Path

from qontinui.extraction.models.static import StateScope, StateSourceType, StateVariable
from qontinui.extraction.static.typescript import FileParseResult, HookCallInfo

_SEARCH_PARAM_READERS = {"get", "getAll", "has"}


def extract_use_router(
    parse_results: dict[Path, FileParseResult],
) -> list[StateVariable]:
    """
    Extract useRouter state (pathname, query, isReady).

    The hook of `next/router` gives route state. The one of `next/navigation` has the
    same name, but it only navigates, so it is no state.

    Example:
    ```typescript
    const router = useRouter()
    const { pathname, query, isReady } = router
    ```

    Args:
        parse_results: What the parser found, by file

    Returns:
        One variable per call, or one per name that the call is destructured into.
        `metadata["members"]` lists what the code reads from the router.
    """
    return _route_state(
        parse_results,
        hook="useRouter",
        sources={"next/router", "next/compat/router"},
        router="pages",
        value_type="NextRouter",
    )


def extract_use_search_params(
    parse_results: dict[Path, FileParseResult],
) -> list[StateVariable]:
    """
    Extract useSearchParams state.

    Example:
    ```typescript
    const searchParams = useSearchParams()
    const search = searchParams.get('search')
    ```

    Args:
        parse_results: What the parser found, by file

    Returns:
        One variable per call. `metadata["keys"]` lists the search parameters that the
        code names when it reads them.
    """
    return _route_state(
        parse_results,
        hook="useSearchParams",
        sources={"next/navigation"},
        router="app",
        value_type="ReadonlyURLSearchParams",
    )


def extract_use_pathname(
    parse_results: dict[Path, FileParseResult],
) -> list[StateVariable]:
    """
    Extract usePathname state.

    Example:
    ```typescript
    const pathname = usePathname()
    ```

    Args:
        parse_results: What the parser found, by file

    Returns:
        One variable per call
    """
    return _route_state(
        parse_results,
        hook="usePathname",
        sources={"next/navigation"},
        router="app",
        value_type="string",
    )


def extract_use_params(
    parse_results: dict[Path, FileParseResult],
) -> list[StateVariable]:
    """
    Extract useParams state.

    Example:
    ```typescript
    const params = useParams()
    const { id } = params
    ```

    Args:
        parse_results: What the parser found, by file

    Returns:
        One variable per call, or one per name that the call is destructured into.
        `metadata["members"]` lists the route parameters that the code reads.
    """
    return _route_state(
        parse_results,
        hook="useParams",
        sources={"next/navigation"},
        router="app",
        value_type="object",
    )


def _route_state(
    parse_results: dict[Path, FileParseResult],
    hook: str,
    sources: set[str],
    router: str,
    value_type: str,
) -> list[StateVariable]:
    variables: list[StateVariable] = []

    for file_path, result in parse_results.items():
        for call in result.hook_calls:
            if call.hook != hook or call.source not in sources:
                continue
            metadata = {
                "framework": "nextjs",
                "router": router,
                "library": call.source,
                "component": call.component,
            }
            if call.properties:
                for prop in call.properties:
                    name = prop.name or prop.property or hook
                    variables.append(
                        _variable(file_path, call, name, {**metadata, "property": prop.property})
                    )
                continue

            metadata["members"] = list(dict.fromkeys(use.member for use in call.uses))
            if hook == "useSearchParams":
                metadata["keys"] = list(
                    dict.fromkeys(
                        use.argument
                        for use in call.uses
                        if use.member in _SEARCH_PARAM_READERS and use.argument
                    )
                )
            variable = _variable(file_path, call, call.name or hook, metadata)
            variable.value_type = value_type
            variables.append(variable)

    return variables


def _variable(file_path: Path, call: HookCallInfo, name: str, metadata: dict) -> StateVariable:
    return StateVariable(
        id=f"{file_path}:{call.component}:{name}",
        name=name,
        file_path=file_path,
        line_number=call.line,
        source_type=StateSourceType.HOOK,
        source_name=call.hook,
        scope=StateScope.ROUTE,
        metadata=metadata,
    )
