"""Constants and enumerations for data operations.

This module defines shared enums used across data operation components:
- VariableScope: Hierarchical variable storage levels
- ComparatorType: Types of comparators for sorting operations
- ComparisonOperator: Comparison operators for filtering
"""

from enum import StrEnum


class VariableScope(StrEnum):
    """Variable scope levels for hierarchical variable storage.

    Variables are resolved in order of priority:
    - LOCAL: Variables of one run of one workflow (highest priority)
    - PROCESS: Shared by all workflows of a run (medium priority)
    - GLOBAL: Shared by all workflows of a run (lowest priority)
    """

    LOCAL = "local"
    GLOBAL = "global"
    PROCESS = "process"


class ComparatorType(StrEnum):
    """Types of comparators for sorting collections.

    Attributes:
        NUMERIC: Numeric comparison (converts to numbers)
        ALPHABETIC: Alphabetic comparison (converts to strings)
        DATE: Date comparison (parses ISO date strings)
        CUSTOM: Custom comparison using expression
    """

    NUMERIC = "NUMERIC"
    ALPHABETIC = "ALPHABETIC"
    DATE = "DATE"
    CUSTOM = "CUSTOM"


class ComparisonOperator(StrEnum):
    """Comparison operators for filtering collections.

    Attributes:
        EQUAL: Equality comparison (==)
        NOT_EQUAL: Inequality comparison (!=)
        GREATER: Greater than comparison (>)
        LESS: Less than comparison (<)
        GREATER_EQUAL: Greater than or equal comparison (>=)
        LESS_EQUAL: Less than or equal comparison (<=)
        CONTAINS: Containment check (in)
        MATCHES: Regular expression match
    """

    EQUAL = "=="
    NOT_EQUAL = "!="
    GREATER = ">"
    LESS = "<"
    GREATER_EQUAL = ">="
    LESS_EQUAL = "<="
    CONTAINS = "contains"
    MATCHES = "matches"
