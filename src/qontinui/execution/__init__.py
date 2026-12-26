"""
Workflow execution infrastructure for qontinui.

This module provides graph-based workflow execution with support for:
- Sequential execution (appropriate for GUI automation)
- Graph traversal and execution
- Enhanced three-tier variable context
- Variable utilities for persistence and manipulation
"""

from .enhanced_variable_context import EnhancedVariableContext
from .graph_executor import ExecutionState, GraphExecutor
from .graph_traverser import GraphTraverser
from .success_criteria import (
                              SuccessCriteria,
                              SuccessCriteriaEvaluator,
                              SuccessCriteriaType,
                              WorkflowResult,
                              evaluate_workflow_success,
)
from .variable_utils import (
                              create_variable_snapshot,
                              filter_variables_by_prefix,
                              get_nested_variable,
                              interpolate_variables,
                              is_json_serializable,
                              load_variables_from_json,
                              merge_variable_scopes,
                              resolve_variable_reference,
                              restore_variable_snapshot,
                              sanitize_for_persistence,
                              save_variables_to_json,
                              set_nested_variable,
                              validate_variable_name,
)

__all__ = [
    # Graph execution
    "GraphExecutor",
    "ExecutionState",
    "GraphTraverser",
    # Enhanced variable context
    "EnhancedVariableContext",
    # Variable utilities
    "load_variables_from_json",
    "save_variables_to_json",
    "merge_variable_scopes",
    "is_json_serializable",
    "validate_variable_name",
    "interpolate_variables",
    "resolve_variable_reference",
    "get_nested_variable",
    "set_nested_variable",
    "filter_variables_by_prefix",
    "sanitize_for_persistence",
    "create_variable_snapshot",
    "restore_variable_snapshot",
    # Success criteria
    "SuccessCriteria",
    "SuccessCriteriaType",
    "SuccessCriteriaEvaluator",
    "WorkflowResult",
    "evaluate_workflow_success",
]
