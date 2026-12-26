"""
Code execution action executor.

This module provides execution for inline Python code blocks and custom functions
within automation workflows, with sandboxing and context access.

Security Model:
- Dangerous builtins removed: eval, exec, compile, open, input, help, breakpoint, exit, quit
- Imports restricted to safe modules via SAFE_IMPORT_ALLOWLIST
- Dangerous modules blocked: os, subprocess, sys, shutil, socket, etc.
- Timeout protection
- Project imports sandboxed to project root only
"""

import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import navigation_api
from ..actions.action_result import ActionResultBuilder
from ..config.models.action import Action
from ..config.models.code_actions import (
    CodeBlockActionConfig,
    CustomFunctionActionConfig,
)
from ..util.common.file_loader import PythonFileLoader
from .base import ActionExecutorBase
from .private_copy import PrivateCopier
from .registry import register_executor
from .time_limit import run_with_time_limit

if TYPE_CHECKING:
    from .function_registry import FunctionContext

logger = logging.getLogger(__name__)

# Under these names a code block finds the variables of the workflow
_VARIABLE_DICTS = {
    "variables",
    "execution_vars",
    "workflow_vars",
    "workflow_state",
    "global_vars",
}

# Modules that are safe to import in sandboxed code execution
# These modules don't provide file system, network, or process control access
SAFE_IMPORT_ALLOWLIST: set[str] = {
    # Data types and structures
    "json",
    "csv",
    "collections",
    "dataclasses",
    "typing",
    "types",
    "enum",
    "abc",
    # Math and numbers
    "math",
    "decimal",
    "fractions",
    "random",
    "statistics",
    # Date and time
    "datetime",
    "time",
    "calendar",
    "zoneinfo",
    # String processing
    "re",
    "string",
    "textwrap",
    "difflib",
    "unicodedata",
    # Functional programming
    "functools",
    "itertools",
    "operator",
    # Data validation and parsing
    "copy",
    "pprint",
    "reprlib",
    # Hashing (for data integrity, not crypto)
    "hashlib",
    "hmac",
    # Base64/encoding
    "base64",
    "binascii",
    # UUID generation
    "uuid",
    # Logging (read-only, useful for debugging)
    "logging",
    # Warnings
    "warnings",
    # Context managers
    "contextlib",
    # Third-party safe libraries (common in automation)
    "pydantic",
    "attrs",
}

# Modules that are explicitly blocked (dangerous)
# This list is used for clear error messages and documentation
BLOCKED_IMPORT_DENYLIST: set[str] = {
    # System and process control
    "os",
    "sys",
    "subprocess",
    "multiprocessing",
    "threading",
    "concurrent",
    "asyncio",
    "signal",
    # File system access
    "shutil",
    "pathlib",
    "glob",
    "fnmatch",
    "tempfile",
    "io",
    "builtins",
    # Network access
    "socket",
    "ssl",
    "http",
    "urllib",
    "ftplib",
    "smtplib",
    "poplib",
    "imaplib",
    "telnetlib",
    "requests",
    "httpx",
    "aiohttp",
    # Code execution and introspection
    "importlib",
    "pkgutil",
    "code",
    "codeop",
    "ast",
    "dis",
    "inspect",
    "traceback",
    # Serialization (potential for code execution)
    "pickle",
    "shelve",
    "marshal",
    # C extensions and low-level
    "ctypes",
    "cffi",
    # Database access
    "sqlite3",
    "dbm",
    # Compression (file access)
    "zipfile",
    "tarfile",
    "gzip",
    "bz2",
    "lzma",
    # Other dangerous
    "pty",
    "tty",
    "termios",
    "resource",
    "gc",
    "_thread",
}


@register_executor
class CodeExecutor(ActionExecutorBase):
    """Executor for CODE_BLOCK and CUSTOM_FUNCTION actions.

    Executes Python code with access to workflow context:
    - action_result: Previous action result
    - variables: Workflow variables
    - workflow_state: Current workflow state
    - active_states: Names of the active states
    """

    def get_supported_action_types(self) -> list[str]:
        """Get list of action types this executor handles."""
        return ["CODE_BLOCK", "CUSTOM_FUNCTION"]

    async def execute(self, action: Action, typed_config: Any) -> bool:
        """Execute code block or custom function.

        Args:
            action: Action to execute
            typed_config: CodeBlockActionConfig or CustomFunctionActionConfig

        Returns:
            bool: True if execution succeeded, False otherwise
        """
        self._emit_action_start(action)

        try:
            if action.type == "CODE_BLOCK":
                return self._execute_code_block(action, typed_config)
            elif action.type == "CUSTOM_FUNCTION":
                return self._execute_custom_function(action, typed_config)
            else:
                self._emit_action_failure(
                    action, f"Unsupported code action type: {action.type}"
                )
                return False

        except Exception as e:
            self._emit_action_failure(action, f"Code execution failed: {str(e)}")
            return False

    def _execute_code_block(
        self, action: Action, config: CodeBlockActionConfig
    ) -> bool:
        """Execute Python code block (inline or from file).

        Args:
            action: CODE_BLOCK action
            config: Code block configuration

        Returns:
            bool: True if code executed successfully
        """
        # Determine code source
        code_source = config.code_source or "inline"

        # Get code to execute
        try:
            if code_source == "inline":
                code = self._get_inline_code(config)
            elif code_source == "file":
                code = self._get_file_code(config)
            else:
                self._emit_action_failure(action, f"Invalid code source: {code_source}")
                return False
        except Exception as e:
            self._emit_action_failure(action, f"Failed to load code: {str(e)}")
            return False

        # Build execution context
        execution_context = self._build_execution_context(config)
        given = {
            **execution_context,
            "variables": dict(execution_context["variables"]),
        }

        # Execute code with timeout
        timeout = config.timeout or 30
        sandbox_mode = None
        if hasattr(config, "sandbox_overrides") and config.sandbox_overrides:
            sandbox_mode = config.sandbox_overrides.mode
        result = self._execute_with_timeout(
            code=code,
            context=execution_context,
            timeout=timeout,
            sandbox_mode=sandbox_mode,
        )

        error = result["error"]
        if error is None:
            try:
                # Both checked before either is kept, so that a failure changes nothing
                outputs = self._outputs_of(config, result["result"])
                changes = self._variable_changes(execution_context, given)
            except ValueError as e:
                error = str(e)
        if error is not None:
            return self._handle_error(action, config, error)

        variables = self.context.variable_context
        for scope, changed in changes:
            scope.clear()
            scope.update(changed)
        # The result last, so that it wins over a variable of the same name
        for name, value in outputs.items():
            variables.set(name, value)

        self.context.update_last_action_result(
            ActionResultBuilder()
            .with_success(True)
            .add_text(f"Code executed in {result['execution_time_ms']:.2f}ms")
            .build()
        )
        self._emit_action_success(
            action,
            {
                "execution_time_ms": result["execution_time_ms"],
                "output": str(result["result"])[:100],  # Truncate for logging
            },
        )
        return True

    def _get_inline_code(self, config: CodeBlockActionConfig) -> str:
        """Get inline code from config.

        Args:
            config: Code block configuration

        Returns:
            str: Code to execute

        Raises:
            ValueError: If code is empty
        """
        if not config.code or not config.code.strip():
            raise ValueError("Empty code block")
        return config.code

    def _get_file_code(self, config: CodeBlockActionConfig) -> str:
        """Get code from file.

        Args:
            config: Code block configuration

        Returns:
            str: Code to execute

        Raises:
            ValueError: If file_path is missing or invalid
            FileNotFoundError: If file doesn't exist
        """
        if not config.file_path:
            raise ValueError("file_path is required when code_source is 'file'")

        # Determine project root (from workflow config or current directory)
        project_root = self._get_project_root()

        # Load file
        loader = PythonFileLoader(project_root=project_root)
        code = loader.load_file(config.file_path)

        # If function name specified, wrap code to call function
        if config.function_name:
            wrapped_code = (
                f"{code}\n\nresult = {config.function_name}(**function_inputs)"
            )
            return wrapped_code

        return code

    def _get_project_root(self) -> Path:
        """Get project root directory for file loading.

        Searches for project root by looking for common project markers:
        1. Check if context has project_root set
        2. Search up from current directory for pyproject.toml, setup.py, .git, etc.
        3. Fall back to current working directory

        Returns:
            Path: Project root directory
        """
        # Check context for project_root
        if hasattr(self.context, "project_root") and self.context.project_root:
            return Path(self.context.project_root)

        # Search for project root markers
        return self._detect_project_root()

    def _detect_project_root(self) -> Path:
        """Detect project root by searching for common markers.

        Returns:
            Path: Detected project root or current working directory
        """
        markers = [
            "pyproject.toml",
            "setup.py",
            "setup.cfg",
            ".git",
            "package.json",
            "Cargo.toml",
        ]

        current = Path.cwd()

        # Search up the directory tree
        for parent in [current] + list(current.parents):
            for marker in markers:
                if (parent / marker).exists():
                    return parent

        # Fall back to current directory
        return current

    def _execute_custom_function(
        self, action: Action, config: CustomFunctionActionConfig
    ) -> bool:
        """Execute pre-registered custom function.

        Args:
            action: CUSTOM_FUNCTION action
            config: Custom function configuration

        Returns:
            bool: True if function executed successfully
        """
        from .function_registry import execute_function, get_function

        # Check if function exists
        func = get_function(config.function_id)
        if func is None:
            self._emit_action_failure(
                action,
                f"Custom function not found: {config.function_id}",
            )
            return False

        copier = PrivateCopier()
        function_context = self._build_function_context(copier)
        inputs = copier.copy(self._resolve_inputs(config.inputs or {}))

        # Execute function
        timeout = config.timeout or func.timeout
        try:
            result = execute_function(
                function_id=config.function_id,
                context=function_context,
                inputs=inputs,
                timeout=timeout,
            )

            outputs = self._function_outputs(config, result)
            for name, value in outputs.items():
                self.context.variable_context.set(name, value)

            # Update action result
            action_result = (
                ActionResultBuilder()
                .with_success(True)
                .add_text(
                    f"Custom function '{config.function_name}' executed successfully"
                )
                .build()
            )
            self.context.update_last_action_result(action_result)

            self._emit_action_success(
                action,
                {
                    "function_id": config.function_id,
                    "output_keys": list(result.keys()),
                },
            )
            return True

        except Exception as e:
            return self._handle_error(
                action, config, f"Function execution failed: {type(e).__name__}: {e}"
            )

    def _build_function_context(self, copier: PrivateCopier) -> "FunctionContext":
        """Build FunctionContext for custom function execution.

        Args:
            copier: Copies the variables

        Returns:
            FunctionContext with current workflow state
        """
        from .function_registry import FunctionContext

        # Get previous result
        previous_result = None
        if self.context.last_action_result:
            previous_result = self._serialize_action_result(
                self.context.last_action_result
            )

        variables = self.context.variable_context
        return FunctionContext(
            variables=copier.copy(variables.get_all_variables()),
            workflow_state=copier.copy(variables.process_vars),
            active_states=set(navigation_api.get_active_states()),
            previous_result=previous_result,
        )

    def _resolve_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Resolve variable references in the inputs of a code block or function.

        Args:
            inputs: Input dictionary with possible variable references

        Returns:
            Resolved input dictionary

        Raises:
            ValueError: If an input refers to a variable that does not exist
        """
        resolve = self.context.variable_context.resolve
        return {key: resolve(value) for key, value in inputs.items()}

    def _function_outputs(
        self, config: CustomFunctionActionConfig, result: dict[str, Any]
    ) -> dict[str, Any]:
        """The variables that the result of a function sets.

        Args:
            config: Function configuration, whose outputs map result keys to variables
            result: Function result dictionary

        Raises:
            ValueError: If the result lacks one of the outputs
        """
        outputs = config.outputs or {}
        missing = [key for key in outputs if key not in result]
        if missing:
            raise ValueError(f"the result has no {', '.join(missing)}")
        return {name: result[key] for key, name in outputs.items()}

    def _handle_error(
        self,
        action: Action,
        config: CodeBlockActionConfig | CustomFunctionActionConfig,
        error: str,
    ) -> bool:
        """Do what the action's error handling says after its code failed.

        For "retry" the action fails, which makes the caller try it again.

        Args:
            action: Action that failed
            config: Its configuration
            error: Why it failed

        Returns:
            Whether the action succeeds in spite of the error
        """
        handling = config.error_handling
        on_error = handling.on_error if handling else "fail"
        if handling and on_error == "fallback":
            fallback = handling.fallback_value
            try:
                if isinstance(config, CodeBlockActionConfig):
                    outputs = self._outputs_of(config, fallback)
                else:
                    outputs = self._function_outputs(
                        config, fallback if isinstance(fallback, dict) else {}
                    )
            except ValueError as e:
                error = f"{error}; and of the fallback value, {e}"
            else:
                for name, value in outputs.items():
                    self.context.variable_context.set(name, value)
                self._emit_action_success(
                    action, {"used_fallback": True, "error": error}
                )
                return True
        elif on_error == "skip":
            self._emit_action_success(action, {"skipped": True, "error": error})
            return True

        self._emit_action_failure(action, error)
        return False

    def _build_execution_context(self, config: CodeBlockActionConfig) -> dict[str, Any]:
        """Build execution context for code.

        Provides access to:
        - action_result: Previous action result
        - variables: The variables of all scopes in one dict, only for reading
        - execution_vars: Local variables of the running workflow
        - workflow_vars: Process variables, also called workflow_state
        - global_vars: Global variables
        - active_states: Set of active state names
        - User-defined inputs

        A change that the code makes to one of the dicts of a single scope is kept
        when it succeeds. So is another dict that it assigns to the name.

        Args:
            config: Code block configuration

        Returns:
            dict: Execution context

        Raises:
            ValueError: If an input has the name of one of the dicts of variables
        """
        context: dict[str, Any] = {}

        # Add previous action result if requested
        if config.include_previous_result and self.context.last_action_result:
            context["action_result"] = self._serialize_action_result(
                self.context.last_action_result
            )
        else:
            context["action_result"] = None

        # Copies, so that code that fails has changed nothing. An input that refers to a
        # variable gets the same copy as the scope of that variable.
        copier = PrivateCopier()
        variables = self.context.variable_context
        context["variables"] = copier.copy(variables.get_all_variables())
        context["execution_vars"] = copier.copy(variables.local_vars)
        context["workflow_vars"] = copier.copy(variables.process_vars)
        context["workflow_state"] = context["workflow_vars"]
        context["global_vars"] = copier.copy(variables.global_vars)

        context["active_states"] = set(navigation_api.get_active_states())

        inputs = copier.copy(self._resolve_inputs(config.inputs or {}))
        reserved = sorted(_VARIABLE_DICTS & inputs.keys())
        if reserved:
            raise ValueError(
                f"an input cannot be called {', '.join(reserved)}: the code finds the "
                "variables of the workflow under that name"
            )
        context.update(inputs)
        context["function_inputs"] = inputs

        return context

    def _serialize_action_result(self, action_result) -> dict[str, Any]:
        """Serialize action result for code access.

        Args:
            action_result: ActionResult object

        Returns:
            dict: Serialized result
        """
        return {
            "success": action_result.success,
            "text": action_result.text,
            "matches": [
                {
                    "x": m.x,
                    "y": m.y,
                    "score": m.score,
                    "text": m.match_object.ocr_text,
                }
                for m in action_result.matches
            ],
            "defined_regions": [
                {
                    "name": r.name,
                    "x": r.x,
                    "y": r.y,
                    "width": r.width,
                    "height": r.height,
                }
                for r in action_result.defined_regions
            ],
            "monitor_index": action_result.monitor_index,
            "in_screen_coordinates": action_result.in_screen_coordinates,
            "limit_reached": action_result.limit_reached,
            "has_screen_position": action_result.has_screen_position,
        }

    def _create_safe_import(self, project_root: str | None = None) -> Any:
        """Create a safe import function that restricts imports to allowlisted modules.

        Args:
            project_root: Optional project root for allowing project-local imports

        Returns:
            A custom __import__ function that validates module names
        """
        original_import = (
            __builtins__["__import__"]
            if isinstance(__builtins__, dict)
            else __builtins__.__dict__["__import__"]
        )

        def safe_import(
            name: str,
            globals: dict | None = None,
            locals: dict | None = None,
            fromlist: tuple = (),
            level: int = 0,
        ):
            """Safe import that only allows allowlisted modules.

            Args:
                name: Module name to import
                globals: Global namespace (unused but required for signature)
                locals: Local namespace (unused but required for signature)
                fromlist: List of names to import from the module
                level: Relative import level (0 = absolute, >0 = relative)

            Returns:
                Imported module if allowed

            Raises:
                ImportError: If module is not in allowlist
            """
            # Get the top-level module name
            top_level_module = name.split(".")[0]

            # Check if explicitly blocked (for clear error message)
            if top_level_module in BLOCKED_IMPORT_DENYLIST:
                raise ImportError(
                    f"Import of '{name}' is blocked for security reasons. "
                    f"Blocked modules include: os, subprocess, sys, socket, etc."
                )

            # Check if in allowlist
            if top_level_module in SAFE_IMPORT_ALLOWLIST:
                return original_import(name, globals, locals, fromlist, level)

            # Allow project-local imports if project_root is set and this is a relative import
            # or if the module exists within the project
            if project_root and level > 0:
                # Relative imports are allowed (they're project-local by definition)
                return original_import(name, globals, locals, fromlist, level)

            # Reject unknown modules
            raise ImportError(
                f"Import of '{name}' is not allowed in sandboxed code. "
                f"Allowed modules: {', '.join(sorted(SAFE_IMPORT_ALLOWLIST))}. "
                f"If this is a project module, use relative imports."
            )

        return safe_import

    def _execute_with_timeout(
        self,
        code: str,
        context: dict[str, Any],
        timeout: int,
        enable_imports: bool = True,
        sandbox_mode: str | None = None,
    ) -> dict[str, Any]:
        """Execute code with timeout protection and import resolution.

        Security features:
        - Dangerous builtins removed (eval, exec, compile, open, etc.)
        - Imports restricted to SAFE_IMPORT_ALLOWLIST
        - Dangerous modules blocked (os, subprocess, sys, etc.)
        - Timeout protection

        Args:
            code: Python code to execute
            context: The names the code finds. It is the namespace of the code, so it
                also holds what the code defines afterwards.
            timeout: Timeout in seconds
            enable_imports: Whether to enable project imports (default: True)

        Returns:
            dict: Execution result with success, result, error, execution_time_ms
        """
        start_time = time.time()

        # AST pre-scan (defense-in-depth)
        from .ast_scanner import AstSecurityScanner, ScanConfig, ScanMode

        scan_config = ScanConfig.default()
        if sandbox_mode == "enforce":
            scan_config.mode = ScanMode.ENFORCE
        scanner = AstSecurityScanner(scan_config)
        scan_result = scanner.scan(code)

        if scan_result.has_blocking_violations:
            violation_msgs = [
                f"  Line {v.line}: {v.description}"
                for v in scan_result.violations
                if v.severity == "block"
            ]
            return {
                "success": False,
                "result": None,
                "error": "AST security scan blocked execution:\n"
                + "\n".join(violation_msgs),
                "execution_time_ms": (time.time() - start_time) * 1000,
            }

        if scan_result.has_warnings:
            for v in scan_result.violations:
                if v.severity == "warn":
                    logger.warning(
                        "AST scan warning at line %d: %s", v.line, v.description
                    )

        # Get project root for import sandboxing
        project_root = str(self._get_project_root()) if enable_imports else None

        # Create safe import function
        safe_import = self._create_safe_import(project_root)

        # Restricted builtins (remove dangerous functions)
        builtins_dict = (
            __builtins__ if isinstance(__builtins__, dict) else __builtins__.__dict__
        )
        restricted_builtins = {
            k: v
            for k, v in builtins_dict.items()
            if k
            not in {
                "eval",
                "exec",
                "compile",
                "open",
                "input",
                "help",
                "breakpoint",
                "exit",
                "quit",
                "__import__",  # Replace with safe_import
            }
        }

        # Add safe import function
        restricted_builtins["__import__"] = safe_import

        context["__builtins__"] = restricted_builtins

        # Add project root to sys.path for import resolution (if not already set)
        if enable_imports and project_root and project_root not in sys.path:
            sys.path.insert(0, project_root)

        try:
            run_with_time_limit(lambda: exec(code, context), timeout, "Code execution")
            return {
                "success": True,
                "result": context.get("result"),
                "error": None,
                "execution_time_ms": (time.time() - start_time) * 1000,
            }

        except Exception as e:
            return {
                "success": False,
                "result": None,
                "error": f"{type(e).__name__}: {str(e)}",
                "execution_time_ms": (time.time() - start_time) * 1000,
            }

        finally:
            # Clean up sys.path
            if enable_imports and project_root and project_root in sys.path:
                sys.path.remove(project_root)

    def _outputs_of(self, config: CodeBlockActionConfig, result: Any) -> dict[str, Any]:
        """The variables that the result of a code block sets.

        Args:
            config: Code block configuration
            result: What the code assigned to result

        Raises:
            ValueError: If the result lacks one of several output variables
        """
        if not config.output_variable:
            return {}
        if isinstance(config.output_variable, str):
            return {config.output_variable: result}

        values = result if isinstance(result, dict) else {}
        missing = [name for name in config.output_variable if name not in values]
        if missing:
            raise ValueError(
                "the result must be a dict with every output variable, but has no "
                + ", ".join(missing)
            )
        return {name: values[name] for name in config.output_variable}

    def _variable_changes(
        self, left: dict[str, Any], given: dict[str, Any]
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Each scope of variables with what the code wants to be in it.

        Args:
            left: The namespace that the code ran in, as it left it
            given: The names in it before

        Raises:
            ValueError: If the code changed variables in a way that cannot be kept
        """
        merged = left.get("variables")
        before = given["variables"]
        if isinstance(merged, dict) and (
            merged.keys() != before.keys()
            or any(merged[name] is not before[name] for name in before)
        ):
            raise ValueError(
                "the code changed 'variables', which is only for reading; change "
                "execution_vars, workflow_vars or global_vars instead"
            )

        process = "workflow_vars"
        state = left.get("workflow_state")
        if left.get(process) is given[process]:
            process = "workflow_state"
        elif state is not given[process] and state is not left.get(process):
            raise ValueError(
                "the code replaced both 'workflow_vars' and 'workflow_state', which "
                "are the same variables, by different values"
            )
        variables = self.context.variable_context
        changes = []
        for name, scope in (
            ("execution_vars", variables.local_vars),
            (process, variables.process_vars),
            ("global_vars", variables.global_vars),
        ):
            changed = left.get(name)
            if not isinstance(changed, dict):
                raise ValueError(f"the code replaced '{name}' by something else")
            changes.append((scope, dict(changed)))
        return changes
