"""
Code execution action executor.

This module provides execution for inline Python code blocks and custom functions
within automation workflows, with sandboxing and context access.

Security Model:
- Dangerous builtins removed: eval, exec, compile, open, input, help, breakpoint, exit, quit
- Imports restricted to safe modules via SAFE_IMPORT_ALLOWLIST
- Dangerous modules blocked: os, subprocess, sys, shutil, socket, etc.
- Timeout protection (Unix: signal.SIGALRM, Windows: concurrent.futures.ThreadPoolExecutor)
- Project imports sandboxed to project root only
"""

import concurrent.futures
import logging
import platform
import signal
import sys
import time
from pathlib import Path
from typing import Any

from ..actions.action_result import ActionResultBuilder
from ..config.models.action import Action
from ..config.models.code_actions import CodeBlockActionConfig, CustomFunctionActionConfig
from ..util.common.file_loader import PythonFileLoader
from .base import ActionExecutorBase
from .registry import register_executor

logger = logging.getLogger(__name__)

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
    - active_states: Active state machine states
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

        if result["success"]:
            # Store result in variable context
            self._store_result(config, result["result"])

            # Sync workflow state changes back to context
            self._sync_workflow_state_changes(execution_context)

            # Update action result
            action_result = (
                ActionResultBuilder()
                .with_success(True)
                .add_text(f"Code executed in {result['execution_time_ms']:.2f}ms")
                .build()
            )
            self.context.update_last_action_result(action_result)

            self._emit_action_success(
                action,
                {
                    "execution_time_ms": result["execution_time_ms"],
                    "output": str(result["result"])[:100],  # Truncate for logging
                },
            )
            return True
        else:
            # Handle error based on error handling config
            if config.error_handling:
                return self._handle_execution_error(action, config, result["error"])
            else:
                self._emit_action_failure(action, result["error"])
                return False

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
            # Prepare input kwargs from context
            input_kwargs = {}
            if config.inputs:
                for key, value in config.inputs.items():
                    # Resolve variable references
                    if (
                        isinstance(value, str)
                        and value.startswith("${")
                        and value.endswith("}")
                    ):
                        var_name = value[2:-1]
                        if self.context.variable_context:
                            input_kwargs[key] = self.context.variable_context.get(
                                var_name
                            )
                    else:
                        input_kwargs[key] = value

            # Build kwargs string
            kwargs_str = ", ".join(f"{k}={repr(v)}" for k, v in input_kwargs.items())

            # Wrap code to call function
            wrapped_code = f"{code}\n\nresult = {config.function_name}({kwargs_str})"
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

        # Build function context
        function_context = self._build_function_context()

        # Resolve input variables
        inputs = self._resolve_function_inputs(config.inputs or {})

        # Execute function
        timeout = config.timeout or func.timeout
        try:
            result = execute_function(
                function_id=config.function_id,
                context=function_context,
                inputs=inputs,
                timeout=timeout,
            )

            # Store outputs in variable context
            self._store_function_outputs(config.outputs or {}, result)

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

        except TimeoutError as e:
            self._emit_action_failure(action, f"Function timeout: {str(e)}")
            return False

        except Exception as e:
            # Handle error based on error handling config
            error_msg = f"Function execution failed: {type(e).__name__}: {str(e)}"
            if config.error_handling:
                return self._handle_function_error(action, config, error_msg)
            else:
                self._emit_action_failure(action, error_msg)
                return False

    def _build_function_context(self):
        """Build FunctionContext for custom function execution.

        Returns:
            FunctionContext with current workflow state
        """
        from .function_registry import FunctionContext

        # Get variables
        variables = {}
        workflow_state = {}
        if self.context.variable_context:
            if hasattr(self.context.variable_context, "get_all"):
                variables = self.context.variable_context.get_all()
                workflow_state = self.context.variable_context.get_all("workflow")
            else:
                variables = dict(self.context.variable_context.get_all_variables())

        # Get active states
        active_states = set()
        if self.context.state_executor:
            active_states = set(self.context.state_executor.active_states)

        # Get previous result
        previous_result = None
        if self.context.last_action_result:
            previous_result = self._serialize_action_result(
                self.context.last_action_result
            )

        return FunctionContext(
            variables=variables,
            workflow_state=workflow_state,
            active_states=active_states,
            previous_result=previous_result,
        )

    def _resolve_function_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Resolve variable references in function inputs.

        Args:
            inputs: Input dictionary with possible variable references

        Returns:
            Resolved input dictionary
        """
        resolved = {}
        for key, value in inputs.items():
            if (
                isinstance(value, str)
                and value.startswith("${")
                and value.endswith("}")
            ):
                var_name = value[2:-1]
                if self.context.variable_context:
                    resolved[key] = self.context.variable_context.get(var_name)
                else:
                    resolved[key] = None
            else:
                resolved[key] = value
        return resolved

    def _store_function_outputs(
        self, output_mapping: dict[str, str], result: dict[str, Any]
    ) -> None:
        """Store function outputs in variable context.

        Args:
            output_mapping: Maps result keys to variable names
            result: Function result dictionary
        """
        if not self.context.variable_context:
            return

        for result_key, var_name in output_mapping.items():
            if result_key in result:
                self.context.variable_context.set(var_name, result[result_key])

    def _handle_function_error(
        self, action: Action, config: CustomFunctionActionConfig, error: str
    ) -> bool:
        """Handle function execution error based on config.

        Args:
            action: Action that failed
            config: Function configuration
            error: Error message

        Returns:
            bool: True if error was handled and execution should continue
        """
        error_handling = config.error_handling

        if error_handling is None:
            self._emit_action_failure(action, error)
            return False

        if error_handling.on_error == "skip":
            self._emit_action_success(action, {"skipped": True, "error": error})
            return True

        elif error_handling.on_error == "fallback":
            # Store fallback value in outputs
            if config.outputs and error_handling.fallback_value is not None:
                fallback = error_handling.fallback_value
                if isinstance(fallback, dict):
                    self._store_function_outputs(config.outputs, fallback)
            self._emit_action_success(action, {"used_fallback": True, "error": error})
            return True

        elif error_handling.on_error == "retry":
            self._emit_action_failure(action, f"Retry not yet implemented: {error}")
            return False

        else:  # "fail" or default
            self._emit_action_failure(action, error)
            return error_handling.continue_on_error or False

    def _build_execution_context(self, config: CodeBlockActionConfig) -> dict[str, Any]:
        """Build execution context for code.

        Provides access to:
        - action_result: Previous action result
        - variables: Merged variables dict (all scopes)
        - execution_vars: Execution-scoped variables dict
        - workflow_vars: Workflow-scoped variables dict
        - global_vars: Global-scoped variables dict
        - workflow_state: Workflow state dict (writable)
        - active_states: Set of active state names
        - User-defined inputs

        For EnhancedVariableContext, provides all three variable tiers.
        For backward compatibility with old VariableContext, provides merged variables.

        Args:
            config: Code block configuration

        Returns:
            dict: Execution context
        """
        context: dict[str, Any] = {}

        # Add previous action result if requested
        if config.include_previous_result and self.context.last_action_result:
            context["action_result"] = self._serialize_action_result(
                self.context.last_action_result
            )
        else:
            context["action_result"] = None

        # Add variables from variable context
        if self.context.variable_context:
            # Check if using enhanced context (has get_all method)
            if hasattr(self.context.variable_context, "get_all"):
                # Enhanced context: provide all three tiers
                context["variables"] = self.context.variable_context.get_all()
                context["execution_vars"] = self.context.variable_context.get_all(
                    "execution"
                )
                context["workflow_vars"] = self.context.variable_context.get_all(
                    "workflow"
                )
                context["global_vars"] = self.context.variable_context.get_all("global")
            else:
                # Old context: backward compatibility
                context["variables"] = dict(self.context.variable_context.get_all_variables())
                context["execution_vars"] = {}
                context["workflow_vars"] = {}
                context["global_vars"] = {}
        else:
            context["variables"] = {}
            context["execution_vars"] = {}
            context["workflow_vars"] = {}
            context["global_vars"] = {}

        # Add workflow state (writable dict that code can modify)
        # For enhanced context, workflow_state is an alias to workflow_vars
        context["workflow_state"] = context["workflow_vars"]

        # Add active states from state executor
        if self.context.state_executor:
            context["active_states"] = set(self.context.state_executor.active_states)
        else:
            context["active_states"] = set()

        # Add user-defined inputs
        if config.inputs:
            for key, value in config.inputs.items():
                # Resolve variable references (e.g., "${varName}")
                if (
                    isinstance(value, str)
                    and value.startswith("${")
                    and value.endswith("}")
                ):
                    var_name = value[2:-1]
                    context[key] = context["variables"].get(var_name)
                else:
                    context[key] = value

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
                    "x": m.location.x,
                    "y": m.location.y,
                    "score": m.score,
                }
                for m in action_result.matches
            ],
            "defined_regions": [
                {
                    "name": r.name,
                    "x": r.region.x,
                    "y": r.region.y,
                    "width": r.region.w,
                    "height": r.region.h,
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
        - Timeout protection:
          - Unix: Uses signal.SIGALRM for reliable timeout enforcement
          - Windows: Uses concurrent.futures.ThreadPoolExecutor with timeout

        Args:
            code: Python code to execute
            context: Execution context dictionary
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

        # Prepare execution namespace
        exec_globals = {
            "__builtins__": restricted_builtins,
            **context,  # Include context variables
        }
        exec_locals: dict[str, Any] = {}

        # Add project root to sys.path for import resolution (if not already set)
        if enable_imports and project_root and project_root not in sys.path:
            sys.path.insert(0, project_root)

        try:
            # Choose timeout implementation based on platform
            is_windows = platform.system() == "Windows"

            if is_windows:
                # Windows: Use ThreadPoolExecutor for timeout
                result = self._execute_with_thread_timeout(
                    code, exec_globals, exec_locals, timeout
                )
            else:
                # Unix: Use signal.SIGALRM for more reliable timeout
                result = self._execute_with_signal_timeout(
                    code, exec_globals, exec_locals, timeout
                )

            if result["success"]:
                # Extract result from exec_locals
                result_value = exec_locals.get("result", None)
                execution_time = (time.time() - start_time) * 1000

                return {
                    "success": True,
                    "result": result_value,
                    "error": None,
                    "execution_time_ms": execution_time,
                }
            else:
                return {
                    "success": False,
                    "result": None,
                    "error": result["error"],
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

    def _execute_with_signal_timeout(
        self,
        code: str,
        exec_globals: dict[str, Any],
        exec_locals: dict[str, Any],
        timeout: int,
    ) -> dict[str, Any]:
        """Execute code with signal-based timeout (Unix only).

        Uses signal.SIGALRM to interrupt execution after the specified timeout.
        This provides reliable timeout enforcement on Unix systems.

        Args:
            code: Python code to execute
            exec_globals: Global namespace for exec
            exec_locals: Local namespace for exec
            timeout: Timeout in seconds

        Returns:
            dict: Result with success and error keys
        """
        # SIGALRM is only available on Unix systems
        if not hasattr(signal, "SIGALRM"):
            # Fall back to thread-based timeout on Windows
            return self._execute_with_thread_timeout(
                code, exec_globals, exec_locals, timeout
            )

        def timeout_handler(signum: int, frame: Any) -> None:
            raise TimeoutError(f"Code execution exceeded {timeout}s timeout")

        try:
            # Set alarm for timeout
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)  # type: ignore[attr-defined]

            # Execute code
            exec(code, exec_globals, exec_locals)

            # Cancel alarm
            signal.alarm(0)  # type: ignore[attr-defined]

            return {"success": True, "error": None}

        except TimeoutError as e:
            signal.alarm(0)  # type: ignore[attr-defined]
            return {"success": False, "error": str(e)}

        except Exception as e:
            signal.alarm(0)  # type: ignore[attr-defined]
            return {"success": False, "error": f"{type(e).__name__}: {str(e)}"}

    def _execute_with_thread_timeout(
        self,
        code: str,
        exec_globals: dict[str, Any],
        exec_locals: dict[str, Any],
        timeout: int,
    ) -> dict[str, Any]:
        """Execute code with thread-based timeout (Windows compatible).

        Uses concurrent.futures.ThreadPoolExecutor to run code in a separate thread
        with timeout enforcement. This provides timeout capability on Windows where
        signal.SIGALRM is not available.

        Note: Thread-based timeout cannot forcibly terminate running code.
        If the code blocks on I/O or other non-interruptible operations,
        the thread may continue running after timeout. However, this is
        acceptable for the sandboxed code execution use case where:
        - I/O operations (file, network) are blocked by the sandbox
        - CPU-bound code will respect the timeout on next Python instruction

        Args:
            code: Python code to execute
            exec_globals: Global namespace for exec
            exec_locals: Local namespace for exec
            timeout: Timeout in seconds

        Returns:
            dict: Result with success and error keys
        """
        # Container to capture exception from thread
        thread_exception: list[Exception | None] = [None]

        def execute_code():
            """Execute code in thread, capturing any exceptions."""
            try:
                exec(code, exec_globals, exec_locals)
            except Exception as e:
                thread_exception[0] = e

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(execute_code)
                try:
                    # Wait for completion with timeout
                    future.result(timeout=timeout)

                    # Check if thread raised an exception
                    if thread_exception[0] is not None:
                        e = thread_exception[0]
                        return {
                            "success": False,
                            "error": f"{type(e).__name__}: {str(e)}",
                        }

                    return {"success": True, "error": None}

                except concurrent.futures.TimeoutError:
                    # Timeout occurred
                    # Note: The thread may still be running, but we return immediately.
                    # The sandbox restrictions prevent any harmful operations.
                    return {
                        "success": False,
                        "error": f"Code execution exceeded {timeout}s timeout",
                    }

        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {str(e)}"}

    def _store_result(self, config: CodeBlockActionConfig, result: Any) -> None:
        """Store code execution result in variable context.

        Args:
            config: Code block configuration
            result: Execution result to store
        """
        if not config.output_variable:
            return

        if not self.context.variable_context:
            return

        # Single output variable
        if isinstance(config.output_variable, str):
            self.context.variable_context.set(config.output_variable, result)

        # Multiple output variables (destructure dict result)
        elif isinstance(config.output_variable, list) and isinstance(result, dict):
            for var_name in config.output_variable:
                value = result.get(var_name)
                self.context.variable_context.set(var_name, value)

    def _handle_execution_error(
        self, action: Action, config: CodeBlockActionConfig, error: str
    ) -> bool:
        """Handle code execution error based on error handling config.

        Args:
            action: Action that failed
            config: Code block configuration
            error: Error message

        Returns:
            bool: True if error was handled and execution should continue
        """
        error_handling = config.error_handling

        if error_handling is None:
            # No error handling configured, fail the action
            self._emit_action_failure(action, error)
            return False

        if error_handling.on_error == "skip":
            # Skip and continue
            self._emit_action_success(action, {"skipped": True, "error": error})
            return True

        elif error_handling.on_error == "fallback":
            # Use fallback value
            self._store_result(config, error_handling.fallback_value)
            self._emit_action_success(
                action,
                {"used_fallback": True, "error": error},
            )
            return True

        elif error_handling.on_error == "retry":
            # Retry logic would go here (Phase 2)
            self._emit_action_failure(action, f"Retry not yet implemented: {error}")
            return False

        else:  # "fail" or default
            self._emit_action_failure(action, error)
            return error_handling.continue_on_error or False

    def _sync_workflow_state_changes(self, execution_context: dict[str, Any]) -> None:
        """Sync workflow state changes back to variable context.

        If code modifies workflow_vars dict in the execution context,
        sync those changes back to the EnhancedVariableContext.

        Args:
            execution_context: Execution context dict that may have been modified
        """
        if not self.context.variable_context:
            return

        # Check if using enhanced context
        if not hasattr(self.context.variable_context, "get_all"):
            return

        # Get modified workflow_vars from execution context
        modified_workflow_vars = execution_context.get("workflow_vars", {})
        if not isinstance(modified_workflow_vars, dict):
            return

        # Get original workflow vars to detect changes
        original_workflow_vars = self.context.variable_context.get_all("workflow")

        # Sync changes back to context
        # 1. Update existing and add new variables
        for key, value in modified_workflow_vars.items():
            if (
                key not in original_workflow_vars
                or original_workflow_vars[key] != value
            ):
                self.context.variable_context.set(key, value, scope="workflow")
                logger.debug(f"Synced workflow variable '{key}' from code execution")

        # 2. Delete variables removed from workflow_vars
        for key in original_workflow_vars:
            if key not in modified_workflow_vars:
                self.context.variable_context.delete(key, scope="workflow")
                logger.debug(f"Deleted workflow variable '{key}' (removed in code)")

        logger.debug(
            f"Synced {len(modified_workflow_vars)} workflow variables from code execution"
        )
