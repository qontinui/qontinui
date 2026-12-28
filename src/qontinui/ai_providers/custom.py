"""Custom command AI provider implementation.

This provider allows users to define their own commands for AI analysis,
enabling integration with any AI system via custom scripts or commands.

Security:
    The command template is trusted. The placeholder values are not: a prompt
    can hold text from a page, from OCR or from a log.

    Guaranteed:
        - No value starts a command, with or without a shell. A value that
          cannot be passed safely is refused with "Command validation failed".
        - With shell=False a value is always one argument, or part of one.

    Not guaranteed:
        - The template, and the variables it expands, are not checked.
        - A program or builtin that takes code (sh -c, python -c, eval, ssh)
          gets the value as code.
        - bash runs code hidden in a value that is used as a number, an array
          subscript or a variable name, also through a variable:
          p={prompt}; echo $((p)), let, declare -i, [ -v {prompt} ],
          read {prompt}. The common forms are refused, not all of them.
        - A value that begins with "-" may be read as an option. Write
          --prompt={prompt} instead of --prompt {prompt}.
        - On Windows, a batch file must quote its own arguments.
        - On POSIX with shell=True, the started programs can read the values
          in their environment.

    With shell=False, put a Windows path in the template inside quotes, or its
    backslashes are removed.

    Recommendation: use shell=False. It carries any text unchanged.
"""

import asyncio
import logging
import ntpath
import os
import re
import shlex
import subprocess
import sys
import warnings
from collections.abc import AsyncIterator

from ..util.shell_command import shell_command_line
from .base import AIProvider, AnalysisRequest, AnalysisResult

logger = logging.getLogger(__name__)

# Security warning for shell=True usage
_SHELL_WARNING = (
    "Using shell=True with CustomCommandProvider. The command template is run "
    "as shell code, so it must come from a trusted source. Placeholder values "
    "cannot start a command, but some are refused. "
    "Consider using shell=False, which carries any text unchanged."
)

# Pattern to detect potentially dangerous characters in placeholder values
# Control characters (except tab, newline, carriage return) could be used for injection
_DANGEROUS_CHARS_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

_PLACEHOLDER_PATTERN = re.compile(
    r"\{(prompt|working_directory|results_directory|timeout)\}"
)

# What cmd.exe acts on, also inside double quotes: % and ! expand variables, "
# ends the quotes, and a line break ends the command
_CMD_SPECIAL_CHARS = '"%!^&|<>\r\n'
# What cmd.exe acts on only outside double quotes
_CMD_UNQUOTED_CHARS = "(),;="

# After one of these, the text of a shell command is no longer read by the plain
# rules for quotes that _posix_shell_command follows, or it is read as a number,
# which bash evaluates as code
_POSIX_MARKER = re.compile(r"`|\$\(|\$\[|\$\{(?!\w+\})")
_POSIX_UNQUOTED_MARKER = re.compile(r"<<|\$'|\(\(|\[\[(?=\s)|(?<![^\s;&|()<>])#")

# A placeholder here would complete the name of a variable for cmd.exe
_CMD_VARIABLE_START = re.compile(r"[%!]\w*$")
# A placeholder here is an array subscript, which bash reads as a number
_POSIX_SUBSCRIPT_START = re.compile(r"\[[^\]\s]*$")


def _validate_placeholder_value(name: str, value: str) -> None:
    """Validate a placeholder value for dangerous characters.

    Args:
        name: Name of the placeholder for error messages
        value: The value to validate

    Raises:
        ValueError: If the value contains dangerous characters
    """
    if _DANGEROUS_CHARS_PATTERN.search(value):
        raise ValueError(
            f"Placeholder {name} contains potentially dangerous control characters. "
            "This could indicate an injection attack attempt."
        )


def _refuse_characters(name: str, value: str, characters: str, advice: str) -> None:
    """Raise ValueError if the value holds one of the characters."""
    found = sorted(set(value) & set(characters))
    if found:
        listed = " ".join(repr(char) for char in found)
        raise ValueError(
            f"Placeholder {{{name}}} contains {listed}, which cmd.exe would act on. "
            f"{advice}"
        )


def _windows_shell_command(template: str, values: dict[str, str]) -> str:
    """Put the values into a command for cmd.exe.

    cmd.exe has no way to escape every character, so a value with a character
    it acts on is refused. The others are safe only inside double quotes as
    cmd.exe counts them: each one toggles, a backslash does not protect it, and
    outside quotes a caret does.

    Raises:
        ValueError: If a value or the place of a placeholder cannot be made safe
    """
    command = ""
    quoted = False
    escaped = False
    position = 0
    for match in _PLACEHOLDER_PATTERN.finditer(template):
        name = match[1]
        value = values[name]
        _refuse_characters(
            name, value, _CMD_SPECIAL_CHARS, "Use shell=False, which carries any text."
        )

        literal = template[position : match.start()]
        for char in literal:
            if escaped:
                escaped = False
            elif char == '"':
                quoted = not quoted
            elif char == "^" and not quoted:
                escaped = True
        command += literal

        before = template[match.start() - 1 : match.start()]
        follows_placeholder = position > 0 and not literal
        position = match.end()
        closes = template.startswith('"', position)

        if _CMD_VARIABLE_START.search(literal):
            raise ValueError(
                f"Placeholder {match[0]} follows % or !, so its value could choose "
                "a variable for cmd.exe to expand."
            )
        if quoted:
            command += value
            if closes:
                # The C runtime would read a backslash before the quote as \"
                command += _trailing_backslashes(command)
        elif closes or follows_placeholder or before in ("\\", '"', "^"):
            raise ValueError(
                f"Placeholder {match[0]} cannot be quoted where it stands. Put the "
                f'whole argument inside double quotes, as in "C:\\out\\{match[0]}".'
            )
        else:
            command += f'"{value}{_trailing_backslashes(value)}"'
    return command + template[position:]


def _trailing_backslashes(text: str) -> str:
    return text[len(text.rstrip("\\")) :]


def _posix_shell_command(
    template: str, values: dict[str, str]
) -> tuple[str, dict[str, str]]:
    """Put references to the values into a command for /bin/sh.

    The values travel in environment variables. The shell does not parse the
    content of a variable, so no value can change what the command does.

    Returns:
        The command, and the environment variables it needs

    Raises:
        ValueError: If a placeholder stands where a reference would not give the
            value, or where bash would evaluate it as a number
    """
    command = ""
    variables: dict[str, str] = {}
    quote = ""
    marker = ""
    position = 0
    while position < len(template):
        char = template[position]
        match = _PLACEHOLDER_PATTERN.match(template, position)
        if match:
            if marker:
                raise ValueError(
                    f"Placeholder {match[0]} comes after {marker} in the shell "
                    "command. If it is used as text, assign it to a shell variable "
                    f'first, as in p={match[0]}; tool "$(filter "$p")". '
                    "If it is used as a number, use shell=False."
                )
            if not quote and _POSIX_SUBSCRIPT_START.search(template[:position]):
                raise ValueError(
                    f"Placeholder {match[0]} is an array subscript, which bash would "
                    "evaluate. Use shell=False."
                )
            if quote != "'" and template[position - 1 : position] == "$":
                raise ValueError(
                    f"Placeholder {match[0]} directly follows $. "
                    f"Write {match[0]}, not ${match[0]}."
                )
            variable = f"QONTINUI_PLACEHOLDER_{match[1].upper()}"
            variables[variable] = values[match[1]]
            reference = f"${{{variable}}}"
            if quote == "'":
                reference = f"'\"{reference}\"'"
            elif not quote:
                reference = f'"{reference}"'
            command += reference
            position = match.end()
            continue

        length = 1
        if quote == "'":
            if char == "'":
                quote = ""
        elif char == "\\":
            if _PLACEHOLDER_PATTERN.match(template, position + 1):
                raise ValueError(
                    "A placeholder directly follows a backslash in the shell "
                    "command. Remove the backslash."
                )
            length = 2
        else:
            found = _POSIX_MARKER.match(template, position)
            if not found and not quote:
                found = _POSIX_UNQUOTED_MARKER.match(template, position)
            if found:
                marker = marker or found[0]
            if char == '"':
                quote = "" if quote else char
            elif char == "'" and not quote:
                quote = char
        command += template[position : position + length]
        position += length
    return command, variables


def _runs_in_cmd(program: str) -> bool:
    """Whether Windows runs the program through cmd.exe."""
    name = ntpath.basename(program).rstrip(". ").lower()
    return name in ("cmd", "cmd.exe") or name.endswith((".bat", ".cmd"))


class CustomCommandProvider(AIProvider):
    """AI provider that executes a user-defined command.

    This provider enables integration with any AI system by executing
    a custom command with configurable arguments.

    The command can use placeholders that will be replaced:
        {prompt} - The analysis prompt
        {working_directory} - The working directory
        {results_directory} - The automation results directory
        {timeout} - The timeout in seconds

    Example:
        # Use a custom Python script
        provider = CustomCommandProvider(
            command="python /path/to/my_ai.py --prompt {prompt}"
        )

        # Use a shell script
        provider = CustomCommandProvider(
            command="/path/to/analyze.sh {results_directory}"
        )

    Configuration:
        command: The command template to execute
        shell: Whether to execute via shell (default: False)
        capture_stderr: Whether to capture stderr (default: True)

    Security:
        No placeholder value can start a command. The template itself is
        trusted. See the module docstring for what is not guaranteed.

        shell=False passes every value unchanged as one argument, except to a
        batch file on Windows. With shell=True:
        - On Windows, a value with one of " % ! ^ & | < > or a line break is
          refused.
        - On POSIX, every value is accepted, but a placeholder may not come
          after a command substitution, a here-document, a comment or
          arithmetic. Assign it to a shell variable first:
          p={prompt}; tool "$(filter "$p")"
    """

    def __init__(
        self,
        command: str,
        shell: bool = False,
        capture_stderr: bool = True,
    ):
        """Initialize custom command provider.

        Args:
            command: Command template with optional placeholders
            shell: Execute via shell (the template then runs as shell code)
            capture_stderr: Capture stderr output
        """
        self._command = command
        self._shell = shell
        self._capture_stderr = capture_stderr

        # Emit security warning when shell=True
        if shell:
            warnings.warn(_SHELL_WARNING, UserWarning, stacklevel=2)
            logger.warning(_SHELL_WARNING)

    @property
    def name(self) -> str:
        """Get the provider name."""
        return "custom"

    @property
    def description(self) -> str:
        """Get provider description."""
        return f"Custom command: {self._command[:50]}..."

    def is_available(self) -> bool:
        """Check if the custom command is available.

        Returns:
            Always True (command availability checked at runtime)
        """
        # We cannot pre-check availability without knowing the placeholders
        # Runtime execution will fail if command is invalid
        return True

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """Run analysis synchronously.

        Args:
            request: The analysis request

        Returns:
            The analysis result
        """
        result = AnalysisResult(success=False, provider=self.name)

        try:
            logger.info("Executing custom AI command")

            if self._shell:
                cmd, env = self._build_shell_command(request)
                logger.debug(f"Command: {cmd}")
                # Start the shell explicitly; see shell_command_line for how
                # cmd.exe gets its command
                if sys.platform == "win32":
                    shell_cmd = shell_command_line("cmd.exe", "/c", cmd)
                else:
                    shell_cmd = shell_command_line("/bin/sh", "-c", cmd)
                proc = subprocess.run(
                    shell_cmd,
                    capture_output=True,
                    text=True,
                    timeout=request.timeout_seconds,
                    cwd=request.working_directory,
                    env=env,
                )
            else:
                cmd_args = self._build_arguments(request)
                logger.debug(f"Command: {cmd_args}")
                proc = subprocess.run(
                    cmd_args,
                    capture_output=True,
                    text=True,
                    timeout=request.timeout_seconds,
                    cwd=request.working_directory,
                )

            result.output = proc.stdout
            result.metadata["exit_code"] = proc.returncode

            if self._capture_stderr and proc.stderr:
                result.metadata["stderr"] = proc.stderr

            if proc.returncode == 0:
                result.success = True
                logger.info("Custom AI command completed successfully")
            else:
                result.error = (
                    proc.stderr or f"Command exited with code {proc.returncode}"
                )
                logger.error(f"Custom AI command failed: {result.error}")

        except subprocess.TimeoutExpired:
            result.error = f"Command timed out after {request.timeout_seconds} seconds"
            logger.error(result.error)

        except ValueError as e:
            # Validation errors (e.g., dangerous characters)
            result.error = f"Command validation failed: {e}"
            logger.error(result.error)

        except Exception as e:
            result.error = f"Failed to execute custom command: {e}"
            logger.error(result.error, exc_info=True)

        return result

    async def stream_analyze(self, request: AnalysisRequest) -> AsyncIterator[str]:
        """Stream analysis output asynchronously.

        Args:
            request: The analysis request

        Yields:
            Lines of output from the command
        """
        try:
            logger.info("Starting streaming custom AI command")

            if self._shell:
                cmd, env = self._build_shell_command(request)
                # The system's shell. Its command cannot be an argument of
                # create_subprocess_exec, which escapes quotes unlike cmd.exe
                process = await asyncio.create_subprocess_shell(
                    cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT if self._capture_stderr else None,
                    cwd=request.working_directory,
                    env=env,
                )
            else:
                # Direct execution
                cmd_args = self._build_arguments(request)
                process = await asyncio.create_subprocess_exec(
                    *cmd_args,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT if self._capture_stderr else None,
                    cwd=request.working_directory,
                )

            # Stream output
            if process.stdout:
                while True:
                    line = await process.stdout.readline()
                    if not line:
                        break
                    yield line.decode("utf-8", errors="replace")

            await process.wait()

        except TimeoutError:
            yield f"\n[ERROR: Command timed out after {request.timeout_seconds}s]\n"
            logger.error("Streaming command timed out")

        except ValueError as e:
            yield f"\n[ERROR: Command validation failed: {e}]\n"
            logger.error(f"Command validation failed: {e}")

        except Exception as e:
            yield f"\n[ERROR: {e}]\n"
            logger.error(f"Streaming command failed: {e}", exc_info=True)

    def _placeholder_values(self, request: AnalysisRequest) -> dict[str, str]:
        """Get the value of each placeholder.

        Raises:
            ValueError: If a value contains dangerous control characters
        """
        values = {
            "prompt": request.prompt,
            "working_directory": request.working_directory or "",
            "results_directory": request.results_directory,
            "timeout": str(request.timeout_seconds),
        }
        for name, value in values.items():
            _validate_placeholder_value(f"{{{name}}}", value)
        return values

    def _build_shell_command(
        self, request: AnalysisRequest
    ) -> tuple[str, dict[str, str] | None]:
        """Build the command text for the system's shell.

        Returns:
            Tuple of (command text, environment or None to inherit it)

        Raises:
            ValueError: If a value cannot be passed safely
        """
        values = self._placeholder_values(request)
        if sys.platform == "win32":
            return _windows_shell_command(self._command, values), None
        command, variables = _posix_shell_command(self._command, values)
        return command, {**os.environ, **variables}

    def _build_arguments(self, request: AnalysisRequest) -> list[str]:
        """Build the argument list for execution without a shell.

        The template is split first, so a value never becomes several arguments.

        Raises:
            ValueError: If a value cannot be passed safely
        """
        values = self._placeholder_values(request)
        templates = shlex.split(self._command)
        arguments = [
            _PLACEHOLDER_PATTERN.sub(lambda match: values[match[1]], template)
            for template in templates
        ]
        if sys.platform == "win32" and arguments and _runs_in_cmd(arguments[0]):
            self._check_batch_arguments(templates, arguments, values)
        return arguments

    @staticmethod
    def _check_batch_arguments(
        templates: list[str], arguments: list[str], values: dict[str, str]
    ) -> None:
        """Refuse what cmd.exe would act on in the arguments of a batch file.

        Windows starts a batch file through cmd.exe, which does not know the
        \\" that subprocess writes. subprocess puts quotes only around an
        argument that is empty or holds a space or a tab.

        Raises:
            ValueError: If a value or the template cannot be made safe
        """
        advice = "Name the program that the batch file starts instead."
        for template, argument in zip(templates, arguments, strict=True):
            names = _PLACEHOLDER_PATTERN.findall(template)
            if '"' in template and _PLACEHOLDER_PATTERN.search("".join(templates)):
                raise ValueError(
                    "An argument for a batch file contains a double quote, which "
                    f"cmd.exe would count as the end of a quoted value. {advice}"
                )
            refused = _CMD_SPECIAL_CHARS
            if not re.search(r"[ \t]", argument):
                refused += _CMD_UNQUOTED_CHARS
            for name in names:
                _refuse_characters(name, values[name], refused, advice)


class CustomScriptProvider(CustomCommandProvider):
    """Provider that executes a custom script file.

    This is a convenience wrapper around CustomCommandProvider that
    handles script path resolution and platform-specific execution.

    Example:
        provider = CustomScriptProvider(
            script_path="/path/to/analyze.py",
            interpreter="python",
        )
    """

    def __init__(
        self,
        script_path: str,
        interpreter: str | None = None,
        args: str = "",
    ):
        """Initialize custom script provider.

        Args:
            script_path: Path to script file
            interpreter: Script interpreter, one program (e.g., "python", "bash")
            args: Additional arguments for the script
        """
        if interpreter:
            command = f"{shlex.quote(interpreter)} {shlex.quote(script_path)} {args}"
        else:
            command = f"{shlex.quote(script_path)} {args}"

        super().__init__(command=command, shell=False, capture_stderr=True)

        self._script_path = script_path
        self._interpreter = interpreter

    @property
    def description(self) -> str:
        """Get provider description."""
        if self._interpreter:
            return f"Custom script: {self._interpreter} {self._script_path}"
        return f"Custom script: {self._script_path}"
