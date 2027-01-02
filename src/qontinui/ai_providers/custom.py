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
        - A placeholder that stands where a program name is expected
          ({prompt} x, env {prompt}, exec {prompt}) lets the value choose the
          program.
        - A program or builtin that takes code (sh -c, python -c, eval, ssh)
          gets the value as code.
        - bash runs code hidden in a value that is used as a number, an array
          subscript or a variable name, also through a variable:
          p={prompt}; echo $((p)), let, declare -i, [ -v {prompt} ],
          read {prompt}. The common forms are refused, not all of them.
        - On Windows, a value between two % or ! can choose what cmd.exe
          expands, as in "%NAME:{prompt}=x%". Only the plain form %{prompt}%
          is refused.
        - A value that begins with "-" may be read as an option. Write
          --prompt={prompt} instead of --prompt {prompt}.
        - On Windows, a batch file must quote its own arguments.
        - On POSIX with shell=True, the started programs can read the values
          in their environment.

    With shell=False, put a Windows path in the template inside quotes, or its
    backslashes are removed.

    Recommendation: use shell=False. It carries any text except control
    characters unchanged.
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

from ..util.process_tree import END_LIMIT_SECONDS, kill_process_tree, run_command
from ..util.shell_command import find_bash, shell_command_line
from .base import AIProvider, AnalysisRequest, AnalysisResult

logger = logging.getLogger(__name__)

# Security warning for shell=True usage
_SHELL_WARNING = (
    "Using shell=True with CustomCommandProvider. The command template is run "
    "as shell code, so it must come from a trusted source. Placeholder values "
    "cannot start a command, but some are refused. "
    "Consider using shell=False, which carries any text except control "
    "characters unchanged."
)

# Pattern to detect potentially dangerous characters in placeholder values
# Control characters (except tab, newline, carriage return) could be used for injection
_DANGEROUS_CHARS_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

_PLACEHOLDER_PATTERN = re.compile(r"\{(prompt|working_directory|results_directory|timeout)\}")

# What cmd.exe acts on, also inside double quotes: % and ! expand variables, "
# ends the quotes, and a line break ends the command
_CMD_SPECIAL_CHARS = '"%!^&|<>\r\n'
# What cmd.exe acts on only outside double quotes
_CMD_UNQUOTED_CHARS = "(),;="

# After one of these, the text of a shell command is no longer read by the plain
# rules for quotes that _posix_shell_command follows, or it is read as a number,
# which bash evaluates as code
_POSIX_MARKER = re.compile(r"`|\$\(|\$\[|\$\{(?!\w+\})")
_POSIX_UNQUOTED_MARKER = re.compile(r"<<|\$'|\(\(|\[\[(?=[\s(])")
# After one of these, a # starts a comment
_POSIX_WORD_ENDS = " \t\n;&|()<>"

# A placeholder after this is part of the name of a variable for cmd.exe, if the
# same character follows it
_CMD_VARIABLE_START = re.compile(r"([%!])[^%!\s\"\\/:]*$")
# A [ after this starts an array subscript, which bash reads as a number
_POSIX_SUBSCRIPT_START = re.compile(r"(?:\w|=\([^)]*)$")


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
    try:
        os.fsencode(value)
    except UnicodeEncodeError as e:
        raise ValueError(f"Placeholder {name} cannot be encoded for a command: {e}") from e


def _refuse_characters(name: str, value: str, characters: str, advice: str) -> None:
    """Raise ValueError if the value holds one of the characters."""
    found = sorted(set(value) & set(characters))
    if found:
        listed = " ".join(repr(char) for char in found)
        raise ValueError(
            f"Placeholder {{{name}}} contains {listed}, which cmd.exe would act on. {advice}"
        )


def _refuse_variable_name(template: str, match: re.Match[str]) -> None:
    """Raise ValueError if the value would name a variable for cmd.exe."""
    start = _CMD_VARIABLE_START.search(template[: match.start()])
    if start and start[1] in template[match.end() :]:
        raise ValueError(
            f"Placeholder {match[0]} stands between two {start[1]}, so its value "
            "could choose a variable for cmd.exe to expand."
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
        _refuse_variable_name(template, match)
        _refuse_characters(
            name, value, _CMD_SPECIAL_CHARS, "Use shell=False, which has no such limit."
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


def _posix_shell_command(template: str, values: dict[str, str]) -> tuple[str, dict[str, str]]:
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
    quote = ""  # The open quote, or # in a comment
    marker = ""
    subscripts = 0  # The number of open array subscripts
    previous = "\n"  # The character before, or a backslash if it is not special
    position = 0
    while position < len(template):
        char = template[position]
        match = _PLACEHOLDER_PATTERN.match(template, position)
        if match:
            if marker or quote == "#":
                raise ValueError(
                    f"Placeholder {match[0]} comes after {marker or quote} in the shell "
                    "command. If it is used as text, assign it to a shell variable "
                    f'first, as in p={match[0]}; tool "$(filter "$p")". '
                    "If it is used as a number, use shell=False."
                )
            if subscripts:
                raise ValueError(
                    f"Placeholder {match[0]} looks like an array subscript, which "
                    "bash would evaluate. If it is text, put the whole argument "
                    "inside double quotes. If not, use shell=False."
                )
            if previous == "$":
                raise ValueError(
                    f"Placeholder {match[0]} directly follows $. Write {match[0]}, not ${match[0]}."
                )
            variable = f"QONTINUI_PLACEHOLDER_{match[1].upper()}"
            variables[variable] = values[match[1]]
            reference = f"${{{variable}}}"
            if quote == "'":
                reference = f"'\"{reference}\"'"
            elif not quote:
                reference = f'"{reference}"'
            command += reference
            previous = "\\"
            position = match.end()
            continue

        length = 1
        if quote in ("'", "#"):
            if char == ("'" if quote == "'" else "\n"):
                quote = ""
            previous = char if char == "\n" else "\\"
        elif template.startswith("\\\n", position):
            # The shell removes a line continuation before it reads the text
            length = 2
        elif char == "\\":
            if _PLACEHOLDER_PATTERN.match(template, position + 1):
                raise ValueError(
                    "A placeholder directly follows a backslash in the shell "
                    "command. Remove the backslash."
                )
            length = 2
            previous = "\\"
        elif char == "#" and not quote and previous in _POSIX_WORD_ENDS:
            quote = "#"
        elif template.startswith("$$", position):
            length = 2
            previous = "\\"
        else:
            rest = template[position:].replace("\\\n", "")
            found = _POSIX_MARKER.match(rest)
            if not found and not quote:
                found = _POSIX_UNQUOTED_MARKER.match(rest)
            if found:
                marker = marker or found[0]
            if char == quote:
                quote = ""
            elif char in "'\"" and not quote:
                quote = char
            elif char == "[" and not quote:
                before = template[:position].replace("\\\n", "")
                if subscripts or _POSIX_SUBSCRIPT_START.search(before):
                    subscripts += 1
            elif char == "]" and not quote and subscripts:
                subscripts -= 1
            previous = char
        command += template[position : position + length]
        position += length
    return command, variables


def _check_cmd_arguments(
    templates: list[str], arguments: list[str], values: dict[str, str]
) -> None:
    """Refuse what cmd.exe would act on in the arguments of a program it runs.

    Windows starts a batch file through cmd.exe, which does not know the \\" that
    subprocess writes. subprocess puts quotes only around an argument that is
    empty or holds a space or a tab, and cmd /c may remove them again.

    Raises:
        ValueError: If a value or the template cannot be made safe
    """
    program = ntpath.basename(arguments[0]).rstrip(". ").lower()
    is_cmd = program in ("cmd", "cmd.exe")
    if not is_cmd and not program.endswith((".bat", ".cmd")):
        return
    advice = "Name the program that the batch file or cmd starts instead."
    if any('"' in template for template in templates) and any(
        _PLACEHOLDER_PATTERN.search(template) for template in templates
    ):
        raise ValueError(
            "An argument for a batch file or cmd contains a double quote, which "
            f"cmd.exe would count as the end of a quoted value. {advice}"
        )
    for template, argument in zip(templates, arguments, strict=True):
        refused = _CMD_SPECIAL_CHARS
        if is_cmd or not re.search(r"[ \t]", argument):
            refused += _CMD_UNQUOTED_CHARS
        for match in _PLACEHOLDER_PATTERN.finditer(template):
            _refuse_variable_name(template, match)
            _refuse_characters(match[1], values[match[1]], refused, advice)


async def _end_process(process: asyncio.subprocess.Process) -> None:
    """End a command that still runs and close its output."""
    try:
        if process.returncode is None:
            kill_process_tree(process.pid)
            async with asyncio.timeout(END_LIMIT_SECONDS):
                # Unlike wait(), this also reads what is left of the output
                await process.communicate()
    except TimeoutError:
        logger.warning("A program that was not found still holds the output")
    except Exception:
        # Raised, it would replace a cancellation or the closing of the stream
        logger.warning("Could not end the command cleanly", exc_info=True)
    finally:
        # asyncio closes it only at the end of the output, which does not come
        # when lines are left unread or a background program holds it
        process._transport.close()  # type: ignore[attr-defined]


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

        Control characters are always refused. shell=False passes every other
        value unchanged as one argument, except to cmd or a batch file on
        Windows. With shell=True:
        - On Windows, a value with one of " % ! ^ & | < > or a line break is
          refused.
        - On POSIX, every other value is accepted, but a placeholder may not
          stand in a comment, or anywhere after a command substitution, a
          here-document or here-string, ${x:-y}, $'...', arithmetic or [[.
          Assign it to a shell variable first:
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
            try:
                command, env = self._build_command(request)
            except ValueError as e:
                result.error = f"Command validation failed: {e}"
                logger.error(result.error)
                return result

            logger.info("Executing custom AI command")
            logger.debug(f"Command: {command}")

            if isinstance(command, str):
                # Start the shell explicitly; see shell_command_line for how
                # cmd.exe gets its command
                if sys.platform == "win32":
                    shell_cmd = shell_command_line("cmd.exe", "/c", command)
                else:
                    shell_cmd = shell_command_line("/bin/sh", "-c", command)
                proc = run_command(
                    shell_cmd,
                    timeout=request.timeout_seconds,
                    cwd=request.working_directory,
                    env=env,
                )
            else:
                proc = run_command(
                    command,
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
                result.error = proc.stderr or f"Command exited with code {proc.returncode}"
                logger.error(f"Custom AI command failed: {result.error}")

        except subprocess.TimeoutExpired:
            result.error = f"Command timed out after {request.timeout_seconds} seconds"
            logger.error(result.error)

        except Exception as e:
            result.error = f"Failed to execute custom command: {e}"
            logger.error(result.error, exc_info=True)

        return result

    async def stream_analyze(self, request: AnalysisRequest) -> AsyncIterator[str]:
        """Stream analysis output asynchronously.

        The time limit is for the command, and ends it also while the caller
        does something else between two lines, unless the caller blocks the
        event loop. The lines of a command that ended in time can be read after
        the limit too, unless something blocked the event loop at the limit
        during a read. The reads after the limit wait END_LIMIT_SECONDS at most
        in total for what is then still in the pipe.

        When the stream stops early, the command and the programs that it
        started are ended. A program whose own parent has already ended is not
        found: it keeps running, and if it holds the output, the stream waits
        for it until the limit. To stop early, close the stream
        (contextlib.aclosing). Leaving the loop is not enough: Python closes
        the stream only when it collects it.

        Args:
            request: The analysis request

        Yields:
            Lines of output from the command
        """
        try:
            try:
                command, env = self._build_command(request)
            except ValueError as e:
                yield f"\n[ERROR: Command validation failed: {e}]\n"
                logger.error(f"Command validation failed: {e}")
                return

            logger.info("Starting streaming custom AI command")
            loop = asyncio.get_running_loop()
            deadline = loop.time() + request.timeout_seconds

            if isinstance(command, str):
                # The system's shell. Its command cannot be an argument of
                # create_subprocess_exec, which escapes quotes unlike cmd.exe
                process = await asyncio.create_subprocess_shell(
                    command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT if self._capture_stderr else None,
                    cwd=request.working_directory,
                    env=env,
                )
            else:
                # Direct execution
                process = await asyncio.create_subprocess_exec(
                    *command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT if self._capture_stderr else None,
                    cwd=request.working_directory,
                )

            expired = False

            def expire() -> None:
                # timeout_at below counts only while the caller reads
                nonlocal expired
                if process.returncode is None:
                    # First True, in case the kill raises an exception
                    expired = True
                    expired = kill_process_tree(process.pid)

            timer = loop.call_at(deadline, expire)
            # The caller may be late. If the command ended in time, its last
            # output is still wanted, so reads after the deadline get this time
            time_left = END_LIMIT_SECONDS
            try:
                if process.stdout:
                    while True:
                        if expired:
                            raise TimeoutError
                        began = loop.time()
                        late = began >= deadline
                        async with asyncio.timeout_at(began + time_left if late else deadline):
                            line = await process.stdout.readline()
                        if late:
                            time_left -= loop.time() - began
                        if not line:
                            break
                        yield line.decode("utf-8", errors="replace")

                async with asyncio.timeout_at(max(deadline, loop.time() + time_left)):
                    await process.wait()
                if expired:
                    # The kill looks like an ordinary end of the output
                    raise TimeoutError
            finally:
                timer.cancel()
                await _end_process(process)

        except TimeoutError:
            yield f"\n[ERROR: Command timed out after {request.timeout_seconds}s]\n"
            logger.error("Streaming command timed out")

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

    def _build_command(
        self, request: AnalysisRequest
    ) -> tuple[str | list[str], dict[str, str] | None]:
        """Build the text for the system's shell, or the arguments without one.

        Returns:
            Tuple of (command, environment or None to inherit it)

        Raises:
            ValueError: If the command cannot be built safely
        """
        if self._shell:
            return self._build_shell_command(request)
        return self._build_arguments(request), None

    def _build_shell_command(self, request: AnalysisRequest) -> tuple[str, dict[str, str] | None]:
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
        if sys.platform == "win32" and arguments:
            _check_cmd_arguments(templates, arguments, values)
        return arguments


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

        Raises:
            FileNotFoundError: For "bash", if Windows has no bash but that of WSL
        """
        if interpreter:
            if interpreter == "bash" and sys.platform == "win32":
                interpreter = find_bash()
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
