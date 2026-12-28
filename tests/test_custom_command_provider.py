"""Tests for placeholder values in the custom command AI provider.

A placeholder value is data. The tests with a real shell give the provider a
value that tries to leave a file behind. Each checks first that there is no such
file and only then the error or the output, so a failure says which one it is.
"""

import asyncio
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from qontinui.ai_providers import (
    AnalysisRequest,
    CustomCommandProvider,
    CustomScriptProvider,
    custom,
)

pytestmark = pytest.mark.filterwarnings("ignore:Using shell=True")

REFUSED = "Command validation failed"
on_windows = pytest.mark.skipif(sys.platform != "win32", reason="needs cmd.exe")
on_posix = pytest.mark.skipif(sys.platform == "win32", reason="needs /bin/sh")

SHOW_ARGUMENTS = "import json, sys\nprint(json.dumps(sys.argv[1:]))\nsys.stdout.flush()\n"


def make_request(prompt="", results="results", cwd=None):
    return AnalysisRequest(
        prompt=prompt,
        working_directory=str(cwd) if cwd else None,
        results_directory=results,
        timeout_seconds=60,
    )


# The rules of both platforms, on every system


@pytest.fixture
def build(monkeypatch):
    """Return what the provider would start on a platform, or its error."""

    def _build(platform, template, prompt="", shell=True, results="results"):
        started = {}

        def run(args, **options):
            started.update(args=args, env=options.get("env"))
            return SimpleNamespace(stdout="", stderr="", returncode=0)

        # Only the module's own view: asyncio and subprocess read the real one
        monkeypatch.setattr(custom, "sys", SimpleNamespace(platform=platform))
        monkeypatch.setattr(
            custom,
            "subprocess",
            SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired),
        )
        monkeypatch.setattr(custom, "shell_command_line", lambda executable, flag, command: command)
        provider = CustomCommandProvider(template, shell=shell)
        result = provider.analyze(make_request(prompt, results))
        return SimpleNamespace(args=started.get("args"), env=started.get("env"), error=result.error)

    return _build


def assert_refused(built, *mentions):
    assert built.args is None, "the command was started"
    assert REFUSED in built.error
    for mention in mentions:
        assert mention in built.error


@pytest.mark.parametrize("char", ['"', "%", "!", "^", "&", "|", "<", ">", "\r", "\n"])
@pytest.mark.parametrize("template", ["tool {prompt}", 'tool "{prompt}"'])
def test_windows_shell_refuses_what_cmd_acts_on(build, template, char):
    built = build("win32", template, f"a{char}b")
    assert_refused(built, "{prompt}", repr(char), "shell=False")


@pytest.mark.parametrize(
    ("template", "value", "command"),
    [
        ("tool {prompt}", "two words", 'tool "two words"'),
        ("tool --prompt={prompt}", "it's", 'tool --prompt="it\'s"'),
        ("tool {prompt}", "", 'tool ""'),
        ("tool {prompt} next", "C:\\out\\", 'tool "C:\\out\\\\" next'),
        ('tool "{prompt}" next', "C:\\out\\", 'tool "C:\\out\\\\" next'),
        ('tool "{prompt} x"', "C:\\out\\", 'tool "C:\\out\\ x"'),
        ('tool "C:\\{prompt}" next', "", 'tool "C:\\\\" next'),
        ("tool {prompt}", "C:\\Program Files (x86)", 'tool "C:\\Program Files (x86)"'),
        ('tool "{prompt}"', "C:\\Program Files (x86)", 'tool "C:\\Program Files (x86)"'),
        ('tool "%OUT%{prompt}"', "a", 'tool "%OUT%a"'),
        ('tool "Hello!{prompt}"', "a", 'tool "Hello!a"'),
        ("for %i in (*) do tool {prompt} %i", "a", 'for %i in (*) do tool "a" %i'),
        ("tool %TEMP%\\x {prompt} %OUT%", "a", 'tool %TEMP%\\x "a" %OUT%'),
        ('tool "%TEMP%\\{prompt}"', "a", 'tool "%TEMP%\\a"'),
        ("tool {prompt}", "{results_directory}", 'tool "{results_directory}"'),
        # A caret keeps a quote from counting, but only outside quotes
        ('echo ^" {prompt}', "x) y", 'echo ^" "x) y"'),
        ('echo "^" {prompt}', "x) y", 'echo "^" "x) y"'),
    ],
)
def test_windows_shell_quotes_the_other_values(build, template, value, command):
    built = build("win32", template, value)
    assert not built.error
    assert built.args == command


def test_windows_shell_joins_placeholders_inside_quotes(build):
    built = build("win32", 'tool "{results_directory}{prompt}" next', "", results="C:\\")
    assert built.args == 'tool "C:\\\\" next'


@pytest.mark.parametrize(
    "template",
    [
        "tool C:\\{prompt}",
        'tool "a"{prompt}',
        "tool ^{prompt}",
        "tool {timeout}{prompt}",
        'tool {prompt}"a"',
        "echo %{prompt}%",
        'echo "%{prompt}%"',
        'echo "!{prompt}!"',
        'echo "%SECRET{prompt}%"',
        'echo "%MY-{prompt}%"',
    ],
)
def test_windows_shell_refuses_a_place_it_cannot_quote(build, template):
    assert_refused(build("win32", template, "x"), "{prompt}")


def test_an_unused_value_is_not_checked(build):
    assert build("win32", "tool {prompt}", "x", results="100%").args == 'tool "x"'


@pytest.mark.parametrize("platform", ["win32", "linux"])
@pytest.mark.parametrize("shell", [True, False])
def test_control_characters_are_refused(build, platform, shell):
    assert_refused(build(platform, "tool {prompt}", "a\x00b", shell), "{prompt}")


@pytest.mark.parametrize("platform", ["win32", "linux"])
@pytest.mark.parametrize(
    "value",
    ["two words --evil", "it's", '"', "", "a\nb", "{results_directory}", "$(x) %x% & y"],
)
def test_without_a_shell_a_value_is_one_argument(build, platform, value):
    built = build(platform, "tool {prompt} --prompt={prompt} end", value, shell=False)
    assert built.args == ["tool", value, f"--prompt={value}", "end"]


@pytest.mark.parametrize(
    "program",
    ["tool.cmd", "tool.BAT", "'C:\\my dir\\tool.CMD. '", "cmd /c tool", "CMD.exe /c tool"],
)
@pytest.mark.parametrize(
    "value", ["a%b", "a&b", 'a"b', "a!b", "a\nb", "a)b", "a=b", "a,b", "a;b", "a(b"]
)
def test_a_batch_file_gets_no_value_that_cmd_acts_on(build, program, value):
    built = build("win32", f"{program} {{prompt}}", value, shell=False)
    assert_refused(built, "{prompt}", "Name the program")


def test_a_batch_file_named_by_a_value_is_checked(build):
    built = build("win32", "{results_directory} {prompt}", "a&b", shell=False, results="t.cmd")
    assert_refused(built, "{prompt}")


@pytest.mark.parametrize("template", ['cmd /c "tool {prompt}"', "cmd /c tool {prompt}"])
def test_cmd_gets_no_parenthesis_even_with_a_space(build, template):
    # cmd removes the outer quotes that subprocess writes
    assert_refused(build("win32", template, "x) y", shell=False), "{prompt}")


def test_a_batch_file_gets_no_chosen_variable(build):
    assert_refused(build("win32", "tool.cmd %{prompt}%", "PATH", shell=False), "two %")


def test_a_batch_file_gets_values_that_stand_in_quotes(build):
    value = "C:\\Program Files (x86)"
    built = build("win32", "tool.cmd {prompt}", value, shell=False)
    assert built.args == ["tool.cmd", value]


@pytest.mark.parametrize("template", ["""'{"q": "{prompt}"}'""", """'a"b' {prompt}"""])
def test_a_batch_file_gets_no_quote_from_the_template(build, template):
    built = build("win32", f"tool.cmd {template}", "x) y", shell=False)
    assert_refused(built, "double quote")


@pytest.mark.parametrize(
    ("template", "command"),
    [
        ("tool {prompt}", 'tool "${V}"'),
        ('tool "a {prompt}"', 'tool "a ${V}"'),
        ("tool 'a {prompt}'", "tool 'a '\"${V}\"''"),
        ("tool --prompt={prompt}", 'tool --prompt="${V}"'),
        ('tool "# {prompt}"', 'tool "# ${V}"'),
        ("tool a#b {prompt}", 'tool a#b "${V}"'),
        ('cd "${HOME}" && tool {prompt}', 'cd "${HOME}" && tool "${V}"'),
        ('p={prompt}; tool "$(filter "$p")"', 'p="${V}"; tool "$(filter "$p")"'),
        ("tool '$(x) `' {prompt}", "tool '$(x) `' \"${V}\""),
        ("ls [[:digit:]]*; tool {prompt}", 'ls [[:digit:]]*; tool "${V}"'),
        ("tool \\${prompt} $${prompt}", 'tool \\$"${V}" $$"${V}"'),
        ("# don't\ntool {prompt}", '# don\'t\ntool "${V}"'),
        ('tool \\ #"\n{prompt}"', 'tool \\ #"\n${V}"'),
        ('tool a\\\n#"\n{prompt}"', 'tool a\\\n#"\n${V}"'),
        ("tool 'x[' # a[1\ntool {prompt}", "tool 'x[' # a[1\ntool \"${V}\""),
        ("tool 'cost ${prompt}'", "tool 'cost $'\"${V}\"''"),
        ("tool [{prompt}] x[1] {prompt}", 'tool ["${V}"] x[1] "${V}"'),
        ('[ -f {prompt} ] && tool "a[{prompt}]"', '[ -f "${V}" ] && tool "a[${V}]"'),
        ("tool \\$\\( {prompt}", 'tool \\$\\( "${V}"'),
    ],
)
def test_the_posix_command_does_not_depend_on_the_value(build, template, command):
    variable = "QONTINUI_PLACEHOLDER_PROMPT"
    for value in ("x", "", "$(echo RAN)", "a'b\"c\\", "{results_directory}"):
        built = build("linux", template, value)
        assert not built.error
        assert built.args == command.replace("V", variable)
        assert built.env[variable] == value
        assert built.env.keys() >= os.environ.keys()


# Templates in which a value could be read as code, or would arrive changed
POSIX_REFUSED = [
    "echo ${prompt}",
    'echo "${prompt}"',
    "echo \\{prompt}",
    'echo "\\{prompt}"',
    'echo "$(echo "{prompt}")"',
    "echo `echo {prompt}`",
    'echo "${X:-{prompt}}"',
    "echo $'{prompt}'",
    "cat <<EOF\n{prompt}\n./x.sh\nEOF",
    "echo ok # {prompt}",
    "# {prompt}",
    "echo ok;# {prompt}",
    "echo $(( {prompt} ))",
    "(( x = {prompt} ))",
    "echo $[ {prompt} ]",
    "[[ {prompt} -eq 1 ]]",
    "[[(1 -eq {prompt})]]",
    "a[{prompt}]=1",
    'a["{prompt}"]=1',
    "a[1 + {prompt}]=1",
    "a=([{prompt}]=1)",
    "a=([0]=x [{prompt}]=1)",
    "a[b[0]+{prompt}]=1",
    "a\\\n[{prompt}]=1",
    # The # does not start a comment, so the text after it counts
    "echo \\ #$((\n{prompt} ))",
    "echo a\\\n#$((\n{prompt} ))",
    'echo ""#$((\n{prompt} ))',
    # The shell removes the line continuation
    'echo "$\\\n(( {prompt} ))"',
    "$\\\n{prompt}",
]


@pytest.mark.parametrize("template", POSIX_REFUSED)
def test_posix_shell_refuses_a_place_for_every_value(build, template):
    for value in ("x", "a[$(: > ran)]"):
        assert_refused(build("linux", template, value))


@pytest.mark.parametrize("script", ["/opt/my tools/run.py", "C:\\my dir\\run.py", "/opt/it's.py"])
def test_the_script_provider_keeps_paths_whole(build, script):
    build("linux", "tool")
    started = {}

    def run(args, **options):
        started["args"] = args
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    custom.subprocess.run = run
    provider = CustomScriptProvider(script, "/opt/my python", "--prompt {prompt}")
    provider.analyze(make_request("two words"))
    assert started["args"] == ["/opt/my python", script, "--prompt", "two words"]


# Real programs and shells


@pytest.fixture(params=["analyze", "stream_analyze"])
def run_provider(request, tmp_path):
    """Run a command in tmp_path and return its output or error text."""

    def _run(template, prompt="", shell=True, results="results"):
        provider = CustomCommandProvider(template, shell=shell)
        analysis = make_request(prompt, results, tmp_path)
        if request.param == "analyze":
            result = provider.analyze(analysis)
            return result.output if result.success else str(result.error)

        async def collect():
            return "".join([line async for line in provider.stream_analyze(analysis)])

        return asyncio.run(collect())

    return _run


@pytest.fixture
def no_new_file(tmp_path):
    """Return a check that a command left nothing behind in tmp_path."""

    def _check(*expected):
        assert sorted(path.name for path in tmp_path.iterdir()) == sorted(expected)

    return _check


@pytest.fixture
def show_arguments(tmp_path):
    """A command that prints its arguments as JSON."""
    script = tmp_path / "show arguments.py"
    script.write_text(SHOW_ARGUMENTS)
    return f'"{sys.executable}" "{script}"'


@pytest.mark.parametrize("value", ['" & type nul> ran & rem "', "$(: > ran)", "it's\n-n"])
def test_a_program_gets_any_value_unchanged(run_provider, show_arguments, value):
    command = f"{show_arguments} {{prompt}} end"
    if sys.platform == "win32":
        command = command.replace("\\", "/")
    assert json.loads(run_provider(command, value, shell=False)) == [value, "end"]


HOSTILE_POSIX = [
    "$(: > ran)",
    "`: > ran`",
    "'; : > ran #",
    '"; : > ran #',
    "x\n: > ran #",
    "a[$(: > ran)]",
    "two  words *",
    "\\",
    "",
]


@on_posix
@pytest.mark.parametrize("value", HOSTILE_POSIX)
@pytest.mark.parametrize("template", ["{prompt}", '"{prompt}"', "'{prompt}'"])
def test_sh_gets_the_exact_value(run_provider, no_new_file, template, value):
    output = run_provider(f"printf '<%s>' {template}", value)
    no_new_file()
    assert output == f"<{value}>"


@on_posix
def test_sh_does_not_fill_a_placeholder_inside_a_value(run_provider, no_new_file):
    output = run_provider("printf '<%s>' {prompt}", "x{results_directory}", results="a; : > ran")
    no_new_file()
    assert output == "<x{results_directory}>"


@on_posix
@pytest.mark.parametrize("template", POSIX_REFUSED)
@pytest.mark.parametrize("value", ["$(: > ran)", "x\n: > ran #", "a[$(: > ran)]", "EOF"])
def test_sh_does_not_start_with_a_refused_template(
    run_provider, no_new_file, tmp_path, template, value
):
    script = tmp_path / "x.sh"
    script.write_text("#!/bin/sh\n: > ran\n")
    script.chmod(0o755)
    output = run_provider(template, value)
    no_new_file("x.sh")
    assert REFUSED in output


@on_posix
@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("value", HOSTILE_POSIX)
@pytest.mark.parametrize("template", ["{prompt}", '"{prompt}"', "'{prompt}'"])
def test_bash_as_sh_gets_the_exact_value(build, tmp_path, no_new_file, template, value):
    built = build("linux", f"printf '<%s>' {template}", value)
    result = subprocess.run(
        ["bash", "--posix", "-c", built.args],
        env=built.env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    no_new_file()
    assert result.stdout == f"<{value}>"


QUOTE_AND_COMMAND = '" & type nul> ran & rem "'


@on_windows
@pytest.mark.parametrize(
    ("template", "value"),
    [
        pytest.param("echo {prompt}", "x & type nul> ran & rem", id="W1"),
        pytest.param('echo "{prompt}"', QUOTE_AND_COMMAND, id="W2"),
        pytest.param('echo "{prompt}"', "%HOSTILE%", id="W3"),
    ],
)
def test_cmd_runs_no_command_from_a_value(run_provider, no_new_file, monkeypatch, template, value):
    monkeypatch.setenv("HOSTILE", QUOTE_AND_COMMAND)
    output = run_provider(template, value)
    no_new_file()
    assert REFUSED in output


@on_windows
def test_cmd_does_not_leave_a_block_at_a_parenthesis(run_provider, no_new_file):  # W4
    output = run_provider("if exist nowhere (echo {prompt})", "x) else mkdir ran")
    no_new_file()
    assert output == ""


@on_windows
@pytest.mark.parametrize(
    ("arguments", "value"),
    [
        pytest.param("{prompt}", "x&type nul>ran", id="W5"),
        pytest.param("{prompt}", "x%HOSTILE%", id="W6"),
        pytest.param("{prompt}", QUOTE_AND_COMMAND, id="W7"),
        pytest.param("""'{"q": "{prompt}"}'""", "x) else mkdir ran", id="W10"),
    ],
)
def test_a_batch_file_runs_no_command_from_a_value(
    run_provider, no_new_file, tmp_path, monkeypatch, arguments, value
):
    monkeypatch.setenv("HOSTILE", "& type nul> ran & rem")
    batch_file = tmp_path / "tool.cmd"
    batch_file.write_text("@if exist nowhere ( echo %* )\n")
    output = run_provider(f"{shlex.quote(str(batch_file))} {arguments}", value, shell=False)
    no_new_file("tool.cmd")
    assert REFUSED in output


@on_windows
def test_cmd_as_a_program_does_not_leave_a_block(run_provider, no_new_file):  # W11
    template = 'cmd /c "if exist nowhere (echo {prompt})"'
    output = run_provider(template, "x) else mkdir ran", shell=False)
    no_new_file()
    assert REFUSED in output


@on_windows
@pytest.mark.parametrize("value", ["two words", "C:\\Program Files (x86)\\"])
@pytest.mark.parametrize("placeholder", ["{prompt}", '"{prompt}"'])
@pytest.mark.parametrize("shell", [True, False])
def test_a_program_on_windows_gets_one_argument(  # W8
    run_provider, show_arguments, placeholder, value, shell
):
    command = f"{show_arguments} {placeholder} end"
    if not shell:
        command = command.replace("\\", "/")
    assert json.loads(run_provider(command, value, shell=shell)) == [value, "end"]


def test_the_placeholder_names_are_the_documented_ones():
    documented = re.findall(r"^ +\{(\w+)\} - ", CustomCommandProvider.__doc__, re.MULTILINE)
    template = " ".join(f"{{{name}}}" for name in documented)
    command = CustomCommandProvider(template)._build_command(make_request("p", "r", "w"))
    assert command == (["p", "w", "r", "60"], None)


@on_posix
def test_a_value_that_cannot_be_encoded_is_refused(build):
    assert_refused(build("linux", "tool {prompt}", "\ud800"), "cannot be encoded")


def test_a_value_of_the_wrong_type_gives_an_error_result():
    request = make_request("p", Path("r"))
    result = CustomCommandProvider("tool {results_directory}").analyze(request)
    assert not result.success
    assert "Failed to execute" in str(result.error)


def test_output_that_is_not_text_is_not_a_refusal(run_provider, tmp_path):
    script = tmp_path / "bytes.py"
    script.write_text(r"import sys; sys.stdout.buffer.write(b'a\xff\xfe')")
    python = sys.executable.replace("\\", "/")
    output = run_provider(f'"{python}" bytes.py', shell=False)
    assert output.startswith("a")
    assert REFUSED not in output


def test_a_line_too_long_to_stream_is_not_a_refusal(run_provider, tmp_path):
    (tmp_path / "long.py").write_text("print('x' * 200_000)")
    python = sys.executable.replace("\\", "/")
    output = run_provider(f'"{python}" long.py', shell=False)
    assert output
    assert REFUSED not in output
