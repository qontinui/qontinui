"""How to hand a command to a shell."""

import platform


def shell_command_line(executable: str, flag: str, command: str) -> str | list[str]:
    """What to start, so that the shell gets the command as it was written.

    Windows joins a list into one line and puts a backslash before each quote.
    cmd.exe does not know that notation: it takes the rest of its line as it
    stands, and with /s removes only the outer quotes.
    """
    if executable == "cmd.exe" and platform.system() == "Windows":
        return f'{executable} /s {flag} "{command}"'
    return [executable, flag, command]
