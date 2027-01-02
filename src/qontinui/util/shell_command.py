"""How to hand a command to a shell."""

import os
import platform
import shutil
from pathlib import Path


def shell_command_line(executable: str, flag: str, command: str) -> str | list[str]:
    """What to start, so that the shell gets the command as it was written.

    Windows joins a list into one line and puts a backslash before each quote.
    cmd.exe does not know that notation: it takes the rest of its line as it
    stands, and with /s removes only the outer quotes.
    """
    if executable == "cmd.exe" and platform.system() == "Windows":
        return f'{executable} /s {flag} "{command}"'
    return [executable, flag, command]


def find_bash() -> str:
    """Get a bash for Windows that knows the paths of Windows, as that of Git does.

    Windows looks for a bare "bash.exe" in its own folder before PATH, and there
    it is the launcher of WSL. That one runs the command on another system, which
    does not know a path such as C:\\script.sh, or fails where WSL has no system.
    """
    folders = [Path(name.strip('"')) for name in os.environ.get("PATH", "").split(os.pathsep)]
    git = shutil.which("git")
    if git:
        # It is in the folder cmd, bin or mingw64/bin of its installation
        folders += [parent / "bin" for parent in Path(git).resolve().parents[1:3]]
    for variable, name in (("ProgramFiles", "Git"), ("LOCALAPPDATA", "Programs/Git")):
        if variable in os.environ:
            folders.append(Path(os.environ[variable], name, "bin"))

    for folder in folders:
        # An empty entry of PATH is no folder, and not the current one either
        if folder.is_absolute() and not _has_wsl_launcher(folder):
            bash = folder / "bash.exe"
            # Path.is_file() would raise an error for one that may not be read
            if os.path.isfile(bash):
                return str(bash)
    raise FileNotFoundError(
        "No bash for Windows was found. Install Git for Windows, or add the folder of another "
        "bash.exe to PATH. That of WSL is not used, as it does not know the paths of Windows"
    )


def _has_wsl_launcher(folder: Path) -> bool:
    """Whether a bash.exe in this folder is that of WSL: of Windows, or of its store."""
    names = {part.lower() for part in folder.parts}
    return not names.isdisjoint({"system32", "sysnative", "syswow64", "windowsapps"})
