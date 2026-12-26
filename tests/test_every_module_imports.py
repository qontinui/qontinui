"""Every module under qontinui imports on its own.

A wrong import path is only seen when the module is loaded, and a circular import
only when that module is the first one loaded. So each module is imported in its own
process. The processes are forked along the package tree: once ``qontinui.a`` is
imported, each module below it gets a fork of that process. That is the state a fresh
``import qontinui.a.b`` would reach, without paying for the parents every time.

An import inside a function runs only when the function is called, and one under
``TYPE_CHECKING`` never runs. The last part of this file reads those from the source
and checks that the module and the name exist.

This file is also the program that does the walk: ``python -P <this file> SRC RESULTS``.
"""

import ast
import json
import os
import signal
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGE = "qontinui"
WALK_TIMEOUT = 600

# Packages that a plain install does not bring: those of the extras in pyproject.toml,
# of one operating system, and those a user installs for one feature. Only a module
# that needs one of these may fail to import.
OPTIONAL = {
    *("accelerate", "bitsandbytes", "easyocr", "paddleocr", "paddle", "timm"),
    *("sentence_transformers", "torch", "torchvision", "transformers", "ultralytics"),
    *("AppKit", "ApplicationServices", "Quartz", "comtypes", "gi", "pyatspi"),
    *("uiautomation", "sam3", "segment_anything"),
}


def _module_name(path: Path, src: Path) -> str:
    parts = path.relative_to(src).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _modules(src: Path) -> list[str]:
    """Names from the files, because pkgutil skips folders without an __init__.py."""
    return sorted(_module_name(p, src) for p in (src / PACKAGE).rglob("*.py"))


# --- the walk, run in a subprocess ---------------------------------------------------


def _external_imports(src: Path) -> set[str]:
    names: set[str] = set()
    for path in (src / PACKAGE).rglob("*.py"):
        for node in ast.parse(path.read_bytes()).body:
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module)
    return {n for n in names if n.split(".")[0] != PACKAGE}


def _has_main_guard(path: Path) -> bool:
    return any(
        isinstance(node, ast.If) and "__name__" in ast.dump(node.test)
        for node in ast.parse(path.read_bytes()).body
    )


def _classify(error: BaseException) -> tuple[str, str]:
    """Return ("fail" or "skip", reason) for an exception raised by an import.

    A module may turn one ImportError into another, so the whole chain counts. Any
    other fault wins over a missing optional package.
    """
    missing = None
    link: BaseException | None = error
    while link is not None:
        if isinstance(link, ImportError) and link.name:
            optional = link.name.split(".")[0] in OPTIONAL
            if not (optional and isinstance(link, ModuleNotFoundError)):
                return "fail", f"{type(link).__name__}: {link}"
            missing = missing or str(link)
        link = link.__cause__ or link.__context__
    if missing is not None and isinstance(error, ImportError):
        return "skip", missing
    where = traceback.extract_tb(error.__traceback__)[-1]
    return "fail", f"{type(error).__name__}: {error} ({where.filename}:{where.lineno})"


class _Walk:
    def __init__(self, src: Path, results: Path) -> None:
        self.src = src
        self.results = os.open(results, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        # A process takes a byte from this pipe before it imports and puts it back after.
        self.free, self.release = os.pipe()
        os.write(self.release, b"." * min(4, os.cpu_count() or 1))

    def record(self, module: str, outcome: str, reason: str = "") -> None:
        line = json.dumps([module, outcome, reason]) + "\n"
        os.write(self.results, line.encode())

    def load(self, path: Path) -> bool:
        module = _module_name(path, self.src)
        # Imported under its own name, a __main__ module does nothing if it has the
        # usual guard. Without one the import would start the program.
        if path.name == "__main__.py" and not _has_main_guard(path):
            self.record(module, "fail", 'no `if __name__ == "__main__"` guard')
            return False
        try:
            __import__(module)
        except BaseException as error:  # noqa: BLE001 - SystemExit is a finding too
            self.record(module, *_classify(error))
            return False
        self.record(module, "pass")
        return True

    def contents(self, folder: Path) -> None:
        """Import everything in folder, each entry in a fork of this process."""
        forks: list[tuple[int, Path]] = []
        for entry in sorted(folder.iterdir()):
            if entry.is_dir() and any(entry.rglob("*.py")):
                forks.append((self.fork(entry), entry))
            elif entry.suffix == ".py" and entry.name != "__init__.py":
                forks.append((self.fork(entry), entry))
        for pid, entry in forks:
            status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
            if status < 0:
                self.record(
                    _module_name(entry, self.src), "fail", f"killed by signal {-status}"
                )
                os.write(self.release, b".")
            elif status and entry.is_dir():
                # The failed import left some submodules loaded in that process, so
                # they would pass there. Try them from this process, as if cold.
                self.contents(entry)

    def fork(self, entry: Path) -> int:
        os.read(self.free, 1)
        pid = os.fork()
        if pid:
            return pid
        code = 1
        try:
            init = entry / "__init__.py"
            try:
                if entry.is_file():
                    loaded = self.load(entry)
                else:
                    # A folder without an __init__.py has nothing of its own to load.
                    loaded = not init.exists() or self.load(init)
            finally:
                os.write(self.release, b".")
            if loaded and entry.is_dir():
                self.contents(entry)
            code = 0 if loaded else 1
        finally:
            # Skip exit handlers: they belong to the process this is a copy of.
            os._exit(code)


def _main(src: Path, results: Path) -> None:
    walk = _Walk(src, results)
    # Loaded once here, not again in every fork. This leaves qontinui itself cold.
    for name in sorted(_external_imports(src)):
        try:
            __import__(name)
        except Exception:  # noqa: BLE001 - the module that needs it reports it
            pass
    loaded = [name for name in sys.modules if name.split(".")[0] == PACKAGE]
    assert not loaded, f"already imported: {loaded}"
    walk.contents(src)


# --- the tests -----------------------------------------------------------------------


needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")


def _walk(src: Path, work: Path) -> dict[str, tuple[str, str]]:
    """Import every module under src in subprocesses; map it to (outcome, reason)."""
    results, log = work / "results.jsonl", work / "output.log"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(src), os.environ.get("PYTHONPATH")])
        ),
        # pynput connects to the X server on import otherwise.
        "PYNPUT_BACKEND": "dummy",
    }
    with log.open("wb") as output:
        # -P keeps tests/ off sys.path, where tests/config would hide a wrong path.
        process = subprocess.Popen(
            [sys.executable, "-P", __file__, str(src), str(results)],
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(WALK_TIMEOUT)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            # Also ends anything an import started.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    assert code == 0, f"walk ended with {code}:\n{log.read_text(errors='replace')[-3000:]}"
    lines = map(json.loads, results.read_text().splitlines())
    return {module: (outcome, reason) for module, outcome, reason in lines}


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory):
    return _walk(SRC, tmp_path_factory.mktemp("import_walk"))


@needs_fork
@pytest.mark.parametrize("module", _modules(SRC))
def test_module_imports(module, outcomes):
    outcome, reason = outcomes.get(module, ("fail", "the walk never reached it"))
    if outcome == "skip":
        pytest.skip(reason)
    assert outcome == "pass", reason


@needs_fork
def test_walk_tells_faults_from_missing_packages(tmp_path):
    """The walk itself, on a package that has each kind of import once."""
    files = {
        "__init__": "",
        "good": "from . import helper",
        "helper": "",
        "missing_module": "import qontinui.nowhere",
        "missing_name": "from qontinui.helper import nothing",
        "beyond_top": "from ...helper import x",
        "bare": "import helper",
        "circle_a": "from qontinui.circle_b import b\na = 1",
        "circle_b": "from qontinui.circle_a import a\nb = 1",
        "exits": "raise SystemExit(0)",
        "external": "import torch.no_such_part",
        "external_same_name": "import sam3.no_such_part",
        "external_misspelled": "import clickk",
        "external_name": "from click import no_such_name",
        "external_library": "raise ImportError('libGL.so.1: cannot open')",
        "sam3": "",
        "external_wrapped": (
            "try:\n    import torch.no_such_part\n"
            "except ImportError as e:\n    raise ImportError('install it') from e"
        ),
        "fault_hidden_by_external": (
            "try:\n    import qontinui.nowhere\n"
            "except ImportError:\n    import torch.no_such_part"
        ),
        "broken/__init__": "from . import loaded_first\nimport qontinui.nowhere",
        "broken/loaded_first": "",
        "namespace/inner": "from ..helper import nothing",
        "guarded/__main__": "if __name__ == '__main__':\n    raise SystemExit(1)",
        "unguarded/__main__": "print('running')",
    }
    for name, text in files.items():
        path = tmp_path / "src" / PACKAGE / f"{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    outcomes = _walk(tmp_path / "src", tmp_path)

    assert {m.removeprefix("qontinui."): o for m, (o, _) in outcomes.items()} == {
        "qontinui": "pass",
        "good": "pass",
        "helper": "pass",
        "missing_module": "fail",
        "missing_name": "fail",
        "beyond_top": "fail",
        "bare": "fail",
        "circle_a": "fail",
        "circle_b": "fail",
        "exits": "fail",
        "external": "skip",
        "external_same_name": "skip",
        "external_misspelled": "fail",
        "external_name": "fail",
        "external_library": "fail",
        "sam3": "pass",
        "external_wrapped": "skip",
        "fault_hidden_by_external": "fail",
        "broken": "fail",
        "broken.loaded_first": "fail",
        "namespace.inner": "fail",
        "guarded.__main__": "pass",
        "unguarded.__main__": "fail",
    }


# --- imports that loading a module does not run ---------------------------------------


def _is_type_checking(node: ast.AST) -> bool:
    test = getattr(node, "test", None)
    return isinstance(node, ast.If) and "TYPE_CHECKING" in (
        getattr(test, "id", None),
        getattr(test, "attr", None),
    )


class _Scope:
    """The names a module has: at run time, and those only a type checker sees."""

    def __init__(self, tree: ast.Module) -> None:
        self.runtime: set[str] = set()
        self.typing: set[str] = set()
        self.stars: list[ast.ImportFrom] = []
        self.strings = {
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }
        self._read(tree, self.runtime)
        for node in ast.walk(tree):
            if isinstance(node, ast.Global):
                self.runtime.update(node.names)

    def _read(self, node: ast.AST, names: set[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                names.add(child.name)  # What is inside is not a name of the module.
            elif isinstance(child, ast.Import):
                names.update(a.asname or a.name.split(".")[0] for a in child.names)
            elif isinstance(child, ast.ImportFrom):
                if child.names[0].name == "*":
                    self.stars.append(child)
                else:
                    names.update(a.asname or a.name for a in child.names)
            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                names.add(child.id)
            elif isinstance(child, ast.If) and _is_type_checking(child):
                for part in child.body:
                    self._read(ast.Module([part], []), self.typing)
                for part in child.orelse:
                    self._read(ast.Module([part], []), names)
            elif not isinstance(child, ast.Lambda | ast.comprehension):
                self._read(child, names)


class _Source:
    def __init__(self, src: Path) -> None:
        self.src = src
        self.trees = {
            _module_name(p, src): ast.parse(p.read_bytes())
            for p in (src / PACKAGE).rglob("*.py")
        }
        self.packages = {
            _module_name(p, src)
            for p in (src / PACKAGE).rglob("__init__.py")
        }
        # A folder without an __init__.py is a package too.
        folders = {
            ".".join(name.split(".")[:depth])
            for name in self.trees
            for depth in range(1, name.count(".") + 1)
        }
        self.packages |= folders
        self.known = set(self.trees) | folders
        self.scopes = {name: _Scope(tree) for name, tree in self.trees.items()}

    def target(self, module: str, node: ast.ImportFrom) -> str | None:
        """The full name of the module that ``from ... import`` reads."""
        if not node.level:
            return node.module or ""
        parts = module.split(".")
        if module not in self.packages:
            parts.pop()
        if node.level > len(parts):
            return None
        parts = parts[: len(parts) - node.level + 1]
        return ".".join(parts + ([node.module] if node.module else []))

    def has(self, module: str, name: str, typing: bool, seen: frozenset = frozenset()):
        if f"{module}.{name}" in self.known:
            return True
        scope = self.scopes.get(module)
        if scope is None or module in seen:
            return False
        if name in scope.runtime:
            return True
        if "__getattr__" in scope.runtime and name in scope.strings:
            return True  # It names what it imports on demand.
        if name in {"__doc__", "__file__", "__name__", "__path__", "__package__"}:
            return True  # Set by the import itself.
        if typing and name in scope.typing:
            return True
        for star in scope.stars:
            target = self.target(module, star) or ""
            # What an external package exports is not known from this source.
            if target.split(".")[0] != PACKAGE:
                return True
            if self.has(target, name, typing, seen | {module}):
                return True
        return False

    def faults(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for module, tree in self.trees.items():
            for node, typing in self._imports(tree, False):
                for problem in self._problems(module, node, typing):
                    found.setdefault(module, []).append(f"line {node.lineno}: {problem}")
        return found

    def _imports(self, node: ast.AST, typing: bool):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Import | ast.ImportFrom):
                yield child, typing
            elif _is_type_checking(child):
                for part in child.body:
                    yield from self._imports(ast.Module([part], []), True)
                for part in child.orelse:
                    yield from self._imports(ast.Module([part], []), typing)
            else:
                yield from self._imports(child, typing)

    def _problems(self, module: str, node: ast.Import | ast.ImportFrom, typing: bool):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == PACKAGE and alias.name not in self.known:
                    yield f"no module {alias.name}"
            return
        target = self.target(module, node)
        if target is None:
            yield "relative import above the top package"
        elif target.split(".")[0] != PACKAGE:
            return
        elif target not in self.known:
            yield f"no module {target}"
        else:
            for alias in node.names:
                if alias.name != "*" and not self.has(target, alias.name, typing):
                    yield f"no name {alias.name} in {target}"


def test_every_import_statement_resolves():
    faults = _Source(SRC).faults()
    assert not faults, "\n".join(
        f"{module} {fault}" for module, found in sorted(faults.items()) for fault in found
    )


def test_source_check_tells_faults_from_good_imports(tmp_path):
    """The source check itself, on a package that has each kind of import once."""
    checking = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    "
    files = {
        "__init__": "",
        "helper": (
            "import os\nclass Thing:\n    inner = 1\ndef make():\n    local = 1\n"
            "try:\n    from json import loads as read\nexcept ImportError:\n    read = None\n"
            "for number, letter in []:\n    pass\nsquares = [hidden for hidden in []]\n"
            "def fill():\n    global filled\n    filled = 1\n"
            + checking
            + "from decimal import Decimal\nelse:\n    fallback = 1"
        ),
        "folder/inner": "x = 1",
        "lazy": "NAMES = {'anything'}\ndef __getattr__(name):\n    return name",
        "star": "from .helper import *",
        "star_external": "from json import *",
        "sub/__init__": "from .part import y\nfrom . import part\nfrom .. import helper",
        "sub/part": "y = 1\nfrom ..helper import Thing\nfrom . import part",
        "good": (
            "def f():\n"
            "    import qontinui.folder.inner, no_such_package\n"
            "    from qontinui.helper import Thing, read, number, filled, fallback, squares\n"
            "    from .lazy import anything\n    from .star import make, __file__\n"
            "    from .star_external import anything\n    from .folder import inner\n"
            "    from . import folder, sub\n    from no_such_package import x\n"
        ),
        "good_typing": checking + "from .helper import Decimal",
        "nested_module": "def f():\n    try:\n        import qontinui.nowhere\n    except ImportError:\n        pass",
        "nested_relative": "class A:\n    async def f(self):\n        from .nowhere import x",
        "nested_name": "def f():\n    from .helper import nothing",
        "class_name": "def f():\n    from .helper import inner",
        "local_name": "def f():\n    from .helper import local",
        "loop_name": "def f():\n    from .helper import hidden",
        "star_name": "def f():\n    from .star import nothing",
        "lazy_name": "def f():\n    from .lazy import nothing",
        "typing_module": checking + "from .nowhere import x",
        "typing_name_at_run_time": "def f():\n    from .helper import Decimal",
        "sub/beyond": "def f():\n    from ... import x",
    }
    for name, text in files.items():
        path = tmp_path / PACKAGE / f"{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    assert _Source(tmp_path).faults() == {
        "qontinui.nested_module": ["line 3: no module qontinui.nowhere"],
        "qontinui.nested_relative": ["line 3: no module qontinui.nowhere"],
        "qontinui.nested_name": ["line 2: no name nothing in qontinui.helper"],
        "qontinui.class_name": ["line 2: no name inner in qontinui.helper"],
        "qontinui.local_name": ["line 2: no name local in qontinui.helper"],
        "qontinui.loop_name": ["line 2: no name hidden in qontinui.helper"],
        "qontinui.star_name": ["line 2: no name nothing in qontinui.star"],
        "qontinui.lazy_name": ["line 2: no name nothing in qontinui.lazy"],
        "qontinui.typing_module": ["line 3: no module qontinui.nowhere"],
        "qontinui.typing_name_at_run_time": [
            "line 2: no name Decimal in qontinui.helper"
        ],
        "qontinui.sub.beyond": ["line 2: relative import above the top package"],
    }


if __name__ == "__main__":
    _main(Path(sys.argv[1]), Path(sys.argv[2]))
