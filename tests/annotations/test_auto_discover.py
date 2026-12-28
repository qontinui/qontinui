"""Auto-discovery registers every class it can and then raises every error."""

import sys

import pytest

from qontinui.annotations.state_registry import StateRegistry

STATE = """
from qontinui.annotations.enhanced_state import state

@state()
class {name}:
    pass
"""

# Sorts before the modules of its states
TRANSITIONS = """
from qontinui.annotations.transition_set import transition_set
from {package}.home import Home
from {package}.settings import Settings

@transition_set(from_states=Home, to_states=Settings)
class Broken:
    pass

@transition_set(from_states=Home, to_states=Settings)
class OpenSettings:
    def execute(self):
        return True
"""


@pytest.fixture
def package(tmp_path, monkeypatch, request):
    """A package with two states and, in its first module, a transition."""
    name = f"discovered_{abs(hash(request.node.name))}"
    root = tmp_path / name
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "home.py").write_text(STATE.format(name="Home"))
    (root / "settings.py").write_text(STATE.format(name="Settings"))
    monkeypatch.syspath_prepend(str(tmp_path))
    yield root
    for module in [m for m in sys.modules if m.split(".")[0] == name]:
        del sys.modules[module]


def test_every_other_class_is_registered_and_the_errors_come_together(package):
    (package / "a_transitions.py").write_text(TRANSITIONS.format(package=package.name))
    (package / "b_broken.py").write_text("raise RuntimeError('no display')")
    registry = StateRegistry()

    with pytest.raises(ExceptionGroup) as raised:
        registry.auto_discover([package.name, "no_such_module"])

    errors = raised.value.exceptions
    assert [type(e) for e in errors] == [RuntimeError, ModuleNotFoundError, ValueError]
    assert errors[0].__notes__ == [f"While importing {package.name}.b_broken"]
    assert errors[2].__notes__ == [f"While registering {package.name}.a_transitions.Broken"]
    assert sorted(registry.states) == ["Home", "Settings"]
    assert list(registry.transitions) == ["OpenSettings"]


def test_a_transition_may_come_before_its_states(package):
    source = TRANSITIONS.format(package=package.name).replace(
        "class Broken:\n    pass", "class Broken:\n    def execute(self): ..."
    )
    (package / "a_transitions.py").write_text(source)
    registry = StateRegistry()

    registry.auto_discover([package.name])

    home = registry.get_state_id("Home")
    names = [t.name for t in registry.joint_table.get_transitions_from(home)]
    assert sorted(names) == ["Broken", "OpenSettings"]


def test_a_module_that_is_not_a_package_is_scanned(package):
    registry = StateRegistry()
    registry.auto_discover([f"{package.name}.home"])
    assert list(registry.states) == ["Home"]
