"""scripts/check_test_run.py: the proof that a CI run ran the suite."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_test_run.py"

PASSED = '<testcase classname="tests.a" name="{name}" time="0.1" />'
SKIPPED = (
    '<testcase classname="tests.a" name="{name}" time="0.1">'
    '<skipped type="pytest.skip" message="{reason}">where</skipped></testcase>'
)
XFAILED = (
    '<testcase classname="tests.a" name="{name}" time="0.1">'
    '<skipped type="pytest.xfail" message="a known defect" /></testcase>'
)
FAILED = (
    '<testcase classname="tests.a" name="{name}" time="0.1">'
    '<failure message="assert 0">trace</failure></testcase>'
)
ERROR = (
    '<testcase classname="tests.a" name="{name}" time="0.1">'
    '<error message="{message}">trace</error></testcase>'
)


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_test_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before executing, as @dataclass resolves its module through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = _load_script()


@pytest.fixture
def summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(path))
    return path


def write(tmp_path: Path, *cases: str) -> str:
    path = tmp_path / "junit.xml"
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest" '
        f'time="90.0">{"".join(cases)}</testsuite></testsuites>',
        encoding="utf-8",
    )
    return str(path)


def passed(number: int) -> list[str]:
    return [PASSED.format(name=f"test_{i}") for i in range(number)]


def test_enough_tests_pass(tmp_path: Path, summary: Path, capsys) -> None:
    junit = write(tmp_path, *passed(3))
    assert check.main([junit, "--min-ran", "3", "--budget-minutes", "5"]) == 0
    printed = capsys.readouterr().out
    assert "- ran: 3 (at least 3 expected)" in printed
    assert "- pytest minutes: 1.5" in printed
    assert summary.read_text(encoding="utf-8").strip() == printed.strip()


def test_one_test_too_few_fails(tmp_path: Path, summary: Path) -> None:
    junit = write(tmp_path, *passed(2), SKIPPED.format(name="test_s", reason="no fork"))
    assert check.main([junit, "--min-ran", "3", "--budget-minutes", "5"]) == 1
    assert "only 2 tests ran, at least 3 expected" in summary.read_text(encoding="utf-8")


@pytest.mark.parametrize("min_ran", ["0", "1"])
def test_a_run_of_skipped_tests_only_fails(tmp_path: Path, summary: Path, min_ran: str) -> None:
    junit = write(tmp_path, SKIPPED.format(name="test_s", reason="no fork"))
    assert check.main([junit, "--min-ran", min_ran, "--budget-minutes", "5"]) == 1
    assert "no test ran" in summary.read_text(encoding="utf-8")


@pytest.mark.parametrize("content", [None, "", "<testsuites><testsuite>"])
def test_a_missing_empty_or_cut_off_file_fails(
    tmp_path: Path, summary: Path, content: str | None
) -> None:
    junit = tmp_path / "junit.xml"
    if content is not None:
        junit.write_text(content, encoding="utf-8")
    assert check.main([str(junit), "--min-ran", "1", "--budget-minutes", "5"]) == 1
    assert "no usable test report" in summary.read_text(encoding="utf-8")


def test_a_skip_reason_appears_with_its_number(tmp_path: Path, summary: Path) -> None:
    junit = write(
        tmp_path,
        *passed(1),
        SKIPPED.format(name="test_s1", reason="needs os.fork → POSIX"),
        SKIPPED.format(name="test_s2", reason="needs os.fork → POSIX"),
        SKIPPED.format(name="test_s3", reason="no GPU"),
    )
    assert check.main([junit, "--min-ran", "1", "--budget-minutes", "5"]) == 0
    report = summary.read_text(encoding="utf-8")
    assert "- skipped: 3" in report
    assert "- 2 x needs os.fork → POSIX" in report
    assert "- 1 x no GPU" in report


@pytest.mark.parametrize(
    ("minutes_ago", "expected"), [(10, "budget 5: OVER BUDGET"), (1, "budget 5: within budget")]
)
def test_the_budget_is_reported_and_never_fails(
    tmp_path: Path, summary: Path, minutes_ago: int, expected: str
) -> None:
    junit = write(tmp_path, *passed(1))
    started = str(int(time.time()) - minutes_ago * 60)
    args = [junit, "--min-ran", "1", "--budget-minutes", "5", "--started-at", started]
    assert check.main(args) == 0
    assert expected in summary.read_text(encoding="utf-8")


@pytest.mark.parametrize("start", [[], ["--started-at", ""]])
def test_an_unknown_start_is_never_within_budget(
    tmp_path: Path, summary: Path, start: list[str]
) -> None:
    junit = write(tmp_path, *passed(1))
    assert check.main([junit, "--min-ran", "1", "--budget-minutes", "5", *start]) == 0
    report = summary.read_text(encoding="utf-8")
    assert "job minutes: UNKNOWN" in report
    assert "within budget" not in report


def test_a_failure_with_a_teardown_error_counts_once(tmp_path: Path, summary: Path) -> None:
    error = ERROR.format(name="test_f", message="failed on teardown with KeyError")
    junit = write(tmp_path, FAILED.format(name="test_f"), error)
    assert check.main([junit, "--min-ran", "2", "--budget-minutes", "5"]) == 1
    report = summary.read_text(encoding="utf-8")
    assert "- tests: 1" in report
    assert "- failed: 1" in report


def test_a_skipped_test_with_a_teardown_error_did_not_run(tmp_path: Path, summary: Path) -> None:
    skipped = '<testcase classname="m" name="test_s"><skipped type="pytest.skip" message="no"/>'
    error = '<error message="failed on teardown with KeyError"/></testcase>'
    junit = write(tmp_path, *passed(1), skipped + error)
    assert check.main([junit, "--min-ran", "2", "--budget-minutes", "5"]) == 1
    report = summary.read_text(encoding="utf-8")
    assert "- ran: 1 " in report
    assert "- failed before they started: 1" in report


def test_an_expected_failure_is_neither_skipped_nor_run(tmp_path: Path, summary: Path) -> None:
    junit = write(tmp_path, *passed(1), XFAILED.format(name="test_x"))
    assert check.main([junit, "--min-ran", "2", "--budget-minutes", "5"]) == 1
    report = summary.read_text(encoding="utf-8")
    assert "- ran: 1 " in report
    assert "- expected failures: 1" in report
    assert "- skipped: 0" in report
    assert "a known defect" not in report


@pytest.mark.parametrize("message", ["collection failure", "failed on setup with KeyError"])
def test_a_test_that_did_not_start_did_not_run(tmp_path: Path, summary: Path, message: str) -> None:
    junit = write(tmp_path, *passed(1), ERROR.format(name="test_e", message=message))
    assert check.main([junit, "--min-ran", "2", "--budget-minutes", "5"]) == 1
    report = summary.read_text(encoding="utf-8")
    assert "- ran: 1 " in report
    assert "- failed before they started: 1" in report
