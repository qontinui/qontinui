"""Prove from a pytest JUnit file that a CI run ran the suite, and say what it skipped.

A green job does not show that tests ran: a collection that finds little and a suite that
skips itself are green too. This script counts what ran, fails when that is fewer than a
number written beside the job, and reports the counts, every skip reason, and the time
against the job's budget. Being over budget is reported and never fails.

It counts distinct (classname, name) pairs, not the counters in the file: those count a test
that fails and then errors in teardown twice. A skipped test did not run. Neither did an
expected failure, which JUnit also writes as ``skipped``, nor a test whose module or fixture
failed before it; both are counted apart.

Usage: check_test_run.py junit.xml --min-ran N --budget-minutes M [--started-at EPOCH_SECONDS]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TestRun:
    """What one JUnit file says about a run."""

    outcomes: Counter[str] = field(default_factory=Counter)
    skip_reasons: Counter[str] = field(default_factory=Counter)
    pytest_seconds: float = 0.0

    @property
    def tests(self) -> int:
        return self.outcomes.total()

    @property
    def ran(self) -> int:
        return self.outcomes["passed"] + self.outcomes["failed"]


def read_run(junit: Path) -> TestRun:
    """Count the tests of a JUnit file.

    Raises:
        OSError: the file cannot be read.
        ET.ParseError: the file is not complete XML.
    """
    root = ET.parse(junit).getroot()
    outcome_of: dict[tuple[str, str], str] = {}
    reason_of: dict[tuple[str, str], str] = {}
    for case in root.iter("testcase"):
        test = (case.get("classname", ""), case.get("name", ""))
        skipped = case.find("skipped")
        error = case.find("error")
        if case.find("failure") is not None:
            outcome_of[test] = "failed"
        elif error is not None:
            after_it = error.get("message", "").startswith("failed on teardown")
            did_run = after_it and skipped is None
            outcome_of[test] = "failed" if did_run else "not started"
        elif skipped is None:
            outcome_of.setdefault(test, "passed")
        elif skipped.get("type") == "pytest.xfail":
            outcome_of.setdefault(test, "xfailed")
        else:
            outcome_of.setdefault(test, "skipped")
            reason_of.setdefault(test, skipped.get("message") or "no reason given")
    return TestRun(
        outcomes=Counter(outcome_of.values()),
        skip_reasons=Counter(
            reason for test, reason in reason_of.items() if outcome_of[test] == "skipped"
        ),
        pytest_seconds=sum(float(suite.get("time", 0)) for suite in root.iter("testsuite")),
    )


def describe_minutes(started_at: float | None, now: float, budget: float) -> str:
    """The job's minutes against its budget, or UNKNOWN when its start is not known."""
    if started_at is None:
        return f"UNKNOWN (no start time), budget {budget:g}"
    minutes = (now - started_at) / 60
    verdict = "OVER BUDGET" if minutes > budget else "within budget"
    return f"{minutes:.1f}, budget {budget:g}: {verdict}"


def render(run: TestRun, minutes: str, min_ran: int) -> str:
    """The report, in Markdown, for the log and for the run summary."""
    lines = [
        "### Test run",
        "",
        f"- tests: {run.tests}",
        f"- ran: {run.ran} (at least {min_ran} expected)",
        f"- failed: {run.outcomes['failed']}",
        f"- failed before they started: {run.outcomes['not started']}",
        f"- expected failures: {run.outcomes['xfailed']}",
        f"- skipped: {run.outcomes['skipped']}",
        f"- job minutes: {minutes}",
        f"- pytest minutes: {run.pytest_seconds / 60:.1f}",
    ]
    if run.skip_reasons:
        lines += ["", "Skipped, by reason:", ""]
        for reason, number in run.skip_reasons.most_common():
            lines.append(f"- {number} x {' '.join(reason.split())}")
    return "\n".join(lines) + "\n"


def epoch_seconds(text: str) -> float | None:
    """A start time; an empty one (the step that records it did not run) is unknown."""
    return float(text) if text.strip() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that a pytest run ran the suite.")
    parser.add_argument("junit", type=Path, help="the file pytest wrote with --junitxml")
    parser.add_argument("--min-ran", type=int, required=True, help="fail when fewer tests ran")
    parser.add_argument("--budget-minutes", type=float, required=True, help="reported only")
    parser.add_argument("--started-at", type=epoch_seconds, help="job start, in epoch seconds")
    args = parser.parse_args(argv)
    minutes = describe_minutes(args.started_at, time.time(), args.budget_minutes)

    try:
        run = read_run(args.junit)
    except (OSError, ET.ParseError) as error:
        report = f"### Test run\n\n- job minutes: {minutes}\n"
        failure = f"no usable test report: {args.junit}: {error}"
    else:
        report = render(run, minutes, args.min_ran)
        failure = ""
        if run.ran == 0:
            failure = "no test ran"
        elif run.ran < args.min_ran:
            failure = f"only {run.ran} tests ran, at least {args.min_ran} expected"
    if failure:
        report += f"\n**FAILED:** {failure}\n"

    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(report)
    return 1 if failure else 0


if __name__ == "__main__":
    sys.exit(main())
