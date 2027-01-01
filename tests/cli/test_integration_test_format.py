"""The text output of `qontinui integration-test`."""

import pytest

from qontinui.cli.formatters import format_integration_test_results

UNMET = (
    "success criterion 'min_matches' is not met: 0 matches were found, and 1 are needed"
)


@pytest.mark.parametrize(
    "failure_reason",
    [None, f"Workflow execution failed (--expect-success was set): {UNMET}"],
)
def test_a_missed_success_criterion_is_named_once(failure_reason: str | None):
    summary = {"success": False, "unmet_criterion": UNMET}
    if failure_reason:
        summary["failure_reason"] = failure_reason

    output = format_integration_test_results([], summary)

    assert output.count(UNMET) == 1
