"""Qontinui CLI - Main entry point.

Provides commands for running workflows, integration tests,
and configuration validation.

Exit codes:
    0: Success
    1: Workflow execution failed
    2: Configuration error
    3: Runtime error
"""

import json
import logging
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from ..config.mock_switches import (
    is_mock_mode_requested,
    use_headless_mode,
    use_mock_mode,
)
from ..execution.hooks import ExecutionHook
from .formatters import format_integration_test_results, format_results

if TYPE_CHECKING:
    from ..config import Action, Workflow
    from ..json_executor import JSONRunner

# Exit codes
EXIT_SUCCESS = 0
EXIT_EXECUTION_FAILED = 1
EXIT_CONFIG_ERROR = 2
EXIT_RUNTIME_ERROR = 3


def setup_logging(verbose: bool = False, log_file: str | None = None) -> None:
    """Configure logging for CLI.

    Args:
        verbose: Enable debug logging
        log_file: Optional log file path
    """
    level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = [logging.StreamHandler()]

    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )


@contextmanager
def loaded_runner(config_path: str) -> Iterator["JSONRunner"]:
    """Load a configuration for running, and remove its image files afterwards.

    Exits with EXIT_CONFIG_ERROR when it cannot be loaded. The runner reports on
    stdout, which belongs to the command's own result, so that goes to stderr.
    """
    with redirect_stdout(sys.stderr):
        from ..json_executor import JSONRunner

        runner = JSONRunner(config_path)
    try:
        with redirect_stdout(sys.stderr):
            try:
                loaded = runner.load_configuration()
            except Exception as e:
                click.echo(f"Error loading config: {e}", err=True)
                loaded = False
        if not loaded:
            click.echo(f"Error: Could not load {config_path}", err=True)
            sys.exit(EXIT_CONFIG_ERROR)
        yield runner
    finally:
        with redirect_stdout(sys.stderr):
            runner.cleanup()


def differences_from_export(config_path: str) -> list[str]:
    """Where a configuration file differs from the format that the web app exports."""
    from pydantic import ValidationError
    from qontinui_schemas import QontinuiConfig

    from ..json_executor.config_parser import read_config_file
    from ..json_executor.json_runner import describe_problems

    try:
        QontinuiConfig.model_validate(read_config_file(config_path))
    except ValidationError as e:
        return describe_problems(e)
    return []


def select_workflows(runner: "JSONRunner", name_or_id: str | None) -> list["Workflow"]:
    """Get the workflows with this name or ID, or all of them for None.

    Exits with EXIT_CONFIG_ERROR when there is none.
    """
    workflows = runner.config.workflows if runner.config else []
    selected = [w for w in workflows if name_or_id is None or name_or_id in (w.name, w.id)]
    if not selected:
        if name_or_id:
            click.echo(f"Error: Workflow '{name_or_id}' not found", err=True)
        else:
            click.echo("Error: No workflows found in configuration", err=True)
        sys.exit(EXIT_CONFIG_ERROR)
    return selected


def workflow_problems(workflows: list["Workflow"]) -> list[str]:
    """Why these workflows cannot run, one line for each of them that cannot."""
    from ..execution.graph_traverser import GraphTraverser

    problems = []
    for workflow in workflows:
        is_valid, errors = GraphTraverser(workflow).validate_workflow()
        if not is_valid:
            problems.append(f"Workflow {workflow.name!r} cannot run: {'; '.join(errors)}")
    return problems


def execute_workflow(
    runner: "JSONRunner",
    workflow: "Workflow",
    hook: ExecutionHook | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """JSONRunner.execute_workflow, with what the actions print on stderr."""
    with redirect_stdout(sys.stderr):
        return runner.execute_workflow(workflow, timeout=timeout, hook=hook)


class ExecutionLogHook(ExecutionHook):
    """Records each action the way the integration-test report shows it."""

    def __init__(self) -> None:
        self.steps: list[dict[str, Any]] = []

    def before_action(self, action: "Action", context: dict[str, Any]) -> None:
        pass

    def after_action(
        self, action: "Action", context: dict[str, Any], result: dict[str, Any]
    ) -> None:
        self._record(action, {"success": True})

    def on_error(
        self, action: "Action", context: dict[str, Any], error: Exception
    ) -> None:
        self._record(action, {"success": False, "error": str(error) or type(error).__name__})

    def _record(self, action: "Action", result: dict[str, Any]) -> None:
        self.steps.append(
            {
                "type": "action",
                "action": {
                    "id": action.id,
                    "type": action.type,
                    "name": action.name or action.id,
                },
                "result": result,
            }
        )


headless_option = click.option(
    "--headless", is_flag=True, help="Open no windows of our own, such as highlights"
)


@click.group()
@click.version_option(prog_name="qontinui")
@click.pass_context
def main(ctx: click.Context) -> None:
    """Qontinui CLI - Model-based GUI automation.

    Run workflows, integration tests, and validate configurations.
    """
    ctx.ensure_object(dict)


@main.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose output")
def validate(config_path: str, verbose: bool) -> None:
    """Validate a workflow configuration file.

    CONFIG_PATH: Path to the configuration file (JSON or YAML)

    Refuses a file that the run command would refuse, or one of whose workflows it
    would, for the same reasons, but starts nothing. It also notes where the file differs from the
    format that the web app exports; such a file still runs.
    """
    setup_logging(verbose)

    with loaded_runner(config_path) as runner:
        config = runner.config
        assert config is not None
        problems = workflow_problems(select_workflows(runner, None))
        for problem in problems:
            click.echo(f"Error: {problem}", err=True)
        if problems:
            sys.exit(EXIT_CONFIG_ERROR)
        for difference in differences_from_export(config_path):
            click.echo(f"Note: not in the web app's format: {difference}", err=True)

        click.echo(f"Configuration is valid: {config_path}")
        if verbose:
            click.echo(f"\nVersion: {config.version}")
            click.echo(f"Name: {config.metadata.get('name', 'N/A')}")
            click.echo(f"\nStates: {len(config.states)}")
            for state in config.states:
                click.echo(f"  - {state.name} (id={state.id}, initial={state.is_initial})")
            click.echo(f"\nWorkflows: {len(config.workflows)}")
            for workflow in config.workflows:
                click.echo(f"  - {workflow.name} ({len(workflow.actions)} actions)")
            click.echo(f"\nTransitions: {len(config.transitions)}")
            click.echo(f"Images: {len(config.images)}")
            click.echo(f"Schedules: {len(config.schedules)}")


@main.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--workflow", "-w", help="Workflow name or ID to run")
@headless_option
@click.option(
    "--timeout",
    type=click.IntRange(min=1),
    default=600,
    show_default=True,
    help="Seconds the workflow may take. No action starts after that and the "
    "command fails, but a running action is not interrupted",
)
@click.option(
    "--output-dir", "-o", type=click.Path(), help="Output directory for results"
)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose output")
@click.option(
    "--mock",
    is_flag=True,
    help="Run in mock mode (integration testing). Also on when the environment, "
    "such as QONTINUI_MOCK_MODE, asks for it",
)
def run(
    config_path: str,
    workflow: str | None,
    headless: bool,
    timeout: int,
    output_dir: str | None,
    verbose: bool,
    mock: bool,
) -> None:
    """Run a workflow from a configuration file.

    CONFIG_PATH: Path to the configuration file (JSON or YAML)
    """
    setup_logging(verbose)

    # Set up output directory
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    try:
        if headless:
            click.get_current_context().call_on_close(use_headless_mode())

        # Set execution mode
        if mock or is_mock_mode_requested():
            click.get_current_context().call_on_close(use_mock_mode())

        with loaded_runner(config_path) as runner:
            # Known only now, because the configuration can ask for it too
            if is_mock_mode_requested():
                click.echo("Running in MOCK mode (integration testing)")
            else:
                click.echo("Running in REAL mode (GUI automation)")
            target_workflow = select_workflows(runner, workflow)[0]
            click.echo(f"Executing workflow: {target_workflow.name}")

            start_time = time.time()
            summary = execute_workflow(runner, target_workflow, timeout=timeout)
            duration = time.time() - start_time

        # Format and output results
        summary["duration"] = duration
        summary["timed_out"] = duration >= timeout

        if output_dir:
            results_path = Path(output_dir) / "results.json"
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"summary": summary, "workflow": target_workflow.name}, f, indent=2
                )
            click.echo(f"Results saved to: {results_path}")

        if summary["timed_out"]:
            click.echo(f"Workflow timed out after {timeout}s")
            sys.exit(EXIT_EXECUTION_FAILED)
        for failure in summary["tolerated_errors"]:
            click.echo(f"  tolerated: {failure['action_id']}: {failure['error']}")
        if not summary["success"]:
            click.echo(f"Workflow completed with {summary['failed']} failures")
            if summary["unmet_criterion"]:
                click.echo(f"  {summary['unmet_criterion']}")
            for failure in summary["errors"]:
                click.echo(f"  {failure['action_id']}: {failure['error']}")
            sys.exit(EXIT_EXECUTION_FAILED)
        else:
            click.echo(f"Workflow completed successfully in {duration:.2f}s")
            sys.exit(EXIT_SUCCESS)

    except ImportError as e:
        click.echo(f"Error: Missing dependency: {e}", err=True)
        sys.exit(EXIT_CONFIG_ERROR)
    except Exception as e:
        click.echo(f"Runtime error: {e}", err=True)
        if verbose:
            import traceback

            traceback.print_exc()
        sys.exit(EXIT_RUNTIME_ERROR)


@main.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--workflow", "-w", help="Workflow name or ID to test; all without it")
@headless_option
@click.option(
    "--timeout",
    type=click.IntRange(min=1),
    default=600,
    show_default=True,
    help="Seconds each workflow may take. None of its actions starts after that and "
    "it fails, but a running action is not interrupted",
)
@click.option(
    "--output-dir", "-o", type=click.Path(), help="Output directory for results"
)
@click.option(
    "--output-format", "-f", type=click.Choice(["json", "junit", "tap"]), default="json"
)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose output")
def test(
    config_path: str,
    workflow: str | None,
    headless: bool,
    timeout: int,
    output_dir: str | None,
    output_format: str,
    verbose: bool,
) -> None:
    """Run workflows in test mode.

    CONFIG_PATH: Path to the configuration file (JSON or YAML)

    Runs each workflow from its own initial states and reports which succeeded.
    """
    setup_logging(verbose)

    # Set up output directory
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    try:
        if headless:
            click.get_current_context().call_on_close(use_headless_mode())

        if is_mock_mode_requested():
            click.get_current_context().call_on_close(use_mock_mode())
            click.echo("Running in MOCK mode", err=True)

        results: list[dict[str, Any]] = []
        start_time = time.time()

        with loaded_runner(config_path) as runner:
            for wf in select_workflows(runner, workflow):
                click.echo(f"Testing workflow: {wf.name}", err=True)
                wf_start = time.time()
                tolerated: list[dict[str, str]] = []

                try:
                    summary = execute_workflow(runner, wf, timeout=timeout)
                    success = summary["success"]
                    tolerated = summary["tolerated_errors"]
                    errors = [f["error"] for f in summary["errors"]]
                    if summary["unmet_criterion"]:
                        errors.insert(0, summary["unmet_criterion"])
                    if time.time() - wf_start >= timeout:
                        success = False
                        errors.insert(0, f"timed out after {timeout}s")
                    error = "; ".join(errors) or None
                except Exception as e:
                    success = False
                    error = str(e) or type(e).__name__

                results.append(
                    {
                        "workflow_id": wf.id,
                        "workflow_name": wf.name,
                        "success": success,
                        "duration": time.time() - wf_start,
                        "error": error,
                        "tolerated_errors": tolerated,
                        "start_time": wf_start,
                    }
                )

        total_duration = time.time() - start_time
        passed = sum(1 for r in results if r["success"])
        failed = len(results) - passed

        summary = {
            "total_tests": len(results),
            "passed": passed,
            "failed": failed,
            "total_duration": total_duration,
            "config_file": config_path,
            "timestamp": start_time,
        }

        # Output results
        output = format_results(results, summary, output_format)

        if output_dir:
            ext = {"json": ".json", "junit": ".xml", "tap": ".tap"}[output_format]
            results_path = Path(output_dir) / f"results{ext}"
            with open(results_path, "w", encoding="utf-8") as f:
                f.write(output)
            click.echo(f"Results saved to: {results_path}")
        else:
            click.echo(output)

        if failed > 0:
            sys.exit(EXIT_EXECUTION_FAILED)
        sys.exit(EXIT_SUCCESS)

    except ImportError as e:
        click.echo(f"Error: Missing dependency: {e}", err=True)
        sys.exit(EXIT_CONFIG_ERROR)
    except Exception as e:
        click.echo(f"Runtime error: {e}", err=True)
        if verbose:
            import traceback

            traceback.print_exc()
        sys.exit(EXIT_RUNTIME_ERROR)


@main.command("integration-test")
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--workflow", "-w", help="Workflow name or ID to test")
@click.option(
    "--expect-success", is_flag=True, help="Exit with error if any step fails"
)
@click.option(
    "--expect-states",
    help="Comma-separated names or IDs of the states active at the end; "
    "exit with error unless exactly these are",
)
@click.option(
    "--output-dir", "-o", type=click.Path(), help="Output directory for results"
)
@click.option(
    "--output-format", "-f", type=click.Choice(["text", "json"]), default="text"
)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose output")
def integration_test(
    config_path: str,
    workflow: str | None,
    expect_success: bool,
    expect_states: str | None,
    output_dir: str | None,
    output_format: str,
    verbose: bool,
) -> None:
    """Run integration tests in mock mode.

    CONFIG_PATH: Path to the workflow configuration file (JSON or YAML)

    Integration tests execute workflows without real GUI automation. This tests
    the automation logic (state transitions, path traversal, action sequences)
    without needing a live GUI. An image is found while the state that owns it
    is active. Shell commands and AI prompts are not run; they count as successful.

    Example:
        qontinui integration-test workflow.json --expect-success --expect-states Dashboard
    """
    setup_logging(verbose)

    # Set up output directory
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    try:
        click.get_current_context().call_on_close(use_mock_mode())
        from .. import navigation_api

        # A JSON report has stdout to itself
        report_only = output_format == "json"
        click.echo("Running integration test in MOCK mode", err=report_only)
        click.echo(f"Configuration: {config_path}", err=report_only)
        click.echo(err=report_only)

        with loaded_runner(config_path) as runner:
            target_workflow = select_workflows(runner, workflow)[0]
            click.echo(f"Testing workflow: {target_workflow.name}", err=report_only)
            click.echo(f"Actions: {len(target_workflow.actions)}", err=report_only)
            click.echo(err=report_only)

            log_hook = ExecutionLogHook()
            start_time = time.time()
            exec_summary = execute_workflow(runner, target_workflow, log_hook)
            duration_ms = (time.time() - start_time) * 1000
            active_states = sorted(navigation_api.get_active_states())
            transition_count = navigation_api.get_transition_count()
            assert runner.config is not None
            state_names = {s.id: s.name for s in runner.config.states}

        execution_log = log_hook.steps

        # Build summary
        summary: dict[str, Any] = {
            "workflow_id": target_workflow.id,
            "workflow_name": target_workflow.name,
            "success": exec_summary["success"],
            "duration_ms": duration_ms,
            "total_steps": len(execution_log),
            "actions_executed": len(exec_summary["execution_order"]),
            "state_transitions": transition_count,
            "active_states": active_states,
            "tolerated_errors": exec_summary["tolerated_errors"],
            "unmet_criterion": exec_summary["unmet_criterion"],
            "insights": [],
        }

        reasons = []
        if expect_success and not summary["success"]:
            why = summary["unmet_criterion"]
            reasons.append(
                "Workflow execution failed (--expect-success was set)"
                + (f": {why}" if why else "")
            )
        if expect_states is not None:
            named = [s.strip() for s in expect_states.split(",") if s.strip()]
            expected = sorted({state_names.get(s, s) for s in named})
            summary["expected_states"] = expected
            if expected != active_states:
                summary["success"] = False
                reasons.append(
                    f"Expected active states {expected}, but they are {active_states}"
                )
        if reasons:
            summary["failure_reason"] = "; ".join(reasons)

        # Format and output results
        if output_format == "json":
            output = json.dumps(
                {
                    "summary": summary,
                    "execution_log": execution_log,
                    "execution_order": exec_summary.get("execution_order", []),
                },
                indent=2,
            )
        else:
            output = format_integration_test_results(execution_log, summary, verbose)

        if output_dir:
            ext = ".json" if output_format == "json" else ".txt"
            results_path = Path(output_dir) / f"integration-test-results{ext}"
            with open(results_path, "w", encoding="utf-8") as f:
                f.write(output)
            click.echo(f"Results saved to: {results_path}", err=report_only)

        click.echo(output)

        # Exit with appropriate code
        if reasons:
            sys.exit(EXIT_EXECUTION_FAILED)
        if not summary["success"]:
            click.echo(
                "\nNote: Test completed with failures. Use --expect-success to fail CI.",
                err=report_only,
            )
        sys.exit(EXIT_SUCCESS)

    except ImportError as e:
        click.echo(f"Error: Missing dependency: {e}", err=True)
        sys.exit(EXIT_CONFIG_ERROR)
    except Exception as e:
        click.echo(f"Runtime error: {e}", err=True)
        if verbose:
            import traceback

            traceback.print_exc()
        sys.exit(EXIT_RUNTIME_ERROR)


if __name__ == "__main__":
    main()
