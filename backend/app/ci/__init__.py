"""CI release-gate clients."""

from backend.app.ci.baseline import (
    BaselineError,
    compare_to_baseline,
    create_baseline,
    load_report,
    write_json,
)
from backend.app.ci.github import GateConfig, GateOutcome, run_release_gate
from backend.app.ci.report import render_html_report, render_junit_report, write_ci_artifacts

__all__ = [
    "BaselineError",
    "GateConfig",
    "GateOutcome",
    "compare_to_baseline",
    "create_baseline",
    "load_report",
    "render_html_report",
    "render_junit_report",
    "run_release_gate",
    "write_ci_artifacts",
    "write_json",
]
