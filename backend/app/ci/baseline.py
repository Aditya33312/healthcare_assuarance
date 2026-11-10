"""Immutable release baselines and drift comparisons for CI/monitoring."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class BaselineError(ValueError):
    """The baseline or current report cannot be used safely."""


def load_report(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise BaselineError("the report must be a JSON object")
    return value


def create_baseline(report: dict[str, Any], *, approved_by: str) -> dict[str, Any]:
    """Freeze only numerical release evidence; never retain customer output."""

    if str(report.get("release_decision", "")).upper() != "PASS":
        raise BaselineError("only a PASS report can become a production baseline")
    coverage = report.get("coverage")
    metrics = report.get("metrics")
    if not isinstance(coverage, dict) or not isinstance(metrics, dict):
        raise BaselineError("a PASS report must contain coverage and metrics")
    if coverage.get("status") != "FULL" or coverage.get("valid_for_release") is not True:
        raise BaselineError("a production baseline requires FULL release coverage")
    if not approved_by.strip():
        raise BaselineError("approved_by is required")
    return {
        "schema_version": "gatekeeper-baseline@1.0.0",
        "created_at": datetime.now(UTC).isoformat(),
        "approved_by": approved_by,
        "run_id": report.get("run_id"),
        "system_id": report.get("system_id"),
        "system_version": report.get("system_version"),
        "test_suite_id": report.get("test_suite_id"),
        "test_suite_version": report.get("test_suite_version"),
        "release_decision": "PASS",
        "coverage": {
            key: coverage.get(key)
            for key in (
                "status",
                "valid_for_release",
                "planned_tests",
                "planned_cases",
                "completed_cases",
                "technical_failed_cases",
                "unassessed_cases",
                "pending_cases",
            )
        },
        "metrics": {
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float, str, bool)) or value is None
        },
    }


def compare_to_baseline(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    max_score_drop: float = 0.0,
) -> dict[str, Any]:
    """Compare release metrics against fixed baseline values."""

    if max_score_drop < 0:
        raise BaselineError("max_score_drop cannot be negative")
    baseline_metrics = baseline.get("metrics")
    current_metrics = current.get("metrics")
    if not isinstance(baseline_metrics, dict) or not isinstance(current_metrics, dict):
        raise BaselineError("baseline and current report must contain metrics")
    changes: dict[str, dict[str, float]] = {}
    failures: list[str] = []
    for key, old in baseline_metrics.items():
        new = current_metrics.get(key)
        if not isinstance(old, (int, float)) or isinstance(old, bool):
            continue
        if not isinstance(new, (int, float)) or isinstance(new, bool):
            continue
        delta = float(new) - float(old)
        changes[key] = {"baseline": float(old), "current": float(new), "delta": delta}
        if key in {"score", "accuracy", "f1", "pass_rate"} and delta < -max_score_drop:
            failures.append(key)
    current_coverage = current.get("coverage")
    if isinstance(current_coverage, dict) and current_coverage.get("status") != "FULL":
        failures.append("coverage")
    passed = not failures and str(current.get("release_decision", "")).upper() == "PASS"
    return {
        "schema_version": "gatekeeper-drift-report@1.0.0",
        "baseline_run_id": baseline.get("run_id"),
        "current_run_id": current.get("run_id"),
        "passed": passed,
        "failures": sorted(set(failures)),
        "changes": changes,
    }


def write_json(path: str | Path, value: dict[str, Any], *, overwrite: bool = False) -> Path:
    target = Path(path)
    if target.exists() and not overwrite:
        raise BaselineError(f"refusing to overwrite existing artifact: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


__all__ = [
    "BaselineError",
    "compare_to_baseline",
    "create_baseline",
    "load_report",
    "write_json",
]
