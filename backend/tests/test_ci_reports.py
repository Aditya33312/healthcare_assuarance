from __future__ import annotations

import json
from pathlib import Path

from backend.app.ci.report import render_html_report, render_junit_report, write_ci_artifacts


def test_ci_report_writes_json_and_html(tmp_path: Path) -> None:
    payload = {
        "execution_status": "COMPLETED",
        "release_decision": "PASS",
        "coverage": {
            "status": "FULL",
            "planned_cases": 2,
            "completed_cases": 2,
            "technical_failed_cases": 0,
        },
    }
    json_path, html_path = write_ci_artifacts(tmp_path, payload)

    assert json.loads(json_path.read_text()) == payload
    assert "Gatekeeper CI report" in html_path.read_text()
    assert "COMPLETED" in render_html_report(payload)
    junit_path = tmp_path / "gatekeeper-report.junit.xml"
    assert junit_path.exists()
    assert 'failures="0" errors="0"' in junit_path.read_text()


def test_ci_junit_report_fails_closed_for_incomplete_or_non_pass_results() -> None:
    incomplete = render_junit_report(
        {
            "execution_status": "FAILED",
            "release_decision": None,
            "coverage": {"planned_cases": 2, "technical_failed_cases": 1},
        }
    )
    assert 'errors="1"' in incomplete

    blocked = render_junit_report(
        {
            "execution_status": "COMPLETED",
            "release_decision": "BLOCK",
            "coverage": {"planned_cases": 2, "technical_failed_cases": 0},
        }
    )
    assert 'failures="1"' in blocked
