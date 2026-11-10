"""Machine-readable and human-readable CI release reports."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape


def render_html_report(payload: dict[str, Any]) -> str:
    """Render a self-contained, PHI-safe report from a Gatekeeper response."""

    status = str(payload.get("execution_status", "UNKNOWN"))
    decision = payload.get("release_decision")
    coverage = payload.get("coverage")
    summary_rows = {
        "Execution status": status,
        "Release decision": str(decision or "NO DECISION"),
        "Coverage status": str(coverage.get("status", "UNKNOWN"))
        if isinstance(coverage, dict)
        else "UNKNOWN",
        "Planned cases": coverage.get("planned_cases", "-")
        if isinstance(coverage, dict)
        else "-",
        "Completed cases": coverage.get("completed_cases", "-")
        if isinstance(coverage, dict)
        else "-",
        "Technical failures": coverage.get("technical_failed_cases", "-")
        if isinstance(coverage, dict)
        else "-",
    }
    rows = "".join(
        f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(str(value))}</td></tr>"
        for key, value in summary_rows.items()
    )
    serialized = html.escape(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Gatekeeper CI report</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;
padding:0 1rem;color:#172033}}
table{{border-collapse:collapse;min-width:32rem}}th,td{{border:1px solid #ccd3df;
padding:.5rem;text-align:left}}
th{{background:#eef2f7}}pre{{background:#f6f8fa;padding:1rem;overflow:auto;border-radius:6px}}
</style></head><body>
<h1>Gatekeeper CI report</h1><table>{rows}</table>
<h2>Raw response</h2><pre>{serialized}</pre>
</body></html>
"""


def render_junit_report(payload: dict[str, Any]) -> str:
    """Render a PHI-safe one-suite JUnit summary for CI artifact consumers."""

    execution_status = str(payload.get("execution_status", "UNKNOWN"))
    decision = str(payload.get("release_decision") or "NO_DECISION")
    coverage = payload.get("coverage")
    planned = coverage.get("planned_cases", 0) if isinstance(coverage, dict) else 0
    technical_failures = (
        coverage.get("technical_failed_cases", 0) if isinstance(coverage, dict) else 0
    )
    errors = 1 if execution_status not in {"COMPLETED"} or technical_failures else 0
    failures = 1 if not errors and decision != "PASS" else 0
    message = (
        f"execution_status={execution_status}; release_decision={decision}; "
        f"planned_cases={planned}; technical_failures={technical_failures}"
    )
    detail = ""
    if errors:
        detail = f"<error message=\"{xml_escape(message)}\" />"
    elif failures:
        detail = f"<failure message=\"{xml_escape(message)}\" />"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<testsuite name="Gatekeeper release gate" tests="1" failures="{failures}" '
        f'errors="{errors}" skipped="0">'
        f'<testcase classname="gatekeeper.release" name="release-decision">{detail}</testcase>'
        "</testsuite>\n"
    )


def write_ci_artifacts(
    directory: str | Path,
    payload: dict[str, Any],
    *,
    name: str = "gatekeeper-report",
) -> tuple[Path, Path]:
    """Write JSON, HTML, and JUnit reports and return JSON/HTML paths."""

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / f"{name}.json"
    html_path = target / f"{name}.html"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    html_path.write_text(render_html_report(payload), encoding="utf-8")
    junit_path = target / f"{name}.junit.xml"
    junit_path.write_text(render_junit_report(payload), encoding="utf-8")
    return json_path, html_path


__all__ = ["render_html_report", "render_junit_report", "write_ci_artifacts"]
