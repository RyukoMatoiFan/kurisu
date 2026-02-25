"""Report formatting for validation results."""

from __future__ import annotations

import json

from kurisu.validate.checker import ValidationReport


def format_report(report: ValidationReport, fmt: str = "json", pretty: bool = False) -> str:
    """Render a :class:`ValidationReport` as a string.

    Supported formats: ``'json'``, ``'table'``.
    """
    if fmt == "json":
        indent = 2 if pretty else None
        return json.dumps(report.model_dump(), indent=indent, default=str)

    if fmt == "table":
        return _format_table(report)

    raise ValueError(f"Unknown format: {fmt}")


def _format_table(report: ValidationReport) -> str:
    lines: list[str] = []
    lines.append(f"Dataset: {report.dataset_dir}")
    lines.append(f"Videos:  {report.total_videos}")
    lines.append(f"Errors:  {report.error_count}  Warnings: {report.warning_count}")
    lines.append("")

    if not report.issues:
        lines.append("No issues found.")
        return "\n".join(lines)

    lines.append(f"{'Severity':<10} {'Code':<25} {'File':<40} Message")
    lines.append("-" * 100)
    for issue in report.issues:
        fname = issue.file.split("/")[-1].split("\\")[-1]
        lines.append(
            f"{issue.severity.value:<10} {issue.code.value:<25} "
            f"{fname:<40} {issue.message}"
        )

    return "\n".join(lines)
