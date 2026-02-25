"""Tests for kurisu.validate – dataset validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from kurisu.validate.checker import (
    IssueCode,
    Severity,
    ValidationReport,
    validate_dataset,
)
from kurisu.validate.report import format_report


class TestValidateDataset:
    def test_finds_all_videos(self, mock_subprocess, tmp_video_dir):
        report = validate_dataset(tmp_video_dir)
        assert report.total_videos == 3

    def test_no_errors_on_healthy_dataset(self, mock_subprocess, tmp_video_dir):
        report = validate_dataset(
            tmp_video_dir, check_captions=True, check_refs=True
        )
        # Should have no errors (captions and refs exist)
        errors = [i for i in report.issues if i.severity == Severity.ERROR]
        assert len(errors) == 0

    def test_missing_captions_detected(self, mock_subprocess, tmp_video_dir_no_captions):
        report = validate_dataset(
            tmp_video_dir_no_captions, check_captions=True
        )
        caption_issues = [
            i for i in report.issues if i.code == IssueCode.CAPTION_MISSING
        ]
        assert len(caption_issues) == 2

    def test_empty_caption_detected(self, mock_subprocess, tmp_video_dir):
        # Overwrite one caption to be empty
        (tmp_video_dir / "clip_001.txt").write_text("", encoding="utf-8")
        report = validate_dataset(tmp_video_dir, check_captions=True)
        empty_issues = [
            i for i in report.issues if i.code == IssueCode.CAPTION_EMPTY
        ]
        assert len(empty_issues) == 1

    def test_missing_refs_detected(self, mock_subprocess, tmp_video_dir_no_captions):
        report = validate_dataset(
            tmp_video_dir_no_captions, check_refs=True
        )
        ref_issues = [
            i for i in report.issues if i.code == IssueCode.REFERENCE_MISSING
        ]
        assert len(ref_issues) == 2

    def test_duplicate_detection(self, mock_subprocess, tmp_path):
        # Create two identical files
        data = b"\x00" * 1024
        (tmp_path / "a.mp4").write_bytes(data)
        (tmp_path / "b.mp4").write_bytes(data)
        report = validate_dataset(tmp_path)
        dup_issues = [
            i for i in report.issues if i.code == IssueCode.DUPLICATE_DETECTED
        ]
        assert len(dup_issues) == 2  # One per file in the duplicate pair


class TestValidationReport:
    def test_is_valid_no_errors(self):
        report = ValidationReport(
            dataset_dir="/test",
            total_videos=1,
            issues=[],
            stats={"errors": 0, "warnings": 0, "valid": True},
        )
        assert report.is_valid is True
        assert report.error_count == 0
        assert report.warning_count == 0

    def test_is_valid_with_errors(self):
        from kurisu.validate.checker import ValidationIssue

        report = ValidationReport(
            dataset_dir="/test",
            total_videos=1,
            issues=[
                ValidationIssue(
                    code=IssueCode.VIDEO_CORRUPT,
                    severity=Severity.ERROR,
                    message="corrupt",
                    file="test.mp4",
                )
            ],
            stats={"errors": 1, "warnings": 0, "valid": False},
        )
        assert report.is_valid is False
        assert report.error_count == 1


class TestReportFormat:
    def test_json_output(self, mock_subprocess, tmp_video_dir):
        import json

        report = validate_dataset(tmp_video_dir)
        text = format_report(report, fmt="json", pretty=True)
        data = json.loads(text)
        assert data["total_videos"] == 3
        assert "issues" in data

    def test_table_output(self, mock_subprocess, tmp_video_dir):
        report = validate_dataset(tmp_video_dir)
        text = format_report(report, fmt="table")
        assert "Dataset:" in text
        assert "Videos:" in text
