"""Dataset validation checks."""

from __future__ import annotations

import hashlib
import sys
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kurisu.common.ffmpeg import probe_video
from kurisu.common.video import VIDEO_EXTENSIONS, discover_videos


# ---------------------------------------------------------------------------
# Issue model
# ---------------------------------------------------------------------------

class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class IssueCode(str, Enum):
    CAPTION_MISSING = "CAPTION_MISSING"
    CAPTION_EMPTY = "CAPTION_EMPTY"
    CAPTION_TOO_LONG = "CAPTION_TOO_LONG"
    REFERENCE_MISSING = "REFERENCE_MISSING"
    REFERENCE_BLANK = "REFERENCE_BLANK"
    DUPLICATE_DETECTED = "DUPLICATE_DETECTED"
    VIDEO_CORRUPT = "VIDEO_CORRUPT"
    VIDEO_TOO_SHORT = "VIDEO_TOO_SHORT"


class ValidationIssue(BaseModel):
    code: IssueCode
    severity: Severity
    message: str
    file: str
    actual: Any = None
    expected: Any = None


# ---------------------------------------------------------------------------
# Report model
# ---------------------------------------------------------------------------

class ValidationReport(BaseModel):
    dataset_dir: str
    total_videos: int
    issues: list[ValidationIssue]
    stats: dict[str, Any]

    @property
    def is_valid(self) -> bool:
        return not any(i.severity == Severity.ERROR for i in self.issues)

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == Severity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == Severity.WARNING)


# ---------------------------------------------------------------------------
# Quality helpers
# ---------------------------------------------------------------------------

def _compute_sharpness(image_path: Path) -> float:
    """Laplacian variance – higher means sharper."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return -1.0

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return 0.0
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def _file_hash(path: Path, chunk_size: int = 65536) -> str:
    """SHA-256 hash of first 64 KB (fast duplicate detection)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        data = f.read(chunk_size)
        h.update(data)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Validation logic
# ---------------------------------------------------------------------------

def _check_captions(
    videos: list[Path],
    issues: list[ValidationIssue],
    max_words: int = 400,
) -> None:
    """Check each video has a non-empty caption sidecar (.txt)."""
    for vp in videos:
        caption_path = vp.with_suffix(".txt")
        if not caption_path.is_file():
            issues.append(
                ValidationIssue(
                    code=IssueCode.CAPTION_MISSING,
                    severity=Severity.ERROR,
                    message=f"No caption file found for {vp.name}",
                    file=str(vp),
                )
            )
            continue

        text = caption_path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            issues.append(
                ValidationIssue(
                    code=IssueCode.CAPTION_EMPTY,
                    severity=Severity.WARNING,
                    message=f"Caption is empty for {vp.name}",
                    file=str(caption_path),
                )
            )
        elif len(text.split()) > max_words:
            issues.append(
                ValidationIssue(
                    code=IssueCode.CAPTION_TOO_LONG,
                    severity=Severity.WARNING,
                    message=(
                        f"Caption for {vp.name} has {len(text.split())} words "
                        f"(max {max_words})"
                    ),
                    file=str(caption_path),
                    actual=len(text.split()),
                    expected=max_words,
                )
            )


def _check_refs(
    videos: list[Path],
    issues: list[ValidationIssue],
    sharpness_threshold: float = 5.0,
) -> None:
    """Check each video has a non-blank reference image."""
    image_exts = (".jpg", ".jpeg", ".png", ".webp")
    for vp in videos:
        ref = None
        for ext in image_exts:
            candidate = vp.with_suffix(ext)
            if candidate.is_file():
                ref = candidate
                break

        if ref is None:
            issues.append(
                ValidationIssue(
                    code=IssueCode.REFERENCE_MISSING,
                    severity=Severity.WARNING,
                    message=f"No reference image found for {vp.name}",
                    file=str(vp),
                )
            )
            continue

        sharpness = _compute_sharpness(ref)
        if 0.0 <= sharpness < sharpness_threshold:
            issues.append(
                ValidationIssue(
                    code=IssueCode.REFERENCE_BLANK,
                    severity=Severity.ERROR,
                    message=(
                        f"Reference image for {vp.name} appears blank "
                        f"(sharpness={sharpness:.1f})"
                    ),
                    file=str(ref),
                    actual=sharpness,
                    expected=sharpness_threshold,
                )
            )


def _check_duplicates(
    videos: list[Path],
    issues: list[ValidationIssue],
) -> None:
    """Detect duplicate videos by partial content hash."""
    hash_map: dict[str, list[Path]] = {}
    for vp in videos:
        h = _file_hash(vp)
        hash_map.setdefault(h, []).append(vp)

    for h, group in hash_map.items():
        if len(group) > 1:
            names = ", ".join(p.name for p in group)
            for vp in group:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.DUPLICATE_DETECTED,
                        severity=Severity.WARNING,
                        message=f"Possible duplicate: {names}",
                        file=str(vp),
                    )
                )


def _check_integrity(
    videos: list[Path],
    issues: list[ValidationIssue],
) -> None:
    """Verify each video can be probed by ffprobe."""
    for vp in videos:
        try:
            meta = probe_video(vp)
            if meta.frame_count < 5:
                issues.append(
                    ValidationIssue(
                        code=IssueCode.VIDEO_TOO_SHORT,
                        severity=Severity.WARNING,
                        message=(
                            f"{vp.name} has only {meta.frame_count} frames"
                        ),
                        file=str(vp),
                        actual=meta.frame_count,
                    )
                )
        except Exception as exc:
            issues.append(
                ValidationIssue(
                    code=IssueCode.VIDEO_CORRUPT,
                    severity=Severity.ERROR,
                    message=f"Cannot probe {vp.name}: {exc}",
                    file=str(vp),
                )
            )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_dataset(
    dataset_dir: str | Path,
    check_captions: bool = False,
    check_refs: bool = False,
) -> ValidationReport:
    """Run validation checks on a dataset directory.

    Always checks: duplicates, video integrity.
    Optional: caption pairing (``check_captions``), reference images (``check_refs``).
    """
    dataset_dir = Path(dataset_dir)
    videos = discover_videos(dataset_dir)
    issues: list[ValidationIssue] = []

    total = len(videos)
    print(f"Validating {total} video(s) in {dataset_dir}", file=sys.stderr)

    _check_integrity(videos, issues)
    _check_duplicates(videos, issues)

    if check_captions:
        _check_captions(videos, issues)

    if check_refs:
        _check_refs(videos, issues)

    errors = sum(1 for i in issues if i.severity == Severity.ERROR)
    warnings = sum(1 for i in issues if i.severity == Severity.WARNING)

    return ValidationReport(
        dataset_dir=str(dataset_dir),
        total_videos=total,
        issues=issues,
        stats={
            "errors": errors,
            "warnings": warnings,
            "valid": errors == 0,
        },
    )
