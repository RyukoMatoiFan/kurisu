"""Video health-check scanner — probes videos and reports issues."""

from __future__ import annotations

import sys
from collections import Counter
from enum import Enum
from pathlib import Path

from pydantic import BaseModel

from kurisu.common.ffmpeg import VideoMeta, probe_video
from kurisu.common.video import discover_videos


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class ScanIssue(BaseModel):
    severity: str
    code: str
    message: str
    field: str | None = None
    actual: str | None = None
    expected: str | None = None


class ClipScan(BaseModel):
    path: str
    metadata: VideoMeta | None = None
    issues: list[ScanIssue] = []
    needs_reencode: bool = False


class ScanReport(BaseModel):
    directory: str
    clips: list[ClipScan]

    @property
    def total(self) -> int:
        return len(self.clips)

    @property
    def valid(self) -> int:
        return sum(1 for c in self.clips if not any(
            i.severity == Severity.ERROR for i in c.issues
        ))

    @property
    def invalid(self) -> int:
        return self.total - self.valid

    @property
    def needs_reencode(self) -> int:
        return sum(1 for c in self.clips if c.needs_reencode)

    @property
    def issue_summary(self) -> dict[str, int]:
        counter: Counter[str] = Counter()
        for c in self.clips:
            for i in c.issues:
                counter[i.code] += 1
        return dict(counter.most_common())


# ---------------------------------------------------------------------------
# Single-video scan
# ---------------------------------------------------------------------------

def scan_video(
    path: str | Path,
    target_fps: int = 16,
    target_height: int = 720,
) -> ClipScan:
    """Probe a single video and check for common issues."""
    path = Path(path)
    issues: list[ScanIssue] = []
    needs_reencode = False

    # Probe
    try:
        meta = probe_video(path)
    except Exception as exc:
        issues.append(ScanIssue(
            severity=Severity.ERROR,
            code="probe_failed",
            message=f"ffprobe failed: {exc}",
        ))
        return ClipScan(path=str(path), issues=issues)

    # Resolution check
    if meta.height != target_height:
        sev = Severity.WARNING if abs(meta.height - target_height) <= 100 else Severity.ERROR
        issues.append(ScanIssue(
            severity=sev,
            code="resolution_mismatch",
            message=f"Height {meta.height} != target {target_height}",
            field="height",
            actual=str(meta.height),
            expected=str(target_height),
        ))
        needs_reencode = True

    # FPS check
    if meta.fps != target_fps:
        sev = Severity.WARNING if abs(meta.fps - target_fps) <= 2 else Severity.ERROR
        issues.append(ScanIssue(
            severity=sev,
            code="fps_mismatch",
            message=f"FPS {meta.fps} != target {target_fps}",
            field="fps",
            actual=str(meta.fps),
            expected=str(target_fps),
        ))
        needs_reencode = True

    # 4n+1 frame alignment
    if meta.frame_count > 0 and (meta.frame_count - 1) % 4 != 0:
        issues.append(ScanIssue(
            severity=Severity.WARNING,
            code="frame_alignment",
            message=f"Frame count {meta.frame_count} is not 4n+1 aligned",
            field="frame_count",
            actual=str(meta.frame_count),
        ))
        needs_reencode = True

    # SAR check
    if not meta.is_square_sar:
        issues.append(ScanIssue(
            severity=Severity.WARNING,
            code="non_square_sar",
            message=f"SAR is {meta.sar}, not 1:1",
            field="sar",
            actual=meta.sar,
            expected="1:1",
        ))
        needs_reencode = True

    # Duration sanity
    if meta.duration <= 0:
        issues.append(ScanIssue(
            severity=Severity.ERROR,
            code="zero_duration",
            message="Video has zero or negative duration",
            field="duration",
            actual=str(meta.duration),
        ))

    # Codec info
    if meta.codec not in ("h264", "hevc", "vp9", "av1"):
        issues.append(ScanIssue(
            severity=Severity.INFO,
            code="unusual_codec",
            message=f"Codec '{meta.codec}' may need re-encoding",
            field="codec",
            actual=meta.codec,
        ))
        needs_reencode = True

    return ClipScan(
        path=str(path),
        metadata=meta,
        issues=issues,
        needs_reencode=needs_reencode,
    )


# ---------------------------------------------------------------------------
# Directory scan
# ---------------------------------------------------------------------------

def scan_directory(
    directory: str | Path,
    target_fps: int = 16,
    target_height: int = 720,
) -> ScanReport:
    """Scan every video in *directory* and return a :class:`ScanReport`."""
    directory = Path(directory)
    videos = discover_videos(directory)

    if not videos:
        print("  No video files found.", file=sys.stderr)
        return ScanReport(directory=str(directory), clips=[])

    clips: list[ClipScan] = []
    for i, vp in enumerate(videos):
        print(f"  [{i + 1}/{len(videos)}] {vp.name}", file=sys.stderr)
        clip = scan_video(vp, target_fps=target_fps, target_height=target_height)
        n_issues = len(clip.issues)
        if n_issues:
            print(f"    {n_issues} issue(s)", file=sys.stderr)
        clips.append(clip)

    return ScanReport(directory=str(directory), clips=clips)


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def format_scan_report(report: ScanReport) -> str:
    """Human-readable text summary of a scan report."""
    lines: list[str] = []
    lines.append(f"Scan Report  ({report.total} videos)")
    lines.append("=" * 60)
    lines.append(f"  Valid        : {report.valid}")
    lines.append(f"  With errors  : {report.invalid}")
    lines.append(f"  Need reencode: {report.needs_reencode}")
    lines.append("")

    summary = report.issue_summary
    if summary:
        lines.append("Issue counts:")
        for code, count in summary.items():
            lines.append(f"  {code:<25s} {count}")
        lines.append("")

    # Per-clip details (only clips with issues)
    problem_clips = [c for c in report.clips if c.issues]
    if problem_clips:
        lines.append("Clips with issues:")
        lines.append("-" * 60)
        for clip in problem_clips:
            name = Path(clip.path).name
            lines.append(f"  {name}")
            for issue in clip.issues:
                tag = issue.severity.upper() if isinstance(issue.severity, str) else issue.severity
                lines.append(f"    [{tag}] {issue.message}")
        lines.append("")

    if not problem_clips:
        lines.append("All clips passed checks.")

    return "\n".join(lines)
