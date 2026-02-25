"""Frame sampling helpers for CLIP triage."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from kurisu.common.ffmpeg import extract_frames


def sample_clip_frames(
    video_path: str | Path,
    count: int = 5,
) -> list[Path]:
    """Extract *count* evenly-spaced frames from a video clip.

    Returns a list of temporary PNG paths.  The caller should call
    :func:`cleanup_frames` when done.
    """
    return extract_frames(video_path, count=count)


def sample_scene_frames(
    video_path: str | Path,
    start: float,
    end: float,
    count: int = 2,
) -> list[Path]:
    """Extract *count* frames from a specific time range within a video.

    Frames are evenly spaced between *start* and *end* (seconds).
    """
    import subprocess

    video_path = Path(video_path)
    duration = end - start
    if duration <= 0 or count <= 0:
        return []

    output_dir = Path(tempfile.mkdtemp(prefix="kurisu_scene_"))
    target_fps = count / duration
    output_pattern = str(output_dir / "frame_%04d.png")

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(video_path),
        "-vf", f"fps={target_fps:.6f}",
        "-q:v", "2",
        output_pattern,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg scene sampling failed: {result.stderr[:300]}"
        )
    return sorted(output_dir.glob("frame_*.png"))


def cleanup_frames(paths: list[Path]) -> None:
    """Remove temporary frame files and their parent directories."""
    dirs_seen: set[Path] = set()
    for p in paths:
        dirs_seen.add(p.parent)
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    for d in dirs_seen:
        try:
            # Only remove if it looks like our temp directory
            if d.name.startswith("kurisu_"):
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
