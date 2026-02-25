"""FFmpeg / ffprobe wrappers."""

from __future__ import annotations

import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from pydantic import BaseModel


class VideoMeta(BaseModel):
    """Metadata extracted from a video file via ffprobe."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    codec: str
    pix_fmt: str | None = None
    sar: str = "1:1"
    bit_rate: int | None = None
    file_size: int | None = None
    has_audio: bool = False
    container: str | None = None

    @property
    def is_square_sar(self) -> bool:
        return self.sar in ("1:1", "1/1")

    @property
    def display_resolution(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def aspect_ratio(self) -> float:
        if self.height == 0:
            return 0.0
        return self.width / self.height


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_frame_rate(rate_str: str) -> float:
    """``'24000/1001'`` → ``23.976``, ``'30/1'`` → ``30.0``."""
    try:
        frac = Fraction(rate_str)
        return round(float(frac), 3)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _parse_sar(sar_str: str | None) -> str:
    if not sar_str or sar_str in ("N/A", "0:0", "0/0"):
        return "1:1"
    return sar_str.replace("/", ":")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def probe_video(path: str | Path) -> VideoMeta:
    """Return metadata for *path* by calling ``ffprobe``."""
    path = Path(path)
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-show_format",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr[:300]}")

    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next(
        (s for s in streams if s.get("codec_type") == "video"), None
    )
    if video_stream is None:
        raise ValueError(f"No video stream found in {path}")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    codec = video_stream.get("codec_name", "unknown")
    pix_fmt = video_stream.get("pix_fmt")
    sar = _parse_sar(video_stream.get("sample_aspect_ratio"))

    fps = _parse_frame_rate(
        video_stream.get("r_frame_rate", "0/1")
    )

    # Frame count: prefer nb_frames, fallback to duration × fps
    nb_frames = video_stream.get("nb_frames")
    duration = float(fmt.get("duration", video_stream.get("duration", 0)))
    if nb_frames and nb_frames != "N/A":
        frame_count = int(nb_frames)
    elif fps > 0 and duration > 0:
        frame_count = int(round(duration * fps))
    else:
        frame_count = 0

    bit_rate = int(fmt["bit_rate"]) if fmt.get("bit_rate") else None
    file_size = int(fmt["size"]) if fmt.get("size") else None
    container = fmt.get("format_name")

    return VideoMeta(
        path=path,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration=duration,
        codec=codec,
        pix_fmt=pix_fmt,
        sar=sar,
        bit_rate=bit_rate,
        file_size=file_size,
        has_audio=has_audio,
        container=container,
    )


def extract_frame(
    video_path: str | Path,
    timestamp: float,
    output_path: str | Path | None = None,
) -> Path:
    """Extract a single frame at *timestamp* seconds as a PNG.

    If *output_path* is ``None`` a temporary file is created.
    """
    video_path = Path(video_path)
    if output_path is None:
        fd, tmp = tempfile.mkstemp(suffix=".png", prefix="kurisu_frame_")
        import os
        os.close(fd)
        output_path = Path(tmp)
    else:
        output_path = Path(output_path)

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{timestamp:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-update", "1",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg frame extraction failed: {result.stderr[:300]}"
        )
    return output_path


def extract_frames(
    video_path: str | Path,
    count: int = 5,
    output_dir: str | Path | None = None,
) -> list[Path]:
    """Extract *count* evenly-spaced frames from *video_path*.

    Returns a list of PNG paths (caller is responsible for cleanup).
    """
    video_path = Path(video_path)
    if output_dir is None:
        output_dir = Path(tempfile.mkdtemp(prefix="kurisu_frames_"))
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    meta = probe_video(video_path)
    if meta.duration <= 0 or count <= 0:
        return []

    # Compute target fps to get ~count frames
    target_fps = count / meta.duration
    output_pattern = str(output_dir / "frame_%04d.png")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vf", f"fps={target_fps:.6f}",
        "-q:v", "2",
        output_pattern,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg frame extraction failed: {result.stderr[:300]}"
        )

    frames = sorted(output_dir.glob("frame_*.png"))
    return frames
