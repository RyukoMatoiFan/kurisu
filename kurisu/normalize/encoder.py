"""Video normalisation / re-encoding for training datasets."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel

from kurisu.common.ffmpeg import VideoMeta, probe_video
from kurisu.common.video import discover_videos


class NormalizeResult(BaseModel):
    """Result of normalising a single video."""

    source: str
    output: str
    frame_count: int
    duration: float
    width: int
    height: int
    fps: float
    was_reencoded: bool
    trimmed_frames: int = 0


# ---------------------------------------------------------------------------
# Frame-count helpers (Wan 3D-causal VAE requires 4n+1 frames)
# ---------------------------------------------------------------------------

def nearest_valid_frame_count(count: int, direction: str = "down") -> int:
    """Return the nearest 4n+1 frame count.

    ``direction='down'`` trims (never pads).
    """
    if count < 1:
        return 1
    if direction == "down":
        n = (count - 1) // 4
        return 4 * n + 1
    else:
        n = (count - 1 + 3) // 4
        return 4 * n + 1


# ---------------------------------------------------------------------------
# FFmpeg command builders
# ---------------------------------------------------------------------------

def _build_encode_cmd(
    source: Path,
    output: Path,
    fps: int,
    resolution: int,
    target_frame_count: int,
) -> list[str]:
    """Build an ffmpeg command that re-encodes to training specs."""
    vf = f"scale=-2:{resolution}:flags=lanczos"
    return [
        "ffmpeg", "-y",
        "-i", str(source),
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "medium",
        "-pix_fmt", "yuv420p",
        "-r", str(fps),
        "-vf", vf,
        "-frames:v", str(target_frame_count),
        "-an",
        "-movflags", "+faststart",
        str(output),
    ]


def _build_copy_cmd(
    source: Path,
    output: Path,
    target_frame_count: int,
) -> list[str]:
    """Build an ffmpeg command that stream-copies (no re-encode)."""
    return [
        "ffmpeg", "-y",
        "-i", str(source),
        "-c:v", "copy",
        "-frames:v", str(target_frame_count),
        "-an",
        "-movflags", "+faststart",
        str(output),
    ]


def _needs_reencode(meta: VideoMeta, fps: int, resolution: int) -> bool:
    """Decide whether the video must be re-encoded."""
    if abs(meta.fps - fps) > 0.5:
        return True
    if meta.height != resolution:
        return True
    if meta.pix_fmt != "yuv420p":
        return True
    if not meta.is_square_sar:
        return True
    return False


def _copy_sidecars(source: Path, output: Path) -> None:
    """Copy caption sidecar files (.txt, .json) alongside the output."""
    stem = source.stem
    source_dir = source.parent
    output_dir = output.parent
    for ext in (".txt", ".json"):
        sidecar = source_dir / (stem + ext)
        if sidecar.is_file():
            dest = output_dir / (output.stem + ext)
            shutil.copy2(sidecar, dest)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def normalize_video(
    input_path: str | Path,
    output_path: str | Path,
    fps: int = 16,
    resolution: int = 720,
    frame_align: str = "4n1",
) -> NormalizeResult:
    """Re-encode (or stream-copy) a single video to training specs.

    - H.264, CRF 18, yuv420p
    - Scale height to *resolution* (preserve aspect, scale down only)
    - Convert FPS to *fps*
    - Trim to nearest 4n+1 frame count when ``frame_align='4n1'``
    - Copy caption sidecars (.txt, .json) if present
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    meta = probe_video(input_path)
    reencode = _needs_reencode(meta, fps, resolution)

    # Compute target frame count
    fps_changing = abs(meta.fps - fps) > 0.5
    if fps_changing:
        post_fps_fc = int(meta.duration * fps)
    else:
        post_fps_fc = meta.frame_count

    if frame_align == "4n1":
        target_fc = nearest_valid_frame_count(post_fps_fc, "down")
    else:
        target_fc = post_fps_fc

    if target_fc < 1:
        target_fc = 1

    trimmed = post_fps_fc - target_fc

    if reencode:
        cmd = _build_encode_cmd(input_path, output_path, fps, resolution, target_fc)
    else:
        cmd = _build_copy_cmd(input_path, output_path, target_fc)

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg normalisation failed for {input_path}: "
            f"{result.stderr[:300]}"
        )

    _copy_sidecars(input_path, output_path)

    out_meta = probe_video(output_path)
    return NormalizeResult(
        source=str(input_path),
        output=str(output_path),
        frame_count=out_meta.frame_count,
        duration=out_meta.duration,
        width=out_meta.width,
        height=out_meta.height,
        fps=out_meta.fps,
        was_reencoded=reencode,
        trimmed_frames=trimmed,
    )


def normalize_batch(
    input_dir: str | Path,
    output_dir: str | Path,
    fps: int = 16,
    resolution: int = 720,
    frame_align: str = "4n1",
) -> list[NormalizeResult]:
    """Normalise every video in *input_dir*, writing to *output_dir*."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = discover_videos(input_dir)
    results: list[NormalizeResult] = []

    for i, vp in enumerate(videos):
        print(
            f"  [{i + 1}/{len(videos)}] {vp.name}",
            file=sys.stderr,
        )
        out_path = output_dir / (vp.stem + ".mp4")
        try:
            r = normalize_video(
                vp, out_path,
                fps=fps, resolution=resolution, frame_align=frame_align,
            )
            results.append(r)
        except Exception as exc:
            print(f"    FAILED: {exc}", file=sys.stderr)

    return results
