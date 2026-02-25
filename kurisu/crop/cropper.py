"""Smart cropping – subject-aware crop using face detection or saliency."""

from __future__ import annotations

import subprocess
import sys
from enum import Enum
from pathlib import Path

from pydantic import BaseModel

from kurisu.common.ffmpeg import VideoMeta, extract_frame, probe_video
from kurisu.common.video import discover_videos


class CropStrategy(str, Enum):
    CENTER = "center"
    FACE = "face"
    SALIENCY = "saliency"


class CropResult(BaseModel):
    """Result of cropping a single video."""

    source: str
    output: str
    strategy: str
    crop_x: int
    crop_y: int
    crop_w: int
    crop_h: int
    output_width: int
    output_height: int


def _parse_aspect(aspect: str) -> float:
    """Parse aspect ratio string like ``'16:9'`` or ``'1.777'``."""
    if ":" in aspect:
        w, h = aspect.split(":")
        return float(w) / float(h)
    return float(aspect)


def _detect_face_center(frame_path: Path) -> tuple[int, int] | None:
    """Detect the dominant face and return its center (x, y).

    Uses OpenCV Haar cascade. Returns ``None`` if no face found.
    """
    try:
        import cv2
    except ImportError:
        return None

    img = cv2.imread(str(frame_path))
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces) == 0:
        return None

    # Pick the largest face
    areas = [w * h for (_, _, w, h) in faces]
    idx = areas.index(max(areas))
    fx, fy, fw, fh = faces[idx]
    return fx + fw // 2, fy + fh // 2


def _detect_saliency_center(frame_path: Path) -> tuple[int, int] | None:
    """Find the most salient region using spectral residual saliency.

    Returns the center of the brightest region in the saliency map.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    img = cv2.imread(str(frame_path))
    if img is None:
        return None

    saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
    ok, sal_map = saliency.computeSaliency(img)
    if not ok:
        return None

    sal_map = (sal_map * 255).astype("uint8")
    sal_map = cv2.GaussianBlur(sal_map, (25, 25), 0)
    _, _, _, max_loc = cv2.minMaxLoc(sal_map)
    return max_loc  # (x, y)


def _compute_crop_box(
    frame_w: int,
    frame_h: int,
    target_aspect: float,
    center_x: int | None = None,
    center_y: int | None = None,
) -> tuple[int, int, int, int]:
    """Compute crop box (x, y, w, h) that fits target aspect ratio.

    Centers on ``(center_x, center_y)`` if provided, else frame center.
    Crop is always <= source dimensions (no upscale).
    """
    src_aspect = frame_w / frame_h

    if src_aspect > target_aspect:
        # Source is wider → crop width
        crop_h = frame_h
        crop_w = int(frame_h * target_aspect)
    else:
        # Source is taller → crop height
        crop_w = frame_w
        crop_h = int(frame_w / target_aspect)

    # Ensure even dimensions (required by most codecs)
    crop_w = crop_w - (crop_w % 2)
    crop_h = crop_h - (crop_h % 2)

    cx = center_x if center_x is not None else frame_w // 2
    cy = center_y if center_y is not None else frame_h // 2

    x = max(0, min(cx - crop_w // 2, frame_w - crop_w))
    y = max(0, min(cy - crop_h // 2, frame_h - crop_h))

    return x, y, crop_w, crop_h


def crop_video(
    input_path: str | Path,
    output_path: str | Path,
    strategy: str = "center",
    aspect: str = "16:9",
    resolution: int | None = None,
) -> CropResult:
    """Crop a video to the target aspect ratio using the chosen strategy.

    Strategies:
    - ``center``: center crop
    - ``face``: detect face, center crop on it
    - ``saliency``: detect salient region, center crop on it
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    meta = probe_video(input_path)
    target_aspect = _parse_aspect(aspect)

    # Detect focus point
    center_x: int | None = None
    center_y: int | None = None

    if strategy in ("face", "saliency"):
        frame_path = extract_frame(input_path, meta.duration * 0.25)
        try:
            if strategy == "face":
                pt = _detect_face_center(frame_path)
            else:
                pt = _detect_saliency_center(frame_path)

            if pt is not None:
                center_x, center_y = pt
        finally:
            frame_path.unlink(missing_ok=True)

    crop_x, crop_y, crop_w, crop_h = _compute_crop_box(
        meta.width, meta.height, target_aspect, center_x, center_y,
    )

    # Build ffmpeg filter
    vf_parts = [f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y}"]
    if resolution:
        vf_parts.append(f"scale=-2:{resolution}:flags=lanczos")

    vf = ",".join(vf_parts)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-vf", vf,
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "medium",
        "-pix_fmt", "yuv420p",
        "-an",
        "-movflags", "+faststart",
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg crop failed for {input_path}: {result.stderr[:300]}"
        )

    out_meta = probe_video(output_path)

    return CropResult(
        source=str(input_path),
        output=str(output_path),
        strategy=strategy,
        crop_x=crop_x,
        crop_y=crop_y,
        crop_w=crop_w,
        crop_h=crop_h,
        output_width=out_meta.width,
        output_height=out_meta.height,
    )


def crop_batch(
    input_dir: str | Path,
    output_dir: str | Path,
    strategy: str = "center",
    aspect: str = "16:9",
    resolution: int | None = None,
) -> list[CropResult]:
    """Crop every video in a directory."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = discover_videos(input_dir)
    results: list[CropResult] = []

    for i, vp in enumerate(videos):
        print(f"  [{i + 1}/{len(videos)}] {vp.name}", file=sys.stderr)
        out = output_dir / (vp.stem + ".mp4")
        try:
            r = crop_video(
                vp, out,
                strategy=strategy, aspect=aspect, resolution=resolution,
            )
            results.append(r)
        except Exception as exc:
            print(f"    FAILED: {exc}", file=sys.stderr)

    return results
