"""Watermark and overlay detection using CLIP and corner analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from kurisu.common.ffmpeg import extract_frames, probe_video
from kurisu.common.video import discover_videos
from kurisu.triage.sampler import cleanup_frames


class WatermarkResult(BaseModel):
    """Watermark detection result for a single video."""

    video: str
    has_watermark: bool
    clip_score: float
    corner_score: float
    best_prompt: str | None = None


# CLIP prompts that match common watermark/overlay patterns
WATERMARK_PROMPTS = [
    "a video with a watermark logo in the corner",
    "stock footage with a semi-transparent watermark overlay",
    "a video frame with text overlay watermark",
    "a video with a channel logo bug in the corner",
    "an image with a copyright watermark",
    "a photo with a stock photo agency watermark",
    "a video with subtitles or caption text burned in",
]

DEFAULT_THRESHOLD = 0.25


def _corner_analysis(frame_path: Path) -> float:
    """Analyze corners for consistent bright/opaque overlays.

    Returns a score 0.0–1.0. Higher = more likely watermark.
    Checks if corners have suspiciously uniform or high-contrast small regions.
    """
    try:
        import cv2
    except ImportError:
        return 0.0

    img = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0

    h, w = img.shape
    # Corner regions (5% of each dimension)
    margin_x = max(1, w // 20)
    margin_y = max(1, h // 20)

    corners = [
        img[:margin_y, :margin_x],              # top-left
        img[:margin_y, w - margin_x:],           # top-right
        img[h - margin_y:, :margin_x],           # bottom-left
        img[h - margin_y:, w - margin_x:],       # bottom-right
    ]

    scores: list[float] = []
    for corner in corners:
        # High local contrast (edges) in a small area suggests logo/text
        laplacian = cv2.Laplacian(corner, cv2.CV_64F)
        edge_density = float(laplacian.var())
        # Normalize: typical range 0-500, cap at 1.0
        scores.append(min(edge_density / 500.0, 1.0))

    # Return max corner score
    return max(scores) if scores else 0.0


def _clip_watermark_score(
    frame_paths: list[Path],
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[float, str | None]:
    """Score frames against watermark CLIP prompts.

    Returns ``(best_score, best_prompt)``.
    """
    from kurisu.triage.embeddings import CLIPEmbedder

    embedder = CLIPEmbedder()
    frame_embeddings = embedder.encode_images(frame_paths)
    prompt_embeddings = embedder.encode_texts(WATERMARK_PROMPTS)

    best_score = 0.0
    best_prompt: str | None = None

    for f_emb in frame_embeddings:
        for p_idx, p_emb in enumerate(prompt_embeddings):
            score = float(np.dot(f_emb, p_emb))
            if score > best_score:
                best_score = score
                best_prompt = WATERMARK_PROMPTS[p_idx]

    return best_score, best_prompt


def detect_watermark(
    video_path: str | Path,
    threshold: float = DEFAULT_THRESHOLD,
    num_frames: int = 3,
    use_clip: bool = True,
) -> WatermarkResult:
    """Detect watermarks in a video using CLIP prompts and corner analysis.

    Parameters
    ----------
    video_path : path
        Input video file.
    threshold : float
        CLIP similarity threshold for watermark detection.
    num_frames : int
        Number of frames to sample and analyze.
    use_clip : bool
        Whether to use CLIP for detection (slower but more accurate).
    """
    video_path = Path(video_path)
    frames: list[Path] = []

    try:
        frames = extract_frames(video_path, count=num_frames)
        if not frames:
            return WatermarkResult(
                video=str(video_path),
                has_watermark=False,
                clip_score=0.0,
                corner_score=0.0,
            )

        # Corner analysis (fast, always runs)
        corner_scores = [_corner_analysis(f) for f in frames]
        avg_corner = sum(corner_scores) / len(corner_scores) if corner_scores else 0.0

        # CLIP analysis (slower, optional)
        clip_score = 0.0
        best_prompt = None
        if use_clip:
            clip_score, best_prompt = _clip_watermark_score(frames, threshold)

        has_watermark = clip_score >= threshold or avg_corner > 0.6

        return WatermarkResult(
            video=str(video_path),
            has_watermark=has_watermark,
            clip_score=round(clip_score, 4),
            corner_score=round(avg_corner, 4),
            best_prompt=best_prompt if clip_score >= threshold else None,
        )
    finally:
        cleanup_frames(frames)


def detect_watermarks_batch(
    video_dir: str | Path,
    threshold: float = DEFAULT_THRESHOLD,
    num_frames: int = 3,
    use_clip: bool = True,
) -> list[WatermarkResult]:
    """Detect watermarks in all videos in a directory."""
    videos = discover_videos(video_dir)
    results: list[WatermarkResult] = []

    for i, vp in enumerate(videos):
        print(f"  [{i + 1}/{len(videos)}] {vp.name}", file=sys.stderr)
        try:
            r = detect_watermark(
                vp, threshold=threshold,
                num_frames=num_frames, use_clip=use_clip,
            )
            results.append(r)
            flag = " !!WATERMARK" if r.has_watermark else ""
            print(
                f"    clip={r.clip_score:.3f} corner={r.corner_score:.3f}{flag}",
                file=sys.stderr,
            )
        except Exception as exc:
            print(f"    FAILED: {exc}", file=sys.stderr)

    return results
