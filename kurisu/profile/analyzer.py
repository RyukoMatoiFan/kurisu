"""Dataset profiling – aggregate statistics across all videos."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kurisu.common.ffmpeg import VideoMeta, probe_video
from kurisu.common.video import VIDEO_EXTENSIONS, discover_videos


class DatasetProfile(BaseModel):
    """Aggregate statistics for a video dataset."""

    dataset_dir: str
    total_videos: int
    total_size_bytes: int
    total_duration_seconds: float

    # Distributions
    resolution_distribution: dict[str, int]
    fps_distribution: dict[str, int]
    codec_distribution: dict[str, int]
    container_distribution: dict[str, int]

    # Duration stats
    duration_min: float
    duration_max: float
    duration_mean: float
    duration_median: float

    # Frame count stats
    frame_count_min: int
    frame_count_max: int
    frame_count_mean: float

    # Caption stats (if captions present)
    videos_with_captions: int
    caption_word_count_min: int | None = None
    caption_word_count_max: int | None = None
    caption_word_count_mean: float | None = None

    # Quality warnings
    non_square_sar_count: int = 0
    has_audio_count: int = 0


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


def _caption_stats(videos: list[Path]) -> dict[str, Any]:
    """Scan for .txt sidecars and compute word-count stats."""
    word_counts: list[int] = []
    count_with = 0
    for vp in videos:
        caption = vp.with_suffix(".txt")
        if caption.is_file():
            count_with += 1
            text = caption.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                word_counts.append(len(text.split()))

    result: dict[str, Any] = {"videos_with_captions": count_with}
    if word_counts:
        result["caption_word_count_min"] = min(word_counts)
        result["caption_word_count_max"] = max(word_counts)
        result["caption_word_count_mean"] = round(
            sum(word_counts) / len(word_counts), 1
        )
    return result


def profile_dataset(dataset_dir: str | Path) -> DatasetProfile:
    """Probe every video in *dataset_dir* and build aggregate stats."""
    dataset_dir = Path(dataset_dir)
    videos = discover_videos(dataset_dir)

    if not videos:
        return DatasetProfile(
            dataset_dir=str(dataset_dir),
            total_videos=0,
            total_size_bytes=0,
            total_duration_seconds=0.0,
            resolution_distribution={},
            fps_distribution={},
            codec_distribution={},
            container_distribution={},
            duration_min=0.0,
            duration_max=0.0,
            duration_mean=0.0,
            duration_median=0.0,
            frame_count_min=0,
            frame_count_max=0,
            frame_count_mean=0.0,
            videos_with_captions=0,
        )

    metas: list[VideoMeta] = []
    total_size = 0

    for i, vp in enumerate(videos):
        print(f"  [{i + 1}/{len(videos)}] {vp.name}", file=sys.stderr)
        try:
            m = probe_video(vp)
            metas.append(m)
            total_size += m.file_size or vp.stat().st_size
        except Exception as exc:
            print(f"    FAILED: {exc}", file=sys.stderr)

    if not metas:
        return DatasetProfile(
            dataset_dir=str(dataset_dir),
            total_videos=len(videos),
            total_size_bytes=total_size,
            total_duration_seconds=0.0,
            resolution_distribution={},
            fps_distribution={},
            codec_distribution={},
            container_distribution={},
            duration_min=0.0,
            duration_max=0.0,
            duration_mean=0.0,
            duration_median=0.0,
            frame_count_min=0,
            frame_count_max=0,
            frame_count_mean=0.0,
            videos_with_captions=0,
        )

    resolutions = Counter(m.display_resolution for m in metas)
    fpses = Counter(str(m.fps) for m in metas)
    codecs = Counter(m.codec for m in metas)
    containers = Counter(m.container or "unknown" for m in metas)

    durations = [m.duration for m in metas]
    frame_counts = [m.frame_count for m in metas]

    cap_stats = _caption_stats(videos)

    return DatasetProfile(
        dataset_dir=str(dataset_dir),
        total_videos=len(videos),
        total_size_bytes=total_size,
        total_duration_seconds=round(sum(durations), 2),
        resolution_distribution=dict(resolutions.most_common()),
        fps_distribution=dict(fpses.most_common()),
        codec_distribution=dict(codecs.most_common()),
        container_distribution=dict(containers.most_common()),
        duration_min=round(min(durations), 3),
        duration_max=round(max(durations), 3),
        duration_mean=round(sum(durations) / len(durations), 3),
        duration_median=round(_median(durations), 3),
        frame_count_min=min(frame_counts),
        frame_count_max=max(frame_counts),
        frame_count_mean=round(sum(frame_counts) / len(frame_counts), 1),
        videos_with_captions=cap_stats["videos_with_captions"],
        caption_word_count_min=cap_stats.get("caption_word_count_min"),
        caption_word_count_max=cap_stats.get("caption_word_count_max"),
        caption_word_count_mean=cap_stats.get("caption_word_count_mean"),
        non_square_sar_count=sum(1 for m in metas if not m.is_square_sar),
        has_audio_count=sum(1 for m in metas if m.has_audio),
    )
