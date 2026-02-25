"""Triage orchestrator – match reference images against video clips."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kurisu.common.video import discover_videos
from kurisu.triage.embeddings import CLIPEmbedder
from kurisu.triage.sampler import cleanup_frames, sample_clip_frames


class TriageMatch(BaseModel):
    """A single video that matched a reference image."""

    video: str
    score: float
    best_frame: int
    timestamp: float


class TriageReport(BaseModel):
    """Full result of a triage run."""

    matches: list[TriageMatch]
    unmatched: list[str]
    stats: dict[str, Any]


def triage(
    ref_images: list[str | Path],
    videos_dir: str | Path,
    threshold: float = 0.70,
    frames_per_video: int = 5,
) -> TriageReport:
    """Run CLIP-based reference-image triage.

    1. Discover videos in *videos_dir*.
    2. Encode reference image(s).
    3. For each video: sample frames → encode → compute best similarity.
    4. Return matches above *threshold*, sorted by score descending.
    """
    ref_paths = [Path(p) for p in ref_images]
    for p in ref_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Reference image not found: {p}")

    videos = discover_videos(videos_dir)
    if not videos:
        return TriageReport(matches=[], unmatched=[], stats={"videos": 0})

    embedder = CLIPEmbedder()

    # Encode reference images
    print(f"Encoding {len(ref_paths)} reference image(s)…", file=sys.stderr)
    ref_embeddings = embedder.encode_images(ref_paths)

    matches: list[TriageMatch] = []
    unmatched: list[str] = []

    for i, video_path in enumerate(videos):
        print(
            f"  [{i + 1}/{len(videos)}] {video_path.name}",
            file=sys.stderr,
            end="",
        )
        frames: list[Path] = []
        try:
            frames = sample_clip_frames(video_path, count=frames_per_video)
            if not frames:
                print(" – no frames", file=sys.stderr)
                unmatched.append(str(video_path))
                continue

            frame_embeddings = embedder.encode_images(frames)

            # Best similarity across all refs × all frames
            best_score = -1.0
            best_frame_idx = 0
            for ref_emb in ref_embeddings:
                score, idx = embedder.best_match_score(
                    frame_embeddings, ref_emb
                )
                if score > best_score:
                    best_score = score
                    best_frame_idx = idx

            if best_score >= threshold:
                from kurisu.common.ffmpeg import probe_video

                meta = probe_video(video_path)
                frame_interval = (
                    meta.duration / max(len(frames), 1)
                )
                timestamp = round(best_frame_idx * frame_interval, 3)
                matches.append(
                    TriageMatch(
                        video=str(video_path),
                        score=round(best_score, 4),
                        best_frame=best_frame_idx,
                        timestamp=timestamp,
                    )
                )
                print(f" ✓ {best_score:.3f}", file=sys.stderr)
            else:
                unmatched.append(str(video_path))
                print(f" ✗ {best_score:.3f}", file=sys.stderr)
        finally:
            cleanup_frames(frames)

    matches.sort(key=lambda m: m.score, reverse=True)

    return TriageReport(
        matches=matches,
        unmatched=unmatched,
        stats={
            "videos": len(videos),
            "matched": len(matches),
            "unmatched": len(unmatched),
            "threshold": threshold,
            "frames_per_video": frames_per_video,
            "references": len(ref_paths),
        },
    )
