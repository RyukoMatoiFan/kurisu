"""Reference-frame extraction for I2V training datasets."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from kurisu.common.ffmpeg import extract_frame, extract_frames, probe_video
from kurisu.common.video import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, discover_videos
from kurisu.extract.models import (
    ExtractionConfig,
    ExtractionReport,
    ExtractionResult,
    ExtractionStrategy,
)


def compute_sharpness(image_path: str | Path) -> float | None:
    """Laplacian variance sharpness score.  Returns *None* when OpenCV is unavailable."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    lap = cv2.Laplacian(img, cv2.CV_64F)
    return float(np.var(lap))


def extract_first_frame(
    video_path: str | Path,
    output_path: str | Path,
) -> ExtractionResult:
    """Extract the first frame (t=0) of *video_path*."""
    video_path, output_path = Path(video_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extract_frame(video_path, 0.0, output_path)
    sharpness = compute_sharpness(output_path)
    return ExtractionResult(
        source=str(video_path),
        output=str(output_path),
        frame_number=0,
        strategy=ExtractionStrategy.FIRST_FRAME.value,
        sharpness=sharpness,
        source_type="video",
    )


def extract_best_frame(
    video_path: str | Path,
    output_path: str | Path,
    sample_count: int = 10,
) -> ExtractionResult:
    """Sample *sample_count* frames, keep the sharpest one."""
    video_path, output_path = Path(video_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="kurisu_best_"))
    try:
        frames = extract_frames(video_path, count=sample_count, output_dir=tmp_dir)
        if not frames:
            raise RuntimeError(f"No frames extracted from {video_path}")

        best_path: Path = frames[0]
        best_score: float | None = None
        best_idx: int = 0

        for idx, fp in enumerate(frames):
            score = compute_sharpness(fp)
            if score is not None and (best_score is None or score > best_score):
                best_score = score
                best_path = fp
                best_idx = idx

        shutil.copy2(str(best_path), str(output_path))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return ExtractionResult(
        source=str(video_path),
        output=str(output_path),
        frame_number=best_idx,
        strategy=ExtractionStrategy.BEST_FRAME.value,
        sharpness=best_score,
        source_type="video",
    )


def extract_reference(
    source: str | Path,
    output: str | Path,
    config: ExtractionConfig | None = None,
) -> ExtractionResult:
    """Extract a reference frame from a single source (video or image)."""
    source = Path(source)
    output = Path(output)
    config = config or ExtractionConfig()

    if not source.is_file():
        raise FileNotFoundError(f"Source not found: {source}")

    suffix = source.suffix.lower()

    # Image → copy to PNG
    if suffix in IMAGE_EXTENSIONS:
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() != ".png":
            output = output.with_suffix(".png")
        shutil.copy2(str(source), str(output))
        sharpness = compute_sharpness(output)
        return ExtractionResult(
            source=str(source),
            output=str(output),
            frame_number=0,
            strategy="copy",
            sharpness=sharpness,
            source_type="image",
        )

    # Video → dispatch on strategy
    if suffix not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}")

    if config.strategy == ExtractionStrategy.BEST_FRAME:
        return extract_best_frame(source, output, sample_count=config.sample_count)
    return extract_first_frame(source, output)


def extract_directory(
    source_dir: str | Path,
    output_dir: str | Path,
    config: ExtractionConfig | None = None,
) -> ExtractionReport:
    """Batch-extract reference frames for every media file in *source_dir*."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    config = config or ExtractionConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover all video + image files
    files: list[Path] = []
    for p in sorted(source_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in (VIDEO_EXTENSIONS | IMAGE_EXTENSIONS):
            files.append(p)

    if not files:
        print("  No media files found.", file=sys.stderr)
        return ExtractionReport(results=[])

    results: list[ExtractionResult] = []
    for i, fp in enumerate(files):
        print(f"  [{i + 1}/{len(files)}] {fp.name}", file=sys.stderr)
        out_path = output_dir / (fp.stem + ".png")

        if out_path.exists() and not config.overwrite:
            print("    Skipped (exists)", file=sys.stderr)
            results.append(ExtractionResult(
                source=str(fp),
                output=str(out_path),
                frame_number=0,
                strategy=config.strategy.value,
                source_type="video" if fp.suffix.lower() in VIDEO_EXTENSIONS else "image",
                skipped=True,
            ))
            continue

        try:
            r = extract_reference(fp, out_path, config)
            results.append(r)
            detail = f"sharpness={r.sharpness:.1f}" if r.sharpness is not None else "ok"
            print(f"    {detail}", file=sys.stderr)
        except Exception as exc:
            print(f"    FAILED: {exc}", file=sys.stderr)
            results.append(ExtractionResult(
                source=str(fp),
                output=str(out_path),
                frame_number=0,
                strategy=config.strategy.value,
                source_type="video" if fp.suffix.lower() in VIDEO_EXTENSIONS else "image",
                success=False,
                error=str(exc),
            ))

    # Write manifest
    manifest = [r.model_dump() for r in results if r.success and not r.skipped]
    manifest_path = output_dir / "reference_images.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8",
    )
    print(f"\n  Manifest written to {manifest_path}", file=sys.stderr)

    return ExtractionReport(results=results)
