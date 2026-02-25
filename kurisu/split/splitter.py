"""Dataset merge and train/val split utilities."""

from __future__ import annotations

import hashlib
import random
import shutil
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kurisu.common.video import VIDEO_EXTENSIONS, discover_videos


class SplitResult(BaseModel):
    """Result of a train/val split."""

    source_dir: str
    output_dir: str
    total: int
    train_count: int
    val_count: int
    ratio: float
    seed: int


class MergeResult(BaseModel):
    """Result of merging directories."""

    source_dirs: list[str]
    output_dir: str
    total_copied: int
    skipped_duplicates: int


# ---------------------------------------------------------------------------
# Sidecar handling
# ---------------------------------------------------------------------------

_SIDECAR_EXTS = (".txt", ".json", ".png", ".jpg", ".jpeg", ".webp")


def _copy_with_sidecars(
    video: Path,
    dest_dir: Path,
    use_symlinks: bool = False,
) -> int:
    """Copy a video and its sidecar files to *dest_dir*.

    Returns the number of files copied.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    files_to_copy = [video]
    for ext in _SIDECAR_EXTS:
        sidecar = video.with_suffix(ext)
        if sidecar.is_file() and sidecar != video:
            files_to_copy.append(sidecar)

    for src in files_to_copy:
        dest = dest_dir / src.name
        if dest.exists():
            continue
        if use_symlinks:
            dest.symlink_to(src.resolve())
        else:
            shutil.copy2(src, dest)
        count += 1

    return count


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

def split_dataset(
    dataset_dir: str | Path,
    output_dir: str | Path,
    ratio: float = 0.9,
    seed: int = 42,
    use_symlinks: bool = False,
) -> SplitResult:
    """Split a dataset into train/val directories.

    Parameters
    ----------
    dataset_dir : path
        Source directory containing videos (and sidecars).
    output_dir : path
        Will contain ``train/`` and ``val/`` subdirectories.
    ratio : float
        Fraction of videos for training (e.g. 0.9 = 90% train).
    seed : int
        Random seed for reproducible splits.
    use_symlinks : bool
        Symlink instead of copying files.
    """
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"

    videos = discover_videos(dataset_dir)
    if not videos:
        return SplitResult(
            source_dir=str(dataset_dir),
            output_dir=str(output_dir),
            total=0, train_count=0, val_count=0,
            ratio=ratio, seed=seed,
        )

    rng = random.Random(seed)
    shuffled = list(videos)
    rng.shuffle(shuffled)

    split_idx = int(len(shuffled) * ratio)
    train_videos = shuffled[:split_idx]
    val_videos = shuffled[split_idx:]

    print(f"Splitting {len(videos)} videos: {len(train_videos)} train, {len(val_videos)} val", file=sys.stderr)

    for vp in train_videos:
        _copy_with_sidecars(vp, train_dir, use_symlinks)
    for vp in val_videos:
        _copy_with_sidecars(vp, val_dir, use_symlinks)

    return SplitResult(
        source_dir=str(dataset_dir),
        output_dir=str(output_dir),
        total=len(videos),
        train_count=len(train_videos),
        val_count=len(val_videos),
        ratio=ratio,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def merge_datasets(
    source_dirs: list[str | Path],
    output_dir: str | Path,
    use_symlinks: bool = False,
    deduplicate: bool = True,
) -> MergeResult:
    """Merge multiple dataset directories into one.

    Parameters
    ----------
    source_dirs : list of paths
        Directories to merge.
    output_dir : path
        Destination directory.
    use_symlinks : bool
        Symlink instead of copying files.
    deduplicate : bool
        Skip files with identical names from later sources.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_copied = 0
    skipped = 0
    seen_names: set[str] = set()

    for src_dir in source_dirs:
        src_dir = Path(src_dir)
        videos = discover_videos(src_dir)
        print(f"Merging {len(videos)} videos from {src_dir}", file=sys.stderr)

        for vp in videos:
            if deduplicate and vp.name in seen_names:
                skipped += 1
                continue
            seen_names.add(vp.name)
            total_copied += _copy_with_sidecars(vp, output_dir, use_symlinks)

    return MergeResult(
        source_dirs=[str(d) for d in source_dirs],
        output_dir=str(output_dir),
        total_copied=total_copied,
        skipped_duplicates=skipped,
    )
