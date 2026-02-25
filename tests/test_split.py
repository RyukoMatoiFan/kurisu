"""Tests for kurisu.split – dataset splitting and merging."""

from __future__ import annotations

from pathlib import Path

import pytest

from kurisu.split.splitter import MergeResult, SplitResult, merge_datasets, split_dataset


class TestSplitDataset:
    def test_split_creates_correct_counts(self, tmp_video_dir, tmp_path):
        out = tmp_path / "split_out"
        result = split_dataset(tmp_video_dir, out, ratio=0.67, seed=42)

        assert result.total == 3
        assert result.train_count == 2
        assert result.val_count == 1
        assert result.train_count + result.val_count == result.total
        assert result.ratio == 0.67
        assert result.seed == 42

        # Verify actual files on disk match reported counts
        train_dir = out / "train"
        val_dir = out / "val"
        assert train_dir.is_dir()
        assert val_dir.is_dir()

        train_videos = list(train_dir.glob("*.mp4"))
        val_videos = list(val_dir.glob("*.mp4"))
        assert len(train_videos) == 2
        assert len(val_videos) == 1

        # No overlap between train and val
        train_names = {v.name for v in train_videos}
        val_names = {v.name for v in val_videos}
        assert train_names.isdisjoint(val_names)

        # All original videos accounted for
        assert train_names | val_names == {f"clip_{i:03d}.mp4" for i in range(3)}

    def test_split_copies_sidecars(self, tmp_video_dir, tmp_path):
        out = tmp_path / "split_out"
        split_dataset(tmp_video_dir, out, ratio=0.67, seed=42)

        # Every video in train/ should have its caption sidecar
        train_dir = out / "train"
        for video in train_dir.glob("*.mp4"):
            caption = video.with_suffix(".txt")
            assert caption.exists(), f"Missing caption for {video.name}"
            text = caption.read_text(encoding="utf-8")
            assert len(text) > 0, f"Caption for {video.name} is empty"

    def test_split_reproducible(self, tmp_path):
        # Use isolated source dir
        src = tmp_path / "source"
        src.mkdir()
        for i in range(4):
            (src / f"clip_{i}.mp4").write_bytes(b"\x00" * 100)

        out1 = tmp_path / "s1"
        out2 = tmp_path / "s2"
        split_dataset(src, out1, ratio=0.75, seed=123)
        split_dataset(src, out2, ratio=0.75, seed=123)

        train1 = sorted(f.name for f in (out1 / "train").glob("*.mp4"))
        train2 = sorted(f.name for f in (out2 / "train").glob("*.mp4"))
        assert train1 == train2

        val1 = sorted(f.name for f in (out1 / "val").glob("*.mp4"))
        val2 = sorted(f.name for f in (out2 / "val").glob("*.mp4"))
        assert val1 == val2

    def test_different_seeds_different_splits(self, tmp_path):
        src = tmp_path / "source"
        src.mkdir()
        for i in range(10):
            (src / f"clip_{i}.mp4").write_bytes(b"\x00" * 100)

        out1 = tmp_path / "s1"
        out2 = tmp_path / "s2"
        split_dataset(src, out1, ratio=0.5, seed=1)
        split_dataset(src, out2, ratio=0.5, seed=999)

        train1 = sorted(f.name for f in (out1 / "train").glob("*.mp4"))
        train2 = sorted(f.name for f in (out2 / "train").glob("*.mp4"))
        # With 10 items and different seeds, splits should differ
        assert train1 != train2

    def test_split_empty_dir(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        out = tmp_path / "split_out"
        result = split_dataset(empty, out)
        assert result.total == 0
        assert result.train_count == 0
        assert result.val_count == 0


class TestMergeDatasets:
    def test_merge_two_dirs(self, tmp_path):
        src1 = tmp_path / "src1"
        src2 = tmp_path / "src2"
        src1.mkdir()
        src2.mkdir()
        (src1 / "a.mp4").write_bytes(b"\x00" * 100)
        (src1 / "a.txt").write_text("caption a", encoding="utf-8")
        (src2 / "b.mp4").write_bytes(b"\x01" * 100)

        out = tmp_path / "merged"
        result = merge_datasets([src1, src2], out)

        assert result.total_copied >= 3  # a.mp4 + a.txt + b.mp4
        assert (out / "a.mp4").exists()
        assert (out / "b.mp4").exists()
        assert (out / "a.txt").exists()
        # Verify content is actually the original data
        assert (out / "a.mp4").read_bytes() == b"\x00" * 100
        assert (out / "b.mp4").read_bytes() == b"\x01" * 100
        assert (out / "a.txt").read_text() == "caption a"

    def test_merge_deduplicates_by_name(self, tmp_path):
        src1 = tmp_path / "src1"
        src2 = tmp_path / "src2"
        src1.mkdir()
        src2.mkdir()
        (src1 / "same.mp4").write_bytes(b"\x00" * 100)
        (src2 / "same.mp4").write_bytes(b"\xFF" * 100)

        out = tmp_path / "merged"
        result = merge_datasets([src1, src2], out, deduplicate=True)
        assert result.skipped_duplicates == 1

        # First source wins
        assert (out / "same.mp4").read_bytes() == b"\x00" * 100

    def test_merge_allow_duplicates(self, tmp_path):
        src1 = tmp_path / "src1"
        src2 = tmp_path / "src2"
        src1.mkdir()
        src2.mkdir()
        (src1 / "same.mp4").write_bytes(b"\x00" * 100)
        (src2 / "same.mp4").write_bytes(b"\xFF" * 100)

        out = tmp_path / "merged"
        result = merge_datasets([src1, src2], out, deduplicate=False)
        assert result.skipped_duplicates == 0
