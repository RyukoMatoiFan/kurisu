"""Tests for kurisu.normalize – video normalization."""

from __future__ import annotations

import pytest

from kurisu.normalize.encoder import (
    NormalizeResult,
    nearest_valid_frame_count,
    _needs_reencode,
)


class TestFrameAlignment:
    """4n+1 frame count (Wan VAE constraint)."""

    def test_already_valid(self):
        # 1, 5, 9, 13, ... are valid 4n+1
        assert nearest_valid_frame_count(1) == 1
        assert nearest_valid_frame_count(5) == 5
        assert nearest_valid_frame_count(9) == 9
        assert nearest_valid_frame_count(81) == 81

    def test_round_down(self):
        assert nearest_valid_frame_count(3) == 1
        assert nearest_valid_frame_count(4) == 1
        assert nearest_valid_frame_count(6) == 5
        assert nearest_valid_frame_count(7) == 5
        assert nearest_valid_frame_count(8) == 5
        assert nearest_valid_frame_count(10) == 9
        assert nearest_valid_frame_count(80) == 77
        assert nearest_valid_frame_count(82) == 81

    def test_round_up(self):
        assert nearest_valid_frame_count(2, direction="up") == 5
        assert nearest_valid_frame_count(6, direction="up") == 9
        assert nearest_valid_frame_count(78, direction="up") == 81

    def test_zero_and_negative(self):
        assert nearest_valid_frame_count(0) == 1
        assert nearest_valid_frame_count(-5) == 1

    def test_all_valid_in_range(self):
        """Every 4n+1 value in [1..81] should be a fixed point."""
        for n in range(0, 21):
            val = 4 * n + 1
            assert nearest_valid_frame_count(val) == val, f"{val} should be valid"

    def test_round_down_never_increases(self):
        """Output should always be <= input for direction=down."""
        for count in range(1, 200):
            result = nearest_valid_frame_count(count, "down")
            assert result <= count, f"round_down({count}) = {result} > {count}"
            # And result should be 4n+1
            assert (result - 1) % 4 == 0, f"{result} is not 4n+1"


class TestNeedsReencode:
    def test_matching_specs_no_reencode(self, mock_subprocess, tmp_video_dir):
        from kurisu.common.ffmpeg import probe_video
        from kurisu.common.video import discover_videos

        videos = discover_videos(tmp_video_dir)
        meta = probe_video(videos[0])
        # Fake video is 24fps 720p yuv420p 1:1 SAR
        assert _needs_reencode(meta, fps=24, resolution=720) is False

    def test_fps_mismatch_needs_reencode(self, mock_subprocess, tmp_video_dir):
        from kurisu.common.ffmpeg import probe_video
        from kurisu.common.video import discover_videos

        meta = probe_video(discover_videos(tmp_video_dir)[0])
        # Target 16fps vs actual 24fps → must reencode
        assert _needs_reencode(meta, fps=16, resolution=720) is True

    def test_resolution_mismatch_needs_reencode(self, mock_subprocess, tmp_video_dir):
        from kurisu.common.ffmpeg import probe_video
        from kurisu.common.video import discover_videos

        meta = probe_video(discover_videos(tmp_video_dir)[0])
        # Target 480p vs actual 720p → must reencode
        assert _needs_reencode(meta, fps=24, resolution=480) is True

    def test_non_square_sar_needs_reencode(self):
        from kurisu.common.ffmpeg import VideoMeta

        meta = VideoMeta(
            path="test.mp4", width=1280, height=720, fps=24.0,
            frame_count=240, duration=10.0, codec="h264",
            pix_fmt="yuv420p", sar="4:3",
        )
        assert _needs_reencode(meta, fps=24, resolution=720) is True

    def test_pix_fmt_mismatch_needs_reencode(self):
        from kurisu.common.ffmpeg import VideoMeta

        meta = VideoMeta(
            path="test.mp4", width=1280, height=720, fps=24.0,
            frame_count=240, duration=10.0, codec="h264",
            pix_fmt="yuv444p", sar="1:1",
        )
        assert _needs_reencode(meta, fps=24, resolution=720) is True


class TestNormalizeBatch:
    def test_normalize_batch_produces_results(self, mock_subprocess, tmp_video_dir, tmp_path):
        from kurisu.normalize.encoder import normalize_batch

        out_dir = tmp_path / "normalized"
        results = normalize_batch(
            tmp_video_dir, out_dir, fps=16, resolution=720
        )
        # Must process all 3 videos
        assert len(results) == 3

        for r in results:
            # Each result must have real field values, not defaults
            assert r.source.endswith(".mp4")
            assert r.output.endswith(".mp4")
            assert "normalized" in r.output
            # FPS changed from 24 to 16, so must reencode
            assert r.was_reencoded is True
            # probe returns fps=24 (mock), so result.fps == 24
            assert r.fps == 24.0
            assert r.width == 1280
            assert r.height == 720

    def test_normalize_copies_sidecars(self, mock_subprocess, tmp_video_dir, tmp_path):
        from kurisu.normalize.encoder import normalize_video
        from pathlib import Path

        video = tmp_video_dir / "clip_000.mp4"
        out = tmp_path / "out" / "clip_000.mp4"
        normalize_video(video, out, fps=16)

        # Caption sidecar should be copied
        caption = out.with_suffix(".txt")
        assert caption.exists(), "Caption sidecar was not copied"
        assert "caption" in caption.read_text().lower()
