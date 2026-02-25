"""Tests for kurisu.common – ffmpeg wrappers and video discovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from kurisu.common.video import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    discover_images,
    discover_videos,
)


# ── Video discovery ─────────────────────────────────────────────────────

class TestDiscoverVideos:
    def test_finds_mp4_files(self, tmp_video_dir):
        videos = discover_videos(tmp_video_dir)
        assert len(videos) == 3
        assert all(v.suffix == ".mp4" for v in videos)

    def test_ignores_non_video_files(self, tmp_video_dir):
        # .txt and .png files exist but should not be returned
        videos = discover_videos(tmp_video_dir)
        suffixes = {v.suffix for v in videos}
        assert suffixes == {".mp4"}

    def test_empty_directory(self, tmp_path):
        videos = discover_videos(tmp_path)
        assert videos == []

    def test_nonexistent_directory_raises(self):
        with pytest.raises(FileNotFoundError):
            discover_videos("/nonexistent/path/xyz")

    def test_recursive_discovery(self, tmp_path):
        sub = tmp_path / "subdir"
        sub.mkdir()
        (sub / "nested.mp4").write_bytes(b"\x00")
        (tmp_path / "top.mp4").write_bytes(b"\x00")
        videos = discover_videos(tmp_path)
        assert len(videos) == 2

    def test_all_video_extensions(self, tmp_path):
        for ext in VIDEO_EXTENSIONS:
            (tmp_path / f"test{ext}").write_bytes(b"\x00")
        videos = discover_videos(tmp_path)
        assert len(videos) == len(VIDEO_EXTENSIONS)


class TestDiscoverImages:
    def test_finds_images(self, tmp_video_dir):
        images = discover_images(tmp_video_dir)
        assert len(images) == 3
        assert all(i.suffix == ".png" for i in images)


# ── FFmpeg wrappers ─────────────────────────────────────────────────────

class TestProbeVideo:
    def test_probe_returns_metadata(self, mock_subprocess, tmp_video_dir):
        from kurisu.common.ffmpeg import probe_video

        videos = discover_videos(tmp_video_dir)
        meta = probe_video(videos[0])

        assert meta.width == 1280
        assert meta.height == 720
        assert meta.fps == 24.0
        assert meta.frame_count == 240
        assert meta.codec == "h264"
        assert meta.duration == 10.0
        assert meta.has_audio is True
        assert meta.is_square_sar is True
        assert meta.display_resolution == "1280x720"
        assert meta.aspect_ratio == pytest.approx(1280 / 720, rel=1e-3)

    def test_probe_pix_fmt(self, mock_subprocess, tmp_video_dir):
        from kurisu.common.ffmpeg import probe_video

        meta = probe_video(tmp_video_dir / "clip_000.mp4")
        assert meta.pix_fmt == "yuv420p"


class TestExtractFrames:
    def test_extract_frames_creates_files(self, mock_subprocess, tmp_video_dir):
        from kurisu.common.ffmpeg import extract_frames

        videos = discover_videos(tmp_video_dir)
        frames = extract_frames(videos[0], count=5)
        assert len(frames) == 5
        assert all(f.suffix == ".png" for f in frames)
        assert all(f.exists() for f in frames)

    def test_extract_frame_single(self, mock_subprocess, tmp_video_dir):
        from kurisu.common.ffmpeg import extract_frame

        videos = discover_videos(tmp_video_dir)
        frame = extract_frame(videos[0], 2.5)
        assert frame.exists()
        assert frame.suffix == ".png"


# ── VideoMeta model ─────────────────────────────────────────────────────

class TestVideoMeta:
    def test_sar_parsing(self):
        from kurisu.common.ffmpeg import _parse_sar

        assert _parse_sar(None) == "1:1"
        assert _parse_sar("N/A") == "1:1"
        assert _parse_sar("0:0") == "1:1"
        assert _parse_sar("1:1") == "1:1"
        assert _parse_sar("4/3") == "4:3"

    def test_frame_rate_parsing(self):
        from kurisu.common.ffmpeg import _parse_frame_rate

        assert _parse_frame_rate("24/1") == 24.0
        assert _parse_frame_rate("24000/1001") == pytest.approx(23.976, rel=1e-3)
        assert _parse_frame_rate("30/1") == 30.0
        assert _parse_frame_rate("0/0") == 0.0
