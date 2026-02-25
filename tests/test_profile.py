"""Tests for kurisu.profile – dataset profiling."""

from __future__ import annotations

import pytest

from kurisu.profile.analyzer import DatasetProfile, profile_dataset


class TestDatasetProfile:
    def test_profile_counts_all_videos(self, mock_subprocess, tmp_video_dir):
        profile = profile_dataset(tmp_video_dir)
        assert profile.total_videos == 3

    def test_profile_resolution_distribution(self, mock_subprocess, tmp_video_dir):
        profile = profile_dataset(tmp_video_dir)
        # All fake videos are 1280x720
        assert profile.resolution_distribution == {"1280x720": 3}

    def test_profile_fps_distribution(self, mock_subprocess, tmp_video_dir):
        profile = profile_dataset(tmp_video_dir)
        assert profile.fps_distribution == {"24.0": 3}

    def test_profile_codec_distribution(self, mock_subprocess, tmp_video_dir):
        profile = profile_dataset(tmp_video_dir)
        assert profile.codec_distribution == {"h264": 3}

    def test_profile_duration_stats_correct(self, mock_subprocess, tmp_video_dir):
        profile = profile_dataset(tmp_video_dir)
        # All fake videos have duration=10.0
        assert profile.duration_min == 10.0
        assert profile.duration_max == 10.0
        assert profile.duration_mean == 10.0
        assert profile.duration_median == 10.0

    def test_profile_total_duration(self, mock_subprocess, tmp_video_dir):
        profile = profile_dataset(tmp_video_dir)
        assert profile.total_duration_seconds == 30.0  # 3 * 10.0

    def test_profile_frame_count_stats(self, mock_subprocess, tmp_video_dir):
        profile = profile_dataset(tmp_video_dir)
        assert profile.frame_count_min == 240
        assert profile.frame_count_max == 240
        assert profile.frame_count_mean == 240.0

    def test_profile_caption_stats_when_present(self, mock_subprocess, tmp_video_dir):
        profile = profile_dataset(tmp_video_dir)
        assert profile.videos_with_captions == 3
        assert profile.caption_word_count_min is not None
        assert profile.caption_word_count_min > 0
        assert profile.caption_word_count_max >= profile.caption_word_count_min

    def test_profile_empty_dir_zeroes(self, mock_subprocess, tmp_path):
        profile = profile_dataset(tmp_path)
        assert profile.total_videos == 0
        assert profile.total_duration_seconds == 0.0
        assert profile.resolution_distribution == {}
        assert profile.videos_with_captions == 0
        assert profile.caption_word_count_min is None

    def test_profile_audio_detection(self, mock_subprocess, tmp_video_dir):
        profile = profile_dataset(tmp_video_dir)
        assert profile.has_audio_count == 3  # Fake probe says has_audio=True

    def test_profile_total_size(self, mock_subprocess, tmp_video_dir):
        profile = profile_dataset(tmp_video_dir)
        # Fake probe returns size=2500000 per file
        assert profile.total_size_bytes == 3 * 2500000

    def test_profile_serialization_roundtrip(self, mock_subprocess, tmp_video_dir):
        """model_dump should contain all expected keys with correct types."""
        profile = profile_dataset(tmp_video_dir)
        d = profile.model_dump()

        assert isinstance(d["resolution_distribution"], dict)
        assert isinstance(d["fps_distribution"], dict)
        assert isinstance(d["codec_distribution"], dict)
        assert isinstance(d["total_duration_seconds"], float)
        assert isinstance(d["total_videos"], int)
        assert d["total_videos"] == 3
        assert d["duration_mean"] == 10.0
