"""Tests for kurisu.scene – scene detection."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from kurisu.scene.detector import SceneBoundary, SceneResult, detect_scenes_for_path


class TestSceneBoundary:
    def test_model_fields(self):
        b = SceneBoundary(
            index=0, start_time=0.0, end_time=5.2,
            start_frame=0, end_frame=125,
        )
        assert b.index == 0
        assert b.end_time == 5.2
        assert b.end_frame == 125

    def test_serialization(self):
        b = SceneBoundary(
            index=1, start_time=5.2, end_time=10.0,
            start_frame=125, end_frame=240,
        )
        d = b.model_dump()
        assert d["index"] == 1
        assert d["start_time"] == 5.2


class TestDetectScenesForPath:
    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            detect_scenes_for_path("/nonexistent/video.mp4")

    def test_single_file(self, tmp_path):
        video = tmp_path / "test.mp4"
        video.write_bytes(b"\x00" * 100)

        # Mock scenedetect
        mock_scene_list = [
            (MagicMock(get_seconds=lambda: 0.0, get_frames=lambda: 0),
             MagicMock(get_seconds=lambda: 5.0, get_frames=lambda: 120)),
            (MagicMock(get_seconds=lambda: 5.0, get_frames=lambda: 120),
             MagicMock(get_seconds=lambda: 10.0, get_frames=lambda: 240)),
        ]

        with patch("kurisu.scene.detector.detect_scenes") as mock_detect:
            mock_detect.return_value = [
                SceneBoundary(index=0, start_time=0.0, end_time=5.0,
                              start_frame=0, end_frame=120),
                SceneBoundary(index=1, start_time=5.0, end_time=10.0,
                              start_frame=120, end_frame=240),
            ]
            results = detect_scenes_for_path(str(video))

        assert len(results) == 1
        assert results[0].video == str(video)
        assert len(results[0].scenes) == 2

    def test_directory(self, tmp_video_dir):
        with patch("kurisu.scene.detector.detect_scenes") as mock_detect:
            mock_detect.return_value = [
                SceneBoundary(index=0, start_time=0.0, end_time=10.0,
                              start_frame=0, end_frame=240),
            ]
            results = detect_scenes_for_path(str(tmp_video_dir))

        assert len(results) == 3  # 3 videos in fixture
