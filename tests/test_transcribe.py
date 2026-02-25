"""Tests for kurisu.transcribe – Whisper transcription."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from kurisu.transcribe.whisper import Segment, TranscribeResult


class TestTranscribeModels:
    def test_segment_fields(self):
        s = Segment(start=1.5, end=3.2, text="Hello world")
        assert s.start == 1.5
        assert s.end == 3.2
        assert s.text == "Hello world"
        d = s.model_dump()
        assert d == {"start": 1.5, "end": 3.2, "text": "Hello world"}

    def test_result_with_segments(self):
        segs = [
            Segment(start=0.0, end=2.5, text="Hello world"),
            Segment(start=2.5, end=5.0, text="How are you"),
        ]
        r = TranscribeResult(
            video="test.mp4",
            output_file="test.txt",
            text="Hello world How are you",
            segments=segs,
            language="en",
            model="base",
        )
        assert r.language == "en"
        assert len(r.segments) == 2
        assert r.segments[0].text == "Hello world"
        assert r.segments[1].end == 5.0
        assert r.text == "Hello world How are you"

    def test_result_no_audio_has_empty_fields(self):
        r = TranscribeResult(
            video="silent.mp4",
            output_file="",
            text="",
            segments=[],
            language=None,
            model="base",
        )
        assert r.text == ""
        assert len(r.segments) == 0
        assert r.language is None
        assert r.output_file == ""


class TestTranscribeVideo:
    def test_transcribe_skips_silent_video(self, mock_subprocess, tmp_path):
        """If has_audio=False, should return empty result without calling Whisper."""
        from kurisu.transcribe.whisper import transcribe_video
        from kurisu.common.ffmpeg import VideoMeta

        video = tmp_path / "silent.mp4"
        video.write_bytes(b"\x00" * 100)

        fake_meta = VideoMeta(
            path=video, width=1280, height=720, fps=24.0,
            frame_count=240, duration=10.0, codec="h264",
            has_audio=False,
        )
        with patch("kurisu.transcribe.whisper.probe_video", return_value=fake_meta):
            result = transcribe_video(video)

        assert result.text == ""
        assert result.output_file == ""
        assert len(result.segments) == 0
        assert result.video == str(video)

    def test_transcribe_batch_skips_existing_files(self, mock_subprocess, tmp_video_dir):
        """Videos with existing .txt sidecars should be skipped."""
        from kurisu.transcribe.whisper import transcribe_batch

        # Verify fixture has captions
        txts = list(tmp_video_dir.glob("*.txt"))
        assert len(txts) == 3

        with patch("kurisu.transcribe.whisper.transcribe_video") as mock_tv:
            results = transcribe_batch(tmp_video_dir, skip_existing=True)

        mock_tv.assert_not_called()
        assert len(results) == 0

    def test_transcribe_batch_processes_when_no_existing(self, mock_subprocess, tmp_video_dir_no_captions):
        """Videos without .txt sidecars should be processed."""
        from kurisu.transcribe.whisper import transcribe_batch

        # Verify no captions exist
        assert list(tmp_video_dir_no_captions.glob("*.txt")) == []

        fake_result = TranscribeResult(
            video="x.mp4", output_file="x.txt", text="transcribed",
            segments=[], language="en", model="base",
        )
        with patch("kurisu.transcribe.whisper.transcribe_video", return_value=fake_result) as mock_tv:
            results = transcribe_batch(
                tmp_video_dir_no_captions, skip_existing=True
            )

        # Should have called transcribe_video for each video
        assert mock_tv.call_count == 2
        assert len(results) == 2
