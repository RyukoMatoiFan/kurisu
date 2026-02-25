"""Tests for kurisu.caption – vision LLM captioning."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from kurisu.caption.generator import CaptionResult, DEFAULT_PROMPT


class TestCaptionGeneration:
    def test_default_prompt_has_useful_instructions(self):
        assert len(DEFAULT_PROMPT) > 20
        lower = DEFAULT_PROMPT.lower()
        # Prompt should guide the LLM to describe visual content
        assert "describe" in lower or "detail" in lower
        assert "image" in lower or "frame" in lower

    def test_caption_result_fields(self):
        r = CaptionResult(
            video="test.mp4",
            caption="A person walking in a park under autumn trees.",
            caption_file="test.txt",
            frame_timestamp=2.5,
            model="llava",
        )
        assert r.video == "test.mp4"
        assert r.caption.startswith("A person")
        assert r.frame_timestamp == 2.5
        assert r.model == "llava"
        d = r.model_dump()
        assert d["caption"] == "A person walking in a park under autumn trees."
        assert d["frame_timestamp"] == 2.5

    def test_caption_video_writes_sidecar(self, mock_subprocess, tmp_video_dir, tmp_path):
        """Verify captioning extracts a frame, calls the API, and writes output."""
        from kurisu.caption.generator import caption_video

        video = sorted(tmp_video_dir.glob("*.mp4"))[0]

        # Build a proper context manager mock for urlopen
        fake_body = json.dumps({"response": "A red car driving on a highway."})
        mock_response = MagicMock()
        mock_response.read.return_value = fake_body.encode("utf-8")

        mock_cm = MagicMock()
        mock_cm.__enter__ = MagicMock(return_value=mock_response)
        mock_cm.__exit__ = MagicMock(return_value=False)

        with patch("kurisu.caption.generator.urllib.request.urlopen", return_value=mock_cm):
            result = caption_video(
                video,
                model="llava",
                endpoint="http://localhost:11434",
                output_dir=str(tmp_path),
            )

        # Verify the caption was extracted from the mock response
        assert result.caption == "A red car driving on a highway."
        assert result.model == "llava"
        assert result.frame_timestamp > 0  # Should be duration * 0.25

        # Verify sidecar file was actually written with correct content
        caption_file = Path(result.caption_file)
        assert caption_file.exists()
        written = caption_file.read_text(encoding="utf-8")
        assert written == "A red car driving on a highway."

    def test_caption_batch_skips_existing(self, mock_subprocess, tmp_video_dir):
        """Videos that already have .txt captions should be skipped."""
        from kurisu.caption.generator import caption_batch

        # All videos in tmp_video_dir already have .txt sidecars (from fixture)
        # Verify they actually exist first
        for v in sorted(tmp_video_dir.glob("*.mp4")):
            assert v.with_suffix(".txt").exists(), f"Fixture should have caption for {v.name}"

        with patch("kurisu.caption.generator.caption_video") as mock_cv:
            results = caption_batch(tmp_video_dir, skip_existing=True)

        # caption_video should never be called since all have existing captions
        mock_cv.assert_not_called()
        assert len(results) == 0

    def test_caption_batch_processes_uncaptioned(self, mock_subprocess, tmp_video_dir_no_captions):
        """Videos without captions should be processed."""
        from kurisu.caption.generator import caption_batch

        # Verify no captions exist
        for v in tmp_video_dir_no_captions.glob("*.mp4"):
            assert not v.with_suffix(".txt").exists()

        fake_body = json.dumps({"response": "test caption"})
        mock_response = MagicMock()
        mock_response.read.return_value = fake_body.encode("utf-8")
        mock_cm = MagicMock()
        mock_cm.__enter__ = MagicMock(return_value=mock_response)
        mock_cm.__exit__ = MagicMock(return_value=False)

        with patch("kurisu.caption.generator.urllib.request.urlopen", return_value=mock_cm):
            results = caption_batch(
                tmp_video_dir_no_captions, skip_existing=True
            )

        # Should process both videos (no existing captions)
        assert len(results) == 2
        for r in results:
            assert r.caption == "test caption"
            assert Path(r.caption_file).exists()
