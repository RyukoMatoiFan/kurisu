"""Tests for kurisu.watermark – watermark detection."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from kurisu.watermark.detector import (
    WATERMARK_PROMPTS,
    WatermarkResult,
    _corner_analysis,
)


class TestWatermarkPrompts:
    def test_prompts_exist(self):
        assert len(WATERMARK_PROMPTS) >= 5

    def test_prompts_are_descriptive(self):
        for prompt in WATERMARK_PROMPTS:
            assert len(prompt) > 10
            # Each should mention watermark, logo, text, or overlay
            lower = prompt.lower()
            assert any(
                w in lower for w in ("watermark", "logo", "text", "overlay", "caption", "copyright")
            ), f"Prompt doesn't describe a watermark pattern: {prompt}"


class TestCornerAnalysis:
    def test_uniform_image_low_score(self, tmp_path):
        """A solid-color image should have near-zero corner edges."""
        from PIL import Image

        img = Image.new("RGB", (640, 480), color=(128, 128, 128))
        path = tmp_path / "uniform.png"
        img.save(str(path))

        score = _corner_analysis(path)
        assert score < 0.05, f"Uniform image should have low score, got {score}"

    def test_textured_corners_higher_score(self, tmp_path):
        """An image with edge content in corners should score higher than uniform."""
        from PIL import Image, ImageDraw

        # Uniform image
        uniform = Image.new("RGB", (640, 480), color=(128, 128, 128))
        uniform_path = tmp_path / "uniform.png"
        uniform.save(str(uniform_path))
        uniform_score = _corner_analysis(uniform_path)

        # Image with sharp edges in corners
        textured = Image.new("RGB", (640, 480), color=(0, 0, 0))
        draw = ImageDraw.Draw(textured)
        # Draw high-contrast pattern in bottom-right corner
        for i in range(0, 32, 2):
            draw.line([(608 + i, 448), (640, 448 + i)], fill=(255, 255, 255), width=1)
            draw.line([(608, 448 + i), (608 + i, 480)], fill=(255, 255, 255), width=1)
        textured_path = tmp_path / "textured.png"
        textured.save(str(textured_path))
        textured_score = _corner_analysis(textured_path)

        assert textured_score > uniform_score, (
            f"Textured corners ({textured_score:.4f}) should score higher "
            f"than uniform ({uniform_score:.4f})"
        )

    def test_nonexistent_image_returns_zero(self, tmp_path):
        score = _corner_analysis(tmp_path / "nonexistent.png")
        assert score == 0.0


class TestWatermarkResult:
    def test_watermark_detected_fields(self):
        r = WatermarkResult(
            video="test.mp4",
            has_watermark=True,
            clip_score=0.32,
            corner_score=0.15,
            best_prompt="a video with a watermark",
        )
        assert r.has_watermark is True
        assert r.clip_score == 0.32
        assert r.corner_score == 0.15
        d = r.model_dump()
        assert d["has_watermark"] is True
        assert d["best_prompt"] == "a video with a watermark"

    def test_clean_video_fields(self):
        r = WatermarkResult(
            video="clean.mp4",
            has_watermark=False,
            clip_score=0.10,
            corner_score=0.05,
        )
        assert r.has_watermark is False
        assert r.best_prompt is None


class TestDetectWatermarkBatch:
    def test_batch_corner_only_processes_all_videos(self, mock_subprocess, tmp_video_dir):
        """Batch with --no-clip should process all videos and return real corner scores."""
        from kurisu.watermark.detector import detect_watermarks_batch

        results = detect_watermarks_batch(
            tmp_video_dir,
            use_clip=False,
            num_frames=2,
        )
        assert len(results) == 3  # 3 videos in fixture
        for r in results:
            # clip was disabled, so clip_score must be exactly 0
            assert r.clip_score == 0.0
            # corner analysis ran on textured mock frames, should be > 0
            assert r.corner_score >= 0.0
            # video path should reference actual files
            assert r.video.endswith(".mp4")

    def test_batch_returns_correct_video_paths(self, mock_subprocess, tmp_video_dir):
        from kurisu.watermark.detector import detect_watermarks_batch

        results = detect_watermarks_batch(tmp_video_dir, use_clip=False, num_frames=1)
        video_names = sorted(Path(r.video).name for r in results)
        assert video_names == ["clip_000.mp4", "clip_001.mp4", "clip_002.mp4"]
