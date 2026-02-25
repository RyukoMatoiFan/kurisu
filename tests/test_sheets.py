"""Tests for kurisu.sheets – contact sheet generation."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from kurisu.sheets.generator import SheetResult, generate_sheet


class TestContactSheets:
    def test_generate_sheet_creates_valid_grid(self, mock_subprocess, tmp_video_dir, tmp_path):
        videos = sorted(tmp_video_dir.glob("*.mp4"))
        output = tmp_path / "sheet.jpg"

        result = generate_sheet(
            videos[0], output, num_frames=4, cols=2, thumb_width=160,
        )

        # Verify result fields are populated correctly
        assert result.video == str(videos[0])
        assert result.output == str(output)
        assert result.frames_used == 5  # mock always creates 5 frames
        assert result.cols == 2
        assert result.thumb_width == 160
        assert result.thumb_height > 0
        assert result.rows > 0

        # Verify actual image was created with correct dimensions
        assert output.exists()
        img = Image.open(str(output))
        assert img.width == 2 * 160  # cols * thumb_width
        # rows * thumb_height + header (30px)
        expected_height = result.rows * result.thumb_height + 30
        assert img.height == expected_height

    def test_generate_sheet_different_grid(self, mock_subprocess, tmp_video_dir, tmp_path):
        videos = sorted(tmp_video_dir.glob("*.mp4"))
        output = tmp_path / "sheet3.jpg"

        result = generate_sheet(
            videos[0], output, num_frames=6, cols=3, thumb_width=200,
        )
        assert result.cols == 3
        img = Image.open(str(output))
        assert img.width == 3 * 200

    def test_sheet_pixels_are_not_blank(self, mock_subprocess, tmp_video_dir, tmp_path):
        """Verify the contact sheet actually contains frame data, not just black."""
        videos = sorted(tmp_video_dir.glob("*.mp4"))
        output = tmp_path / "sheet.jpg"

        generate_sheet(videos[0], output, num_frames=4, cols=2, thumb_width=160)
        img = Image.open(str(output))
        pixels = list(img.getdata())

        # Count non-dark pixels (background is rgb(24,24,24))
        bright = sum(1 for r, g, b in pixels if r > 30 or g > 30 or b > 30)
        total = len(pixels)
        # At least 20% of pixels should be non-background (frame content)
        assert bright / total > 0.2, f"Sheet appears blank: only {bright}/{total} bright pixels"

    def test_batch_generation(self, mock_subprocess, tmp_video_dir, tmp_path):
        from kurisu.sheets.generator import generate_sheets_batch

        out_dir = tmp_path / "sheets"
        results = generate_sheets_batch(tmp_video_dir, out_dir, num_frames=4, cols=2)
        assert len(results) == 3
        # Each sheet should exist on disk
        for r in results:
            assert Path(r.output).exists()
            assert Path(r.output).stat().st_size > 0
