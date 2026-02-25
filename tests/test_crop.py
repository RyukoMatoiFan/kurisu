"""Tests for kurisu.crop – smart cropping."""

from __future__ import annotations

import pytest

from kurisu.crop.cropper import CropResult, _compute_crop_box, _parse_aspect


class TestAspectParsing:
    def test_ratio_string(self):
        assert _parse_aspect("16:9") == pytest.approx(16 / 9, rel=1e-3)
        assert _parse_aspect("1:1") == 1.0
        assert _parse_aspect("4:3") == pytest.approx(4 / 3, rel=1e-3)

    def test_decimal_string(self):
        assert _parse_aspect("1.777") == pytest.approx(1.777)
        assert _parse_aspect("2.0") == 2.0


class TestCropBox:
    def test_center_crop_wider_source(self):
        # 1920x1080 (16:9) cropped to 1:1
        x, y, w, h = _compute_crop_box(1920, 1080, 1.0)
        assert w == h  # Square
        assert w == 1080  # Height-limited
        assert y == 0
        assert x == (1920 - 1080) // 2

    def test_center_crop_taller_source(self):
        # 1080x1920 (9:16) cropped to 16:9
        x, y, w, h = _compute_crop_box(1080, 1920, 16 / 9)
        assert w == 1080  # Width-limited
        assert h < 1920
        assert x == 0

    def test_center_crop_matching_aspect(self):
        # Already 16:9
        x, y, w, h = _compute_crop_box(1920, 1080, 16 / 9)
        assert w <= 1920
        assert h <= 1080
        # Should use full frame (minus rounding)
        assert w >= 1918
        assert h >= 1078

    def test_custom_center_point(self):
        # Face detected at top-left
        x, y, w, h = _compute_crop_box(
            1920, 1080, 1.0, center_x=200, center_y=200
        )
        assert w == h
        # Crop should be near top-left but clamped to bounds
        assert x >= 0
        assert y >= 0

    def test_even_dimensions(self):
        # Ensure output is always even (codec requirement)
        x, y, w, h = _compute_crop_box(1921, 1081, 16 / 9)
        assert w % 2 == 0
        assert h % 2 == 0

    def test_edge_clamping(self):
        # Center point at extreme edge
        x, y, w, h = _compute_crop_box(
            1920, 1080, 1.0, center_x=1919, center_y=1079
        )
        assert x + w <= 1920
        assert y + h <= 1080
