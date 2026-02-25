"""Tests for kurisu.triage – CLIP embeddings and matching."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest


class TestCLIPEmbedder:
    """Test embedding utilities with fake embeddings."""

    def test_similarity_identical(self, fake_embedder):
        vec = fake_embedder.encode_image("test.png")
        score = np.dot(vec, vec)
        assert score == pytest.approx(1.0, abs=0.01)

    def test_similarity_range(self, fake_embedder):
        a = fake_embedder.encode_image("a.png")
        b = fake_embedder.encode_image("b.png")
        score = float(np.dot(a, b))
        assert -1.0 <= score <= 1.0

    def test_best_match_score(self, fake_embedder):
        frames = fake_embedder.encode_images(
            [Path(f"frame_{i}.png") for i in range(5)]
        )
        ref = fake_embedder.encode_image("ref.png")
        score, idx = fake_embedder.best_match_score(frames, ref)
        assert 0 <= idx < 5
        assert -1.0 <= score <= 1.0

    def test_batch_encode_length(self, fake_embedder):
        paths = [Path(f"img_{i}.png") for i in range(10)]
        embeddings = fake_embedder.encode_images(paths)
        assert len(embeddings) == 10
        assert all(e.shape == (512,) for e in embeddings)

    def test_embeddings_normalized(self, fake_embedder):
        vec = fake_embedder.encode_image("test.png")
        norm = np.linalg.norm(vec)
        assert norm == pytest.approx(1.0, abs=0.01)


class TestTriageOrchestrator:
    def test_triage_no_videos(self, mock_subprocess, tmp_path):
        """Empty directory returns empty results."""
        from kurisu.triage.matcher import triage

        # Create a fake ref image
        from PIL import Image
        ref = tmp_path / "ref.png"
        Image.new("RGB", (64, 48)).save(str(ref))

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        with patch("kurisu.triage.matcher.CLIPEmbedder") as MockEmb:
            report = triage(
                ref_images=[str(ref)],
                videos_dir=str(empty_dir),
            )

        assert report.stats["videos"] == 0
        assert len(report.matches) == 0

    def test_triage_ref_not_found(self, tmp_path):
        from kurisu.triage.matcher import triage

        with pytest.raises(FileNotFoundError):
            triage(
                ref_images=["/nonexistent/ref.png"],
                videos_dir=str(tmp_path),
            )
