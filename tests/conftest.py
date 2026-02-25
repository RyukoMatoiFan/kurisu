"""Shared fixtures for kurisu tests."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Fake ffprobe / ffmpeg
# ---------------------------------------------------------------------------

FAKE_PROBE_OUTPUT = json.dumps({
    "streams": [
        {
            "codec_type": "video",
            "codec_name": "h264",
            "width": 1280,
            "height": 720,
            "r_frame_rate": "24/1",
            "nb_frames": "240",
            "pix_fmt": "yuv420p",
            "sample_aspect_ratio": "1:1",
        },
        {
            "codec_type": "audio",
            "codec_name": "aac",
        },
    ],
    "format": {
        "duration": "10.0",
        "bit_rate": "2000000",
        "size": "2500000",
        "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
    },
})


def _make_textured_frame(path: Path, w: int = 64, h: int = 48) -> None:
    """Create a PNG with visible edges so Laplacian/corner analysis is non-zero."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (w, h), color=(60, 60, 60))
    draw = ImageDraw.Draw(img)
    # Diagonal stripes + grid → non-trivial edge content
    for y in range(0, h, 3):
        draw.line([(0, y), (w - 1, y)], fill=(220, 220, 220), width=1)
    for x in range(0, w, 5):
        draw.line([(x, 0), (x, h - 1)], fill=(30, 30, 30), width=1)
    # Bright spot in bottom-right corner (for corner analysis tests)
    draw.rectangle([w - 10, h - 10, w - 1, h - 1], fill=(255, 255, 0))
    img.save(str(path))


def fake_subprocess_run(cmd, **kwargs):
    """Drop-in for subprocess.run that fakes ffprobe and ffmpeg."""
    exe = cmd[0] if cmd else ""

    result = MagicMock(spec=subprocess.CompletedProcess)
    result.returncode = 0
    result.stderr = ""

    if exe == "ffprobe":
        result.stdout = FAKE_PROBE_OUTPUT
        return result

    if exe == "ffmpeg":
        # Case 1: batch frame extraction (fps filter with output pattern)
        for arg in cmd:
            if "frame_%04d" in str(arg):
                out_dir = Path(arg).parent
                out_dir.mkdir(parents=True, exist_ok=True)
                from PIL import Image
                for n in range(1, 6):
                    _make_textured_frame(out_dir / f"frame_{n:04d}.png")
                result.stdout = ""
                return result

        # Case 2: single frame extraction (-frames:v 1 → .png output)
        out_path = Path(cmd[-1])
        if "-frames:v" in cmd and out_path.suffix.lower() in (".png", ".jpg", ".jpeg"):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            _make_textured_frame(out_path)
            result.stdout = ""
            return result

        # Case 3: encoding/crop/normalize — create a fake .mp4 output
        if out_path.suffix.lower() in (".mp4", ".mkv", ".mov"):
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"\x00\x00\x00\x1cftypisom" + b"\x00" * 100)

        result.stdout = ""
        return result

    # Fallback
    result.stdout = ""
    return result


@pytest.fixture
def mock_subprocess(monkeypatch):
    """Patch subprocess.run globally to fake ffmpeg/ffprobe."""
    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)


@pytest.fixture
def tmp_video_dir(tmp_path):
    """Create a temp directory with fake video files and sidecars."""
    for i in range(3):
        name = f"clip_{i:03d}"
        # Fake video file (just needs to exist for discovery)
        video = tmp_path / f"{name}.mp4"
        video.write_bytes(b"\x00" * 1024)
        # Caption sidecar
        caption = tmp_path / f"{name}.txt"
        caption.write_text(f"A caption for clip {i} with several words in it.", encoding="utf-8")
        # Reference image with texture (non-zero Laplacian variance)
        ref = tmp_path / f"{name}.png"
        _make_textured_frame(ref)

    return tmp_path


@pytest.fixture
def tmp_video_dir_no_captions(tmp_path):
    """Temp directory with videos but no caption sidecars."""
    for i in range(2):
        video = tmp_path / f"video_{i}.mp4"
        video.write_bytes(b"\x00" * 512)
    return tmp_path


@pytest.fixture
def fake_embedder():
    """A mock CLIPEmbedder that returns deterministic embeddings."""
    embedder = MagicMock()

    def _encode_image(path):
        # Deterministic embedding based on filename hash
        seed = hash(str(path)) % 10000
        rng = np.random.RandomState(seed)
        vec = rng.randn(512).astype(np.float32)
        vec /= np.linalg.norm(vec)
        return vec

    def _encode_images(paths):
        return [_encode_image(p) for p in paths]

    def _encode_text(text):
        seed = hash(text) % 10000
        rng = np.random.RandomState(seed)
        vec = rng.randn(512).astype(np.float32)
        vec /= np.linalg.norm(vec)
        return vec

    def _encode_texts(texts):
        return [_encode_text(t) for t in texts]

    def _similarity(a, b):
        return float(np.dot(a, b))

    def _best_match(frame_embs, ref_emb):
        scores = [float(np.dot(e, ref_emb)) for e in frame_embs]
        best_idx = int(np.argmax(scores))
        return scores[best_idx], best_idx

    embedder.encode_image = _encode_image
    embedder.encode_images = _encode_images
    embedder.encode_text = _encode_text
    embedder.encode_texts = _encode_texts
    embedder.similarity = staticmethod(_similarity)
    embedder.best_match_score = staticmethod(_best_match)

    return embedder
