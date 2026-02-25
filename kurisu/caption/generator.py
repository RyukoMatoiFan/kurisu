"""Caption generation via vision LLM (Ollama or OpenAI-compatible API)."""

from __future__ import annotations

import base64
import json
import sys
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kurisu.common.ffmpeg import extract_frame, probe_video
from kurisu.common.video import discover_videos
from kurisu.triage.sampler import cleanup_frames


class CaptionResult(BaseModel):
    """Result of captioning a single video."""

    video: str
    caption: str
    caption_file: str
    frame_timestamp: float
    model: str


DEFAULT_PROMPT = (
    "Describe this image in detail for use as a training caption. "
    "Focus on the subject, action, setting, lighting, camera angle, "
    "and visual style. Be specific and concise."
)


# ---------------------------------------------------------------------------
# LLM backends
# ---------------------------------------------------------------------------

def _call_ollama(
    image_path: Path,
    model: str,
    prompt: str,
    endpoint: str,
) -> str:
    """Send image to Ollama vision model and return generated text."""
    image_bytes = image_path.read_bytes()
    b64_image = base64.b64encode(image_bytes).decode("utf-8")

    payload = {
        "model": model,
        "prompt": prompt,
        "images": [b64_image],
        "stream": False,
    }

    url = endpoint.rstrip("/") + "/api/generate"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "").strip()
    except urllib.error.URLError as exc:
        raise ConnectionError(
            f"Cannot reach Ollama at {endpoint}: {exc}"
        ) from exc


def _call_openai_compatible(
    image_path: Path,
    model: str,
    prompt: str,
    endpoint: str,
    api_key: str | None = None,
) -> str:
    """Send image to an OpenAI-compatible /v1/chat/completions endpoint."""
    image_bytes = image_path.read_bytes()
    b64_image = base64.b64encode(image_bytes).decode("utf-8")

    # Guess MIME type
    suffix = image_path.suffix.lower()
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
            "webp": "image/webp"}.get(suffix.lstrip("."), "image/png")

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{b64_image}",
                        },
                    },
                ],
            }
        ],
        "max_tokens": 512,
    }

    url = endpoint.rstrip("/") + "/v1/chat/completions"
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
    except urllib.error.URLError as exc:
        raise ConnectionError(
            f"Cannot reach API at {endpoint}: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def caption_video(
    video_path: str | Path,
    model: str = "llava",
    endpoint: str = "http://localhost:11434",
    prompt: str = DEFAULT_PROMPT,
    api_key: str | None = None,
    backend: str = "ollama",
    output_dir: str | Path | None = None,
) -> CaptionResult:
    """Generate a caption for a single video.

    Extracts a representative frame (25% into the video), sends it to a
    vision LLM, and writes the result as a ``.txt`` sidecar.
    """
    video_path = Path(video_path)
    meta = probe_video(video_path)

    # Pick frame at 25% (avoids black intro frames)
    timestamp = meta.duration * 0.25
    frame_path: Path | None = None

    try:
        frame_path = extract_frame(video_path, timestamp)

        if backend == "ollama":
            caption = _call_ollama(frame_path, model, prompt, endpoint)
        elif backend == "openai":
            caption = _call_openai_compatible(
                frame_path, model, prompt, endpoint, api_key
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")
    finally:
        if frame_path and frame_path.exists():
            frame_path.unlink(missing_ok=True)

    # Write caption sidecar
    if output_dir:
        caption_path = Path(output_dir) / (video_path.stem + ".txt")
        caption_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        caption_path = video_path.with_suffix(".txt")

    caption_path.write_text(caption, encoding="utf-8")

    return CaptionResult(
        video=str(video_path),
        caption=caption,
        caption_file=str(caption_path),
        frame_timestamp=round(timestamp, 3),
        model=model,
    )


def caption_batch(
    video_dir: str | Path,
    model: str = "llava",
    endpoint: str = "http://localhost:11434",
    prompt: str = DEFAULT_PROMPT,
    api_key: str | None = None,
    backend: str = "ollama",
    output_dir: str | Path | None = None,
    skip_existing: bool = True,
) -> list[CaptionResult]:
    """Generate captions for all videos in a directory."""
    video_dir = Path(video_dir)
    videos = discover_videos(video_dir)
    results: list[CaptionResult] = []

    for i, vp in enumerate(videos):
        # Skip if caption already exists
        if skip_existing:
            existing = vp.with_suffix(".txt")
            if output_dir:
                existing = Path(output_dir) / (vp.stem + ".txt")
            if existing.is_file() and existing.read_text(encoding="utf-8").strip():
                print(f"  [{i + 1}/{len(videos)}] {vp.name} – skipped (exists)", file=sys.stderr)
                continue

        print(f"  [{i + 1}/{len(videos)}] {vp.name}", file=sys.stderr)
        try:
            r = caption_video(
                vp, model=model, endpoint=endpoint, prompt=prompt,
                api_key=api_key, backend=backend, output_dir=output_dir,
            )
            results.append(r)
        except Exception as exc:
            print(f"    FAILED: {exc}", file=sys.stderr)

    return results
