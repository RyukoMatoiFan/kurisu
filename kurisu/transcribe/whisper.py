"""Audio transcription via Whisper."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from pydantic import BaseModel

from kurisu.common.ffmpeg import probe_video
from kurisu.common.video import discover_videos


class Segment(BaseModel):
    """One transcribed segment with timestamps."""

    start: float
    end: float
    text: str


class TranscribeResult(BaseModel):
    """Result of transcribing a single video."""

    video: str
    output_file: str
    text: str
    segments: list[Segment]
    language: str | None = None
    model: str = "base"


def _check_whisper() -> None:
    try:
        import whisper as _w  # noqa: F401
    except ImportError:
        raise ImportError(
            "openai-whisper not installed. "
            "Run:  pip install openai-whisper"
        )


def _extract_audio(video_path: Path) -> Path:
    """Extract audio track as WAV (16 kHz mono) to a temp file."""
    fd_path = tempfile.mktemp(suffix=".wav", prefix="kurisu_audio_")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        fd_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio extraction failed: {result.stderr[:300]}"
        )
    return Path(fd_path)


# Cache the model across calls within a session
_model_cache: dict[str, object] = {}


def _get_model(model_name: str) -> object:
    if model_name not in _model_cache:
        _check_whisper()
        import whisper
        _model_cache[model_name] = whisper.load_model(model_name)
    return _model_cache[model_name]


def transcribe_video(
    video_path: str | Path,
    model: str = "base",
    output_format: str = "txt",
    output_dir: str | Path | None = None,
    language: str | None = None,
) -> TranscribeResult:
    """Transcribe audio from a video file.

    Parameters
    ----------
    video_path : path
        Input video.
    model : str
        Whisper model size (``tiny``, ``base``, ``small``, ``medium``, ``large``).
    output_format : str
        ``'txt'`` writes plain text sidecar, ``'json'`` writes segments with timestamps.
    output_dir : path, optional
        Where to write output. Defaults to alongside the video.
    language : str, optional
        Force language code (e.g. ``'en'``). ``None`` for auto-detect.
    """
    video_path = Path(video_path)

    # Check if video has audio
    meta = probe_video(video_path)
    if not meta.has_audio:
        return TranscribeResult(
            video=str(video_path),
            output_file="",
            text="",
            segments=[],
            language=None,
            model=model,
        )

    audio_path: Path | None = None
    try:
        audio_path = _extract_audio(video_path)
        whisper_model = _get_model(model)

        options: dict = {}
        if language:
            options["language"] = language

        result = whisper_model.transcribe(str(audio_path), **options)  # type: ignore[union-attr]
    finally:
        if audio_path and audio_path.exists():
            audio_path.unlink(missing_ok=True)

    full_text = result.get("text", "").strip()  # type: ignore[union-attr]
    detected_lang = result.get("language")  # type: ignore[union-attr]

    segments = [
        Segment(
            start=round(s["start"], 3),
            end=round(s["end"], 3),
            text=s["text"].strip(),
        )
        for s in result.get("segments", [])  # type: ignore[union-attr]
    ]

    # Write output
    if output_dir:
        out_base = Path(output_dir) / video_path.stem
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    else:
        out_base = video_path.with_suffix("")

    if output_format == "json":
        out_file = out_base.with_suffix(".json")
        data = {
            "text": full_text,
            "language": detected_lang,
            "segments": [s.model_dump() for s in segments],
        }
        out_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        out_file = out_base.with_suffix(".txt")
        out_file.write_text(full_text, encoding="utf-8")

    return TranscribeResult(
        video=str(video_path),
        output_file=str(out_file),
        text=full_text,
        segments=segments,
        language=detected_lang,
        model=model,
    )


def transcribe_batch(
    video_dir: str | Path,
    model: str = "base",
    output_format: str = "txt",
    output_dir: str | Path | None = None,
    language: str | None = None,
    skip_existing: bool = True,
) -> list[TranscribeResult]:
    """Transcribe all videos in a directory."""
    video_dir = Path(video_dir)
    videos = discover_videos(video_dir)
    results: list[TranscribeResult] = []

    for i, vp in enumerate(videos):
        # Skip if output already exists
        if skip_existing:
            ext = ".json" if output_format == "json" else ".txt"
            if output_dir:
                existing = Path(output_dir) / (vp.stem + ext)
            else:
                existing = vp.with_suffix(ext)
            if existing.is_file() and existing.stat().st_size > 0:
                print(f"  [{i + 1}/{len(videos)}] {vp.name} – skipped", file=sys.stderr)
                continue

        print(f"  [{i + 1}/{len(videos)}] {vp.name}", file=sys.stderr)
        try:
            r = transcribe_video(
                vp, model=model, output_format=output_format,
                output_dir=output_dir, language=language,
            )
            results.append(r)
        except Exception as exc:
            print(f"    FAILED: {exc}", file=sys.stderr)

    return results
