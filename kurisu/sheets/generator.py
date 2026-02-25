"""Contact sheet generation – grid thumbnails from video frames."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kurisu.common.ffmpeg import extract_frames, probe_video
from kurisu.common.video import discover_videos
from kurisu.triage.sampler import cleanup_frames


class SheetResult(BaseModel):
    """Result of generating a contact sheet for one video."""

    video: str
    output: str
    frames_used: int
    cols: int
    rows: int
    thumb_width: int
    thumb_height: int


def _generate_sheet(
    frames: list[Path],
    output_path: Path,
    cols: int = 4,
    thumb_width: int = 320,
    header: str | None = None,
) -> tuple[int, int, int, int]:
    """Lay out frame images in a grid and save.

    Returns ``(cols, rows, thumb_width, thumb_height)``.
    """
    from PIL import Image, ImageDraw, ImageFont

    if not frames:
        raise ValueError("No frames to build contact sheet from")

    rows = math.ceil(len(frames) / cols)

    # Load first frame to get aspect ratio
    sample = Image.open(frames[0])
    aspect = sample.width / sample.height
    thumb_height = int(thumb_width / aspect)

    header_height = 30 if header else 0
    sheet_w = cols * thumb_width
    sheet_h = rows * thumb_height + header_height

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(24, 24, 24))
    draw = ImageDraw.Draw(sheet)

    # Header
    if header:
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except OSError:
            font = ImageFont.load_default()
        draw.text((8, 6), header, fill=(200, 200, 200), font=font)

    # Lay out thumbnails
    for idx, frame_path in enumerate(frames):
        row = idx // cols
        col = idx % cols
        x = col * thumb_width
        y = row * thumb_height + header_height

        try:
            img = Image.open(frame_path).convert("RGB")
            img = img.resize((thumb_width, thumb_height), Image.LANCZOS)
            sheet.paste(img, (x, y))
        except Exception:
            # Draw placeholder for broken frames
            draw.rectangle([x, y, x + thumb_width, y + thumb_height], fill=(40, 40, 40))

        # Frame index label
        label = str(idx)
        draw.text((x + 4, y + 2), label, fill=(255, 255, 100))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(output_path), quality=90)
    return cols, rows, thumb_width, thumb_height


def generate_sheet(
    video_path: str | Path,
    output_path: str | Path,
    num_frames: int = 16,
    cols: int = 4,
    thumb_width: int = 320,
    show_header: bool = True,
) -> SheetResult:
    """Generate a contact sheet for a single video."""
    video_path = Path(video_path)
    output_path = Path(output_path)

    frames: list[Path] = []
    try:
        frames = extract_frames(video_path, count=num_frames)
        header = video_path.name if show_header else None
        c, r, tw, th = _generate_sheet(
            frames, output_path, cols=cols,
            thumb_width=thumb_width, header=header,
        )
        return SheetResult(
            video=str(video_path),
            output=str(output_path),
            frames_used=len(frames),
            cols=c, rows=r,
            thumb_width=tw, thumb_height=th,
        )
    finally:
        cleanup_frames(frames)


def generate_sheets_batch(
    video_dir: str | Path,
    output_dir: str | Path,
    num_frames: int = 16,
    cols: int = 4,
    thumb_width: int = 320,
) -> list[SheetResult]:
    """Generate contact sheets for every video in a directory."""
    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = discover_videos(video_dir)
    results: list[SheetResult] = []

    for i, vp in enumerate(videos):
        print(f"  [{i + 1}/{len(videos)}] {vp.name}", file=sys.stderr)
        out = output_dir / (vp.stem + "_sheet.jpg")
        try:
            r = generate_sheet(
                vp, out,
                num_frames=num_frames, cols=cols,
                thumb_width=thumb_width,
            )
            results.append(r)
        except Exception as exc:
            print(f"    FAILED: {exc}", file=sys.stderr)

    return results
