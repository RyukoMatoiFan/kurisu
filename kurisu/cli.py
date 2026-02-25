"""CLI entry point with argparse subcommands."""

from __future__ import annotations

import argparse
import json
import sys


def _output_json(data: dict | list, args: argparse.Namespace) -> None:
    """Write JSON to file or stdout, respecting ``--pretty``."""
    indent = 2 if getattr(args, "pretty", False) else None
    text = json.dumps(data, indent=indent, default=str)

    output_path = getattr(args, "output", None)
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Written to {output_path}", file=sys.stderr)
    else:
        print(text)


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def _cmd_triage(args: argparse.Namespace) -> None:
    from kurisu.triage.matcher import triage

    report = triage(
        ref_images=args.ref,
        videos_dir=args.videos,
        threshold=args.threshold,
        frames_per_video=args.frames,
    )
    _output_json(report.model_dump(), args)


def _cmd_scenes(args: argparse.Namespace) -> None:
    from kurisu.scene.detector import detect_scenes_for_path

    results = detect_scenes_for_path(
        args.input,
        threshold=args.threshold,
    )
    data = [r.model_dump() for r in results]
    _output_json(data, args)


def _cmd_normalize(args: argparse.Namespace) -> None:
    from kurisu.normalize.encoder import normalize_batch

    results = normalize_batch(
        input_dir=args.input,
        output_dir=args.output,
        fps=args.fps,
        resolution=args.resolution,
        frame_align=args.frame_align,
    )
    data = [r.model_dump() for r in results]
    _output_json(data, args)


def _cmd_validate(args: argparse.Namespace) -> None:
    from kurisu.validate.checker import validate_dataset
    from kurisu.validate.report import format_report

    report = validate_dataset(
        dataset_dir=args.input,
        check_captions=args.check_captions,
        check_refs=args.check_refs,
    )
    text = format_report(report, fmt="json", pretty=getattr(args, "pretty", False))

    output_path = getattr(args, "output", None)
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Written to {output_path}", file=sys.stderr)
    else:
        print(text)


def _cmd_sheets(args: argparse.Namespace) -> None:
    from kurisu.sheets.generator import generate_sheet, generate_sheets_batch
    from pathlib import Path

    input_path = Path(args.input)
    if input_path.is_file():
        out = Path(args.output) if args.output else input_path.with_suffix(".jpg").parent / (input_path.stem + "_sheet.jpg")
        r = generate_sheet(
            input_path, out,
            num_frames=args.frames, cols=args.cols,
            thumb_width=args.thumb_width,
        )
        _output_json(r.model_dump(), args)
    else:
        out_dir = args.output or str(input_path / "_sheets")
        results = generate_sheets_batch(
            input_path, out_dir,
            num_frames=args.frames, cols=args.cols,
            thumb_width=args.thumb_width,
        )
        _output_json([r.model_dump() for r in results], args)


def _cmd_profile(args: argparse.Namespace) -> None:
    from kurisu.profile.analyzer import profile_dataset

    profile = profile_dataset(args.input)
    _output_json(profile.model_dump(), args)


def _cmd_caption(args: argparse.Namespace) -> None:
    from kurisu.caption.generator import caption_batch

    results = caption_batch(
        video_dir=args.input,
        model=args.model,
        endpoint=args.endpoint,
        prompt=args.prompt,
        api_key=args.api_key,
        backend=args.backend,
        output_dir=args.output_dir,
        skip_existing=not args.overwrite,
    )
    _output_json([r.model_dump() for r in results], args)


def _cmd_crop(args: argparse.Namespace) -> None:
    from kurisu.crop.cropper import crop_batch

    results = crop_batch(
        input_dir=args.input,
        output_dir=args.output,
        strategy=args.strategy,
        aspect=args.aspect,
        resolution=args.resolution,
    )
    _output_json([r.model_dump() for r in results], args)


def _cmd_transcribe(args: argparse.Namespace) -> None:
    from kurisu.transcribe.whisper import transcribe_batch

    results = transcribe_batch(
        video_dir=args.input,
        model=args.model,
        output_format=args.format,
        output_dir=args.output_dir,
        language=args.language,
        skip_existing=not args.overwrite,
    )
    _output_json([r.model_dump() for r in results], args)


def _cmd_split(args: argparse.Namespace) -> None:
    from kurisu.split.splitter import split_dataset

    result = split_dataset(
        dataset_dir=args.input,
        output_dir=args.output,
        ratio=args.ratio,
        seed=args.seed,
        use_symlinks=args.symlinks,
    )
    _output_json(result.model_dump(), args)


def _cmd_merge(args: argparse.Namespace) -> None:
    from kurisu.split.splitter import merge_datasets

    result = merge_datasets(
        source_dirs=args.inputs,
        output_dir=args.output,
        use_symlinks=args.symlinks,
        deduplicate=not args.allow_duplicates,
    )
    _output_json(result.model_dump(), args)


def _cmd_watermark(args: argparse.Namespace) -> None:
    from kurisu.watermark.detector import detect_watermarks_batch

    results = detect_watermarks_batch(
        video_dir=args.input,
        threshold=args.threshold,
        num_frames=args.frames,
        use_clip=not args.no_clip,
    )
    _output_json([r.model_dump() for r in results], args)


def _cmd_extract(args: argparse.Namespace) -> None:
    from kurisu.extract.extractor import extract_directory
    from kurisu.extract.models import ExtractionConfig, ExtractionStrategy

    config = ExtractionConfig(
        strategy=ExtractionStrategy(args.strategy),
        sample_count=args.samples,
        overwrite=args.overwrite,
    )
    report = extract_directory(
        source_dir=args.input,
        output_dir=args.output,
        config=config,
    )
    _output_json(report.model_dump(), args)


def _cmd_score(args: argparse.Namespace) -> None:
    from kurisu.caption.scoring import (
        ScoringConfig,
        format_score_report,
        score_directory,
    )

    config = ScoringConfig(
        min_good_length=args.min_length,
        max_good_length=args.max_length,
    )
    scores = score_directory(args.input, config=config)

    if getattr(args, "output", None) or getattr(args, "pretty", False):
        from dataclasses import asdict
        _output_json([asdict(s) for s in scores], args)
    else:
        print(format_score_report(scores))


def _cmd_scan(args: argparse.Namespace) -> None:
    from kurisu.scan.scanner import format_scan_report, scan_directory

    report = scan_directory(
        directory=args.input,
        target_fps=args.target_fps,
        target_height=args.target_height,
    )

    if getattr(args, "output", None) or getattr(args, "pretty", False):
        _output_json(report.model_dump(), args)
    else:
        print(format_scan_report(report))


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kurisu",
        description="Video dataset toolkit – triage, scene detection, normalization, validation, and more",
    )
    sub = parser.add_subparsers(dest="command")

    # -- triage --------------------------------------------------------
    p = sub.add_parser("triage", help="Find reference image across videos")
    p.add_argument("--ref", required=True, nargs="+", help="Reference image(s)")
    p.add_argument("--videos", required=True, help="Videos directory")
    p.add_argument("--threshold", type=float, default=0.70)
    p.add_argument("--frames", type=int, default=5)
    p.add_argument("--output", help="Output JSON file (default: stdout)")
    p.add_argument("--pretty", action="store_true")

    # -- scenes --------------------------------------------------------
    p = sub.add_parser("scenes", help="Detect scene boundaries")
    p.add_argument("input", help="Video file or directory")
    p.add_argument("--threshold", type=float, default=27.0)
    p.add_argument("--output", help="Output JSON file")
    p.add_argument("--pretty", action="store_true")

    # -- normalize -----------------------------------------------------
    p = sub.add_parser("normalize", help="Re-encode videos to training specs")
    p.add_argument("input", help="Input directory")
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--resolution", type=int, default=720)
    p.add_argument("--frame-align", default="4n1")
    p.add_argument("--pretty", action="store_true")

    # -- validate ------------------------------------------------------
    p = sub.add_parser("validate", help="Validate dataset completeness")
    p.add_argument("input", help="Dataset directory")
    p.add_argument("--check-captions", action="store_true")
    p.add_argument("--check-refs", action="store_true")
    p.add_argument("--output", help="Output JSON file")
    p.add_argument("--pretty", action="store_true")

    # -- sheets --------------------------------------------------------
    p = sub.add_parser("sheets", help="Generate contact sheet thumbnails")
    p.add_argument("input", help="Video file or directory")
    p.add_argument("--output", help="Output file (single) or directory (batch)")
    p.add_argument("--frames", type=int, default=16, help="Frames per sheet")
    p.add_argument("--cols", type=int, default=4, help="Grid columns")
    p.add_argument("--thumb-width", type=int, default=320, help="Thumbnail width in pixels")
    p.add_argument("--pretty", action="store_true")

    # -- profile -------------------------------------------------------
    p = sub.add_parser("profile", help="Dataset statistics and profiling")
    p.add_argument("input", help="Dataset directory")
    p.add_argument("--output", help="Output JSON file")
    p.add_argument("--pretty", action="store_true")

    # -- caption -------------------------------------------------------
    p = sub.add_parser("caption", help="Generate captions via vision LLM")
    p.add_argument("input", help="Videos directory")
    p.add_argument("--model", default="llava", help="Vision model name")
    p.add_argument("--endpoint", default="http://localhost:11434", help="LLM API endpoint")
    p.add_argument("--prompt", default=None, help="Custom prompt (default: built-in)")
    p.add_argument("--api-key", default=None, help="API key (for OpenAI-compatible backends)")
    p.add_argument("--backend", default="ollama", choices=["ollama", "openai"], help="LLM backend")
    p.add_argument("--output-dir", default=None, help="Output directory for captions")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing captions")
    p.add_argument("--output", help="Output JSON file")
    p.add_argument("--pretty", action="store_true")

    # -- crop ----------------------------------------------------------
    p = sub.add_parser("crop", help="Smart crop videos to aspect ratio")
    p.add_argument("input", help="Input directory")
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--strategy", default="center", choices=["center", "face", "saliency"])
    p.add_argument("--aspect", default="16:9", help="Target aspect ratio (e.g. 16:9, 1:1)")
    p.add_argument("--resolution", type=int, default=None, help="Scale to height after crop")
    p.add_argument("--pretty", action="store_true")

    # -- transcribe ----------------------------------------------------
    p = sub.add_parser("transcribe", help="Transcribe audio via Whisper")
    p.add_argument("input", help="Videos directory")
    p.add_argument("--model", default="base", help="Whisper model size")
    p.add_argument("--format", default="txt", choices=["txt", "json"], help="Output format")
    p.add_argument("--output-dir", default=None, help="Output directory")
    p.add_argument("--language", default=None, help="Force language code (e.g. en)")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing transcripts")
    p.add_argument("--output", help="Output JSON results file")
    p.add_argument("--pretty", action="store_true")

    # -- split ---------------------------------------------------------
    p = sub.add_parser("split", help="Split dataset into train/val")
    p.add_argument("input", help="Dataset directory")
    p.add_argument("--output", required=True, help="Output directory (will contain train/ and val/)")
    p.add_argument("--ratio", type=float, default=0.9, help="Train fraction (default: 0.9)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--symlinks", action="store_true", help="Use symlinks instead of copying")
    p.add_argument("--pretty", action="store_true")

    # -- merge ---------------------------------------------------------
    p = sub.add_parser("merge", help="Merge multiple dataset directories")
    p.add_argument("inputs", nargs="+", help="Source directories")
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--symlinks", action="store_true", help="Use symlinks instead of copying")
    p.add_argument("--allow-duplicates", action="store_true", help="Don't skip duplicate filenames")
    p.add_argument("--pretty", action="store_true")

    # -- watermark -----------------------------------------------------
    p = sub.add_parser("watermark", help="Detect watermarks in videos")
    p.add_argument("input", help="Videos directory")
    p.add_argument("--threshold", type=float, default=0.25, help="CLIP similarity threshold")
    p.add_argument("--frames", type=int, default=3, help="Frames to sample per video")
    p.add_argument("--no-clip", action="store_true", help="Skip CLIP analysis (corner-only)")
    p.add_argument("--output", help="Output JSON file")
    p.add_argument("--pretty", action="store_true")

    # -- extract -------------------------------------------------------
    p = sub.add_parser("extract", help="Extract reference frames from videos")
    p.add_argument("input", help="Input directory")
    p.add_argument("--output", required=True, help="Output directory")
    p.add_argument("--strategy", default="first_frame", choices=["first_frame", "best_frame"])
    p.add_argument("--samples", type=int, default=10, help="Frames to sample (best_frame)")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    p.add_argument("--pretty", action="store_true")

    # -- score ---------------------------------------------------------
    p = sub.add_parser("score", help="Score caption quality")
    p.add_argument("input", help="Captions directory")
    p.add_argument("--min-length", type=int, default=80, help="Min good caption length")
    p.add_argument("--max-length", type=int, default=350, help="Max good caption length")
    p.add_argument("--output", help="Output JSON file")
    p.add_argument("--pretty", action="store_true")

    # -- scan ----------------------------------------------------------
    p = sub.add_parser("scan", help="Video health-check scan")
    p.add_argument("input", help="Videos directory")
    p.add_argument("--target-fps", type=int, default=16, help="Expected FPS")
    p.add_argument("--target-height", type=int, default=720, help="Expected height")
    p.add_argument("--output", help="Output JSON file")
    p.add_argument("--pretty", action="store_true")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        from kurisu.tui import main_menu
        main_menu()
        return

    handlers = {
        "triage": _cmd_triage,
        "scenes": _cmd_scenes,
        "normalize": _cmd_normalize,
        "validate": _cmd_validate,
        "sheets": _cmd_sheets,
        "profile": _cmd_profile,
        "caption": _cmd_caption,
        "crop": _cmd_crop,
        "transcribe": _cmd_transcribe,
        "split": _cmd_split,
        "merge": _cmd_merge,
        "watermark": _cmd_watermark,
        "extract": _cmd_extract,
        "score": _cmd_score,
        "scan": _cmd_scan,
    }
    handlers[args.command](args)
