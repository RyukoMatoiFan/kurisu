"""Interactive terminal menu for Kurisu — zero dependencies."""

from __future__ import annotations

import os
import sys
from pathlib import Path

BANNER = r"""
=== KURISU === Video Dataset Toolkit
"""

MENU_ITEMS = [
    ("1",  "Triage",     "Find reference image across videos"),
    ("2",  "Scenes",     "Detect scene boundaries"),
    ("3",  "Normalize",  "Re-encode to training specs"),
    ("4",  "Validate",   "Check dataset completeness"),
    ("5",  "Sheets",     "Generate contact sheet thumbnails"),
    ("6",  "Profile",    "Dataset statistics"),
    ("7",  "Caption",    "Generate captions via LLM"),
    ("8",  "Crop",       "Smart crop videos"),
    ("9",  "Transcribe", "Whisper audio transcription"),
    ("10", "Split",      "Train/val split"),
    ("11", "Merge",      "Merge datasets"),
    ("12", "Watermark",  "Detect watermarks"),
    ("13", "Extract",    "Extract reference frames"),
    ("14", "Score",      "Score caption quality"),
    ("15", "Scan",       "Video health-check scan"),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clear() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def pause() -> None:
    input("\n  Press Enter to return to menu...")


def ask(prompt: str, default: str | None = None) -> str:
    """Prompt with optional default shown in brackets."""
    suffix = f" [{default}]" if default else ""
    while True:
        val = input(f"  {prompt}{suffix}: ").strip()
        if val:
            return val
        if default is not None:
            return default
        print("    (required)")


def ask_bool(prompt: str, default: bool = False) -> bool:
    hint = "Y/n" if default else "y/N"
    val = input(f"  {prompt} [{hint}]: ").strip().lower()
    if not val:
        return default
    return val in ("y", "yes")


def ask_path(prompt: str, must_exist: bool = True) -> str:
    while True:
        val = ask(prompt)
        if not must_exist or Path(val).exists():
            return val
        print(f"    Path not found: {val}")


def ask_int(prompt: str, default: int) -> int:
    while True:
        val = ask(prompt, str(default))
        try:
            return int(val)
        except ValueError:
            print("    Enter an integer.")


def ask_float(prompt: str, default: float) -> float:
    while True:
        val = ask(prompt, str(default))
        try:
            return float(val)
        except ValueError:
            print("    Enter a number.")


# ---------------------------------------------------------------------------
# Per-module prompt flows
# ---------------------------------------------------------------------------

def _run_triage() -> None:
    from kurisu.triage.matcher import triage
    refs = ask("Reference image(s), comma-separated")
    ref_list = [r.strip() for r in refs.split(",")]
    for r in ref_list:
        if not Path(r).exists():
            print(f"    Warning: {r} not found")
    videos = ask_path("Videos directory")
    threshold = ask_float("Threshold", 0.70)
    frames = ask_int("Frames per video", 5)

    print()
    report = triage(ref_images=ref_list, videos_dir=videos,
                    threshold=threshold, frames_per_video=frames)
    import json
    print(json.dumps(report.model_dump(), indent=2, default=str))


def _run_scenes() -> None:
    from kurisu.scene.detector import detect_scenes_for_path
    input_path = ask_path("Video file or directory")
    threshold = ask_float("Threshold", 27.0)

    print()
    results = detect_scenes_for_path(input_path, threshold=threshold)
    import json
    print(json.dumps([r.model_dump() for r in results], indent=2, default=str))


def _run_normalize() -> None:
    from kurisu.normalize.encoder import normalize_batch
    input_dir = ask_path("Input directory")
    output_dir = ask("Output directory")
    fps = ask_int("FPS", 16)
    resolution = ask_int("Resolution (height)", 720)
    frame_align = ask("Frame alignment", "4n1")

    print()
    results = normalize_batch(input_dir=input_dir, output_dir=output_dir,
                              fps=fps, resolution=resolution, frame_align=frame_align)
    import json
    print(json.dumps([r.model_dump() for r in results], indent=2, default=str))


def _run_validate() -> None:
    from kurisu.validate.checker import validate_dataset
    from kurisu.validate.report import format_report
    input_dir = ask_path("Dataset directory")
    check_captions = ask_bool("Check captions?", False)
    check_refs = ask_bool("Check refs?", False)

    print()
    report = validate_dataset(dataset_dir=input_dir,
                              check_captions=check_captions, check_refs=check_refs)
    print(format_report(report, fmt="json", pretty=True))


def _run_sheets() -> None:
    from kurisu.sheets.generator import generate_sheet, generate_sheets_batch
    input_path = ask_path("Video file or directory")
    output = ask("Output file/directory (Enter = auto)", "") or None
    frames = ask_int("Frames per sheet", 16)
    cols = ask_int("Columns", 4)

    print()
    p = Path(input_path)
    import json
    if p.is_file():
        out = Path(output) if output else p.with_suffix(".jpg").parent / (p.stem + "_sheet.jpg")
        r = generate_sheet(p, out, num_frames=frames, cols=cols)
        print(json.dumps(r.model_dump(), indent=2, default=str))
    else:
        out_dir = output or str(p / "_sheets")
        results = generate_sheets_batch(p, out_dir, num_frames=frames, cols=cols)
        print(json.dumps([r.model_dump() for r in results], indent=2, default=str))


def _run_profile() -> None:
    from kurisu.profile.analyzer import profile_dataset
    input_dir = ask_path("Dataset directory")

    print()
    profile = profile_dataset(input_dir)
    import json
    print(json.dumps(profile.model_dump(), indent=2, default=str))


def _run_caption() -> None:
    from kurisu.caption.generator import caption_batch
    input_dir = ask_path("Videos directory")
    model = ask("Model", "llava")
    endpoint = ask("Endpoint", "localhost:11434")
    backend = ask("Backend (ollama/openai)", "ollama")

    print()
    results = caption_batch(video_dir=input_dir, model=model,
                            endpoint=endpoint, backend=backend)
    import json
    print(json.dumps([r.model_dump() for r in results], indent=2, default=str))


def _run_crop() -> None:
    from kurisu.crop.cropper import crop_batch
    input_dir = ask_path("Input directory")
    output_dir = ask("Output directory")
    strategy = ask("Strategy (center/face/saliency)", "center")
    aspect = ask("Aspect ratio", "16:9")

    print()
    results = crop_batch(input_dir=input_dir, output_dir=output_dir,
                         strategy=strategy, aspect=aspect)
    import json
    print(json.dumps([r.model_dump() for r in results], indent=2, default=str))


def _run_transcribe() -> None:
    from kurisu.transcribe.whisper import transcribe_batch
    input_dir = ask_path("Videos directory")
    model = ask("Whisper model", "base")
    fmt = ask("Format (txt/json)", "txt")
    language = ask("Language (Enter = auto)", "") or None

    print()
    results = transcribe_batch(video_dir=input_dir, model=model,
                               output_format=fmt, language=language)
    import json
    print(json.dumps([r.model_dump() for r in results], indent=2, default=str))


def _run_split() -> None:
    from kurisu.split.splitter import split_dataset
    input_dir = ask_path("Dataset directory")
    output_dir = ask("Output directory")
    ratio = ask_float("Train ratio", 0.9)
    seed = ask_int("Seed", 42)

    print()
    result = split_dataset(dataset_dir=input_dir, output_dir=output_dir,
                           ratio=ratio, seed=seed)
    import json
    print(json.dumps(result.model_dump(), indent=2, default=str))


def _run_merge() -> None:
    from kurisu.split.splitter import merge_datasets
    inputs = ask("Input directories, comma-separated")
    dirs = [d.strip() for d in inputs.split(",")]
    for d in dirs:
        if not Path(d).exists():
            print(f"    Warning: {d} not found")
    output_dir = ask("Output directory")
    allow_dupes = ask_bool("Allow duplicates?", False)

    print()
    result = merge_datasets(source_dirs=dirs, output_dir=output_dir,
                            deduplicate=not allow_dupes)
    import json
    print(json.dumps(result.model_dump(), indent=2, default=str))


def _run_watermark() -> None:
    from kurisu.watermark.detector import detect_watermarks_batch
    input_dir = ask_path("Videos directory")
    threshold = ask_float("Threshold", 0.25)
    frames = ask_int("Frames to sample", 3)
    use_clip = ask_bool("Use CLIP?", True)

    print()
    results = detect_watermarks_batch(video_dir=input_dir, threshold=threshold,
                                      num_frames=frames, use_clip=use_clip)
    import json
    print(json.dumps([r.model_dump() for r in results], indent=2, default=str))


def _run_extract() -> None:
    from kurisu.extract.extractor import extract_directory
    from kurisu.extract.models import ExtractionConfig, ExtractionStrategy
    input_dir = ask_path("Input directory")
    output_dir = ask("Output directory")
    strategy = ask("Strategy (first_frame/best_frame)", "first_frame")
    samples = ask_int("Sample count (for best_frame)", 10)

    config = ExtractionConfig(
        strategy=ExtractionStrategy(strategy),
        sample_count=samples,
    )
    print()
    report = extract_directory(source_dir=input_dir, output_dir=output_dir, config=config)
    import json
    print(json.dumps(report.model_dump(), indent=2, default=str))


def _run_score() -> None:
    from kurisu.caption.scoring import format_score_report, score_directory
    input_dir = ask_path("Captions directory")

    print()
    scores = score_directory(input_dir)
    print(format_score_report(scores))


def _run_scan() -> None:
    from kurisu.scan.scanner import format_scan_report, scan_directory
    input_dir = ask_path("Videos directory")
    target_fps = ask_int("Target FPS", 16)
    target_height = ask_int("Target height", 720)

    print()
    report = scan_directory(input_dir, target_fps=target_fps, target_height=target_height)
    print(format_scan_report(report))


# ---------------------------------------------------------------------------
# Menu dispatch
# ---------------------------------------------------------------------------

_DISPATCH = {
    "1":  _run_triage,
    "2":  _run_scenes,
    "3":  _run_normalize,
    "4":  _run_validate,
    "5":  _run_sheets,
    "6":  _run_profile,
    "7":  _run_caption,
    "8":  _run_crop,
    "9":  _run_transcribe,
    "10": _run_split,
    "11": _run_merge,
    "12": _run_watermark,
    "13": _run_extract,
    "14": _run_score,
    "15": _run_scan,
}


def main_menu() -> None:
    """Show the interactive menu in a loop."""
    while True:
        clear()
        print(BANNER)
        for key, name, desc in MENU_ITEMS:
            print(f"  [{key:>2}]  {name:<12s}  {desc}")
        print(f"  [ q]  Quit")
        print()

        choice = input("  Select [1-15]: ").strip().lower()
        if choice in ("q", "quit", "exit"):
            break
        if choice not in _DISPATCH:
            print("  Invalid selection.")
            pause()
            continue

        print()
        try:
            _DISPATCH[choice]()
        except KeyboardInterrupt:
            print("\n  Interrupted.")
        except Exception as exc:
            print(f"\n  Error: {exc}")

        pause()
