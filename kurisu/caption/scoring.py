"""Heuristic quality scoring for video captions — pure Python, zero new deps."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Keyword sets
# ---------------------------------------------------------------------------

TEMPORAL_KEYWORDS: set[str] = {
    # Motion verbs
    "moves", "walks", "runs", "jumps", "turns", "spins", "falls", "rises",
    "slides", "drifts", "swings", "tilts", "zooms", "pans", "rotates",
    "shifts", "flies", "floats", "flows", "rolls",
    # Camera terms
    "camera", "tracking", "dolly", "handheld", "steadicam", "crane",
    "close-up", "wide shot", "medium shot",
    # Temporal words
    "then", "before", "after", "while", "during", "slowly", "quickly",
    "gradually", "suddenly", "begins", "ends", "continues", "starts",
    "transitions", "throughout",
}

VAGUE_PHRASES: list[str] = [
    "the image shows",
    "this image shows",
    "the image depicts",
    "we can see",
    "in the image",
    "in the photo",
    "the video shows",
    "this video shows",
    "a photo of",
    "a picture of",
    "it appears to be",
    "appears to show",
    "seems to be",
    "it looks like",
    "this appears to be",
    "there is a",
    "there are",
]

SPECIFIC_KEYWORDS: set[str] = {
    # Spatial
    "foreground", "background", "left", "right", "center", "top", "bottom",
    "above", "below", "beside", "between", "behind",
    # Lighting
    "lighting", "shadow", "sunlight", "backlit", "overexposed", "underexposed",
    "ambient", "harsh", "soft light", "golden hour", "silhouette",
    # Color
    "red", "blue", "green", "yellow", "orange", "purple", "white", "black",
    "grey", "gray", "vibrant", "muted", "saturated", "warm", "cool",
    # Composition
    "bokeh", "depth of field", "blurred", "sharp", "focused",
    "composition", "framing", "symmetry", "texture", "pattern",
}

# ---------------------------------------------------------------------------
# Config & models
# ---------------------------------------------------------------------------


@dataclass
class ScoringConfig:
    """Thresholds and weights for caption quality scoring."""

    min_good_length: int = 80
    max_good_length: int = 350
    min_acceptable_length: int = 40
    max_acceptable_length: int = 500
    weight_length: float = 0.30
    weight_temporal: float = 0.25
    weight_specificity: float = 0.25
    weight_repetition: float = 0.20


@dataclass
class CaptionScore:
    """Quality assessment for a single caption."""

    file: str
    length_score: float
    temporal_score: float
    specificity_score: float
    repetition_score: float
    overall: float
    issues: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Scoring logic
# ---------------------------------------------------------------------------

def _score_length(text: str, cfg: ScoringConfig) -> tuple[float, list[str]]:
    n = len(text)
    issues: list[str] = []
    if n == 0:
        return 0.0, ["empty caption"]
    if n < cfg.min_acceptable_length:
        issues.append(f"very short ({n} chars)")
        return 0.2, issues
    if n < cfg.min_good_length:
        issues.append(f"short ({n} chars)")
        return 0.6, issues
    if n <= cfg.max_good_length:
        return 1.0, issues
    if n <= cfg.max_acceptable_length:
        issues.append(f"long ({n} chars)")
        return 0.7, issues
    issues.append(f"very long ({n} chars)")
    return 0.3, issues


def _score_temporal(text: str) -> tuple[float, list[str]]:
    lower = text.lower()
    words = set(re.findall(r"[a-z][\w'-]*", lower))
    hits = words & TEMPORAL_KEYWORDS
    if len(hits) >= 3:
        return 1.0, []
    if len(hits) >= 1:
        return 0.6, ["few temporal/motion words"]
    return 0.2, ["no temporal or motion language"]


def _score_specificity(text: str) -> tuple[float, list[str]]:
    lower = text.lower()
    issues: list[str] = []

    # Penalise vague VLM filler
    vague_count = sum(1 for p in VAGUE_PHRASES if p in lower)
    if vague_count >= 2:
        issues.append(f"{vague_count} vague/filler phrases")

    words = set(re.findall(r"[a-z][\w'-]*", lower))
    specific_hits = words & SPECIFIC_KEYWORDS
    # Also check multi-word specific terms
    for term in SPECIFIC_KEYWORDS:
        if " " in term and term in lower:
            specific_hits.add(term)

    if len(specific_hits) >= 4:
        score = 1.0
    elif len(specific_hits) >= 2:
        score = 0.7
    elif len(specific_hits) >= 1:
        score = 0.4
    else:
        score = 0.1
        issues.append("lacks specific descriptors")

    # Penalise vagueness
    penalty = min(vague_count * 0.15, 0.4)
    score = max(0.0, score - penalty)
    return score, issues


def _score_repetition(text: str) -> tuple[float, list[str]]:
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    if len(sentences) <= 1:
        return 1.0, []

    lower_sentences = [s.lower() for s in sentences]
    unique = set(lower_sentences)
    ratio = len(unique) / len(lower_sentences)

    if ratio >= 0.95:
        return 1.0, []
    if ratio >= 0.7:
        dupes = len(lower_sentences) - len(unique)
        return 0.6, [f"{dupes} repeated sentence(s)"]
    dupes = len(lower_sentences) - len(unique)
    return 0.2, [f"{dupes} repeated sentence(s) — high repetition"]


def score_caption(text: str, config: ScoringConfig | None = None, file: str = "") -> CaptionScore:
    """Score a single caption and return a :class:`CaptionScore`."""
    cfg = config or ScoringConfig()

    length_score, length_issues = _score_length(text, cfg)
    temporal_score, temporal_issues = _score_temporal(text)
    specificity_score, specificity_issues = _score_specificity(text)
    repetition_score, repetition_issues = _score_repetition(text)

    overall = (
        cfg.weight_length * length_score
        + cfg.weight_temporal * temporal_score
        + cfg.weight_specificity * specificity_score
        + cfg.weight_repetition * repetition_score
    )

    issues = length_issues + temporal_issues + specificity_issues + repetition_issues

    return CaptionScore(
        file=file,
        length_score=round(length_score, 2),
        temporal_score=round(temporal_score, 2),
        specificity_score=round(specificity_score, 2),
        repetition_score=round(repetition_score, 2),
        overall=round(overall, 2),
        issues=issues,
    )


def score_directory(
    directory: str | Path,
    config: ScoringConfig | None = None,
) -> list[CaptionScore]:
    """Score every ``.txt`` caption in *directory*, returned worst-first."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a directory: {directory}")

    txt_files = sorted(directory.rglob("*.txt"))
    if not txt_files:
        print("  No .txt caption files found.", file=sys.stderr)
        return []

    scores: list[CaptionScore] = []
    for i, fp in enumerate(txt_files):
        print(f"  [{i + 1}/{len(txt_files)}] {fp.name}", file=sys.stderr)
        text = fp.read_text(encoding="utf-8", errors="replace").strip()
        cs = score_caption(text, config=config, file=str(fp))
        scores.append(cs)

    scores.sort(key=lambda s: s.overall)
    return scores


def format_score_report(scores: list[CaptionScore]) -> str:
    """Human-readable report string."""
    if not scores:
        return "No captions to score."

    lines: list[str] = []
    lines.append(f"Caption Quality Report  ({len(scores)} files)")
    lines.append("=" * 60)

    avg_overall = sum(s.overall for s in scores) / len(scores)
    good = sum(1 for s in scores if s.overall >= 0.7)
    fair = sum(1 for s in scores if 0.4 <= s.overall < 0.7)
    poor = sum(1 for s in scores if s.overall < 0.4)

    lines.append(f"  Average score : {avg_overall:.2f}")
    lines.append(f"  Good (>=0.7)  : {good}")
    lines.append(f"  Fair          : {fair}")
    lines.append(f"  Poor (<0.4)   : {poor}")
    lines.append("")

    # Show worst 20 or all if <=20
    show = scores[:20] if len(scores) > 20 else scores
    lines.append(f"{'File':<40s} {'Score':>5s}  Issues")
    lines.append("-" * 60)
    for s in show:
        name = Path(s.file).name
        if len(name) > 38:
            name = name[:35] + "..."
        issue_str = "; ".join(s.issues) if s.issues else "-"
        lines.append(f"  {name:<38s} {s.overall:>5.2f}  {issue_str}")

    if len(scores) > 20:
        lines.append(f"  ... and {len(scores) - 20} more")

    return "\n".join(lines)
