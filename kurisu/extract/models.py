"""Pydantic models for reference-frame extraction."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


class ExtractionStrategy(str, Enum):
    FIRST_FRAME = "first_frame"
    BEST_FRAME = "best_frame"


class ExtractionConfig(BaseModel):
    strategy: ExtractionStrategy = ExtractionStrategy.FIRST_FRAME
    sample_count: int = 10
    overwrite: bool = False


class ExtractionResult(BaseModel):
    source: str
    output: str
    frame_number: int
    strategy: str
    sharpness: float | None = None
    source_type: str  # "video" or "image"
    success: bool = True
    error: str | None = None
    skipped: bool = False


class ExtractionReport(BaseModel):
    results: list[ExtractionResult]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def succeeded(self) -> int:
        return sum(1 for r in self.results if r.success and not r.skipped)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r.success)

    @property
    def skipped(self) -> int:
        return sum(1 for r in self.results if r.skipped)
