"""Scene-cut detection using PySceneDetect."""

from __future__ import annotations

import sys
from pathlib import Path

from pydantic import BaseModel

from kurisu.common.video import discover_videos


class SceneBoundary(BaseModel):
    """One detected scene segment."""

    index: int
    start_time: float
    end_time: float
    start_frame: int
    end_frame: int


class SceneResult(BaseModel):
    """Scene detection result for a single video."""

    video: str
    scenes: list[SceneBoundary]


def _check_scenedetect() -> None:
    try:
        import scenedetect as _sd  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "scenedetect not installed. "
            "Run:  pip install scenedetect[opencv]"
        ) from exc


def detect_scenes(
    video_path: str | Path,
    threshold: float = 27.0,
    min_scene_length: float = 0.5,
) -> list[SceneBoundary]:
    """Detect scene boundaries in a single video file.

    Uses ``scenedetect.ContentDetector`` with the given *threshold*.
    Returns a list of :class:`SceneBoundary` objects representing
    each detected scene segment (start/end pairs).
    """
    _check_scenedetect()
    from scenedetect import ContentDetector, SceneManager, open_video

    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(
        ContentDetector(
            threshold=threshold,
            min_scene_len=int(min_scene_length * video.frame_rate),
        )
    )
    scene_manager.detect_scenes(video)
    scene_list = scene_manager.get_scene_list()

    boundaries: list[SceneBoundary] = []
    for i, (start, end) in enumerate(scene_list):
        boundaries.append(
            SceneBoundary(
                index=i,
                start_time=round(start.get_seconds(), 3),
                end_time=round(end.get_seconds(), 3),
                start_frame=start.get_frames(),
                end_frame=end.get_frames(),
            )
        )
    return boundaries


def detect_scenes_batch(
    video_dir: str | Path,
    threshold: float = 27.0,
) -> dict[str, list[SceneBoundary]]:
    """Detect scenes for every video in *video_dir*."""
    videos = discover_videos(video_dir)
    results: dict[str, list[SceneBoundary]] = {}
    for i, vp in enumerate(videos):
        print(
            f"  [{i + 1}/{len(videos)}] {vp.name}",
            file=sys.stderr,
        )
        results[str(vp)] = detect_scenes(vp, threshold=threshold)
    return results


def detect_scenes_for_path(
    input_path: str | Path,
    threshold: float = 27.0,
) -> list[SceneResult]:
    """Detect scenes for a single video file or all videos in a directory.

    Returns a list of :class:`SceneResult` (one per video).
    """
    input_path = Path(input_path)

    if input_path.is_file():
        scenes = detect_scenes(input_path, threshold=threshold)
        return [SceneResult(video=str(input_path), scenes=scenes)]

    if input_path.is_dir():
        batch = detect_scenes_batch(input_path, threshold=threshold)
        return [
            SceneResult(video=video, scenes=scenes)
            for video, scenes in batch.items()
        ]

    raise FileNotFoundError(f"Not a file or directory: {input_path}")
