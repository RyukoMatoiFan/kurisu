"""Tests for kurisu.cli – argument parsing and subcommand dispatch."""

from __future__ import annotations

import json
import sys
from unittest.mock import patch

import pytest

from kurisu.cli import _build_parser, main


class TestParser:
    def test_no_command_shows_help(self, capsys):
        with pytest.raises(SystemExit) as exc:
            with patch("sys.argv", ["kurisu"]):
                main()
        assert exc.value.code == 1

    def test_triage_args(self):
        parser = _build_parser()
        args = parser.parse_args([
            "triage", "--ref", "a.jpg", "b.jpg",
            "--videos", "./clips", "--threshold", "0.8",
            "--frames", "10", "--pretty",
        ])
        assert args.command == "triage"
        assert args.ref == ["a.jpg", "b.jpg"]
        assert args.videos == "./clips"
        assert args.threshold == 0.8
        assert args.frames == 10
        assert args.pretty is True

    def test_scenes_args(self):
        parser = _build_parser()
        args = parser.parse_args(["scenes", "./video.mp4", "--threshold", "30.0"])
        assert args.command == "scenes"
        assert args.input == "./video.mp4"
        assert args.threshold == 30.0

    def test_normalize_args(self):
        parser = _build_parser()
        args = parser.parse_args([
            "normalize", "./clips", "--output", "./out",
            "--fps", "24", "--resolution", "480",
        ])
        assert args.command == "normalize"
        assert args.fps == 24
        assert args.resolution == 480

    def test_validate_args(self):
        parser = _build_parser()
        args = parser.parse_args([
            "validate", "./dataset",
            "--check-captions", "--check-refs",
        ])
        assert args.command == "validate"
        assert args.check_captions is True
        assert args.check_refs is True

    def test_sheets_args(self):
        parser = _build_parser()
        args = parser.parse_args([
            "sheets", "./video.mp4",
            "--frames", "12", "--cols", "3", "--thumb-width", "256",
        ])
        assert args.command == "sheets"
        assert args.frames == 12
        assert args.cols == 3
        assert args.thumb_width == 256

    def test_profile_args(self):
        parser = _build_parser()
        args = parser.parse_args(["profile", "./dataset", "--pretty"])
        assert args.command == "profile"
        assert args.pretty is True

    def test_caption_args(self):
        parser = _build_parser()
        args = parser.parse_args([
            "caption", "./clips",
            "--model", "llava:13b",
            "--backend", "ollama",
            "--overwrite",
        ])
        assert args.command == "caption"
        assert args.model == "llava:13b"
        assert args.backend == "ollama"
        assert args.overwrite is True

    def test_crop_args(self):
        parser = _build_parser()
        args = parser.parse_args([
            "crop", "./clips", "--output", "./cropped",
            "--strategy", "face", "--aspect", "1:1",
        ])
        assert args.command == "crop"
        assert args.strategy == "face"
        assert args.aspect == "1:1"

    def test_transcribe_args(self):
        parser = _build_parser()
        args = parser.parse_args([
            "transcribe", "./clips",
            "--model", "small", "--format", "json",
            "--language", "en",
        ])
        assert args.command == "transcribe"
        assert args.model == "small"
        assert args.format == "json"
        assert args.language == "en"

    def test_split_args(self):
        parser = _build_parser()
        args = parser.parse_args([
            "split", "./dataset", "--output", "./split",
            "--ratio", "0.8", "--seed", "99",
        ])
        assert args.command == "split"
        assert args.ratio == 0.8
        assert args.seed == 99

    def test_merge_args(self):
        parser = _build_parser()
        args = parser.parse_args([
            "merge", "./src1", "./src2", "--output", "./merged",
            "--allow-duplicates",
        ])
        assert args.command == "merge"
        assert args.inputs == ["./src1", "./src2"]
        assert args.allow_duplicates is True

    def test_watermark_args(self):
        parser = _build_parser()
        args = parser.parse_args([
            "watermark", "./clips",
            "--threshold", "0.3", "--no-clip",
        ])
        assert args.command == "watermark"
        assert args.threshold == 0.3
        assert args.no_clip is True

    def test_all_subcommands_registered(self):
        parser = _build_parser()
        expected = {
            "triage", "scenes", "normalize", "validate",
            "sheets", "profile", "caption", "crop",
            "transcribe", "split", "merge", "watermark",
        }
        # Access subparsers
        for action in parser._subparsers._actions:
            if hasattr(action, "_name_parser_map"):
                actual = set(action._name_parser_map.keys())
                assert actual == expected
                return
        pytest.fail("No subparsers found")
