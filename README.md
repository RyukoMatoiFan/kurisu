# Kurisu

Video dataset toolkit for training data.

## Install

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[clip]"       # CLIP triage + watermark detection
pip install -e ".[extract]"    # Best-frame sharpness scoring (OpenCV)
pip install -e ".[scene]"      # Scene boundary detection
pip install -e ".[whisper]"    # Audio transcription
pip install -e ".[all]"        # Everything
```

Requires **FFmpeg** on PATH for video operations.

## Usage

Interactive menu:

```bash
kurisu
```

CLI subcommands:

```bash
kurisu normalize ./raw --output ./dataset --fps 16 --resolution 720
kurisu caption ./dataset --model llava --backend ollama
kurisu extract ./dataset --output ./refs --strategy best_frame
kurisu scan ./dataset --target-fps 16 --target-height 720
kurisu score ./dataset
kurisu validate ./dataset --check-captions --check-refs
kurisu profile ./dataset --pretty
kurisu triage --ref char.png --videos ./clips --threshold 0.70
kurisu scenes ./video.mp4 --threshold 27.0
kurisu sheets ./dataset --frames 16 --cols 4
kurisu crop ./dataset --output ./cropped --strategy center --aspect 16:9
kurisu transcribe ./dataset --model base --format txt
kurisu split ./dataset --output ./split --ratio 0.9
kurisu merge ./setA ./setB --output ./combined
kurisu watermark ./dataset --threshold 0.25
```

## Modules

| Module | Description |
|---|---|
| **normalize** | Re-encode to target fps/resolution with 4n+1 frame alignment |
| **caption** | Generate captions via Ollama or OpenAI-compatible vision LLMs |
| **extract** | Pull reference frames (first or sharpest) for I2V training |
| **scan** | Health-check videos for resolution, fps, SAR, codec issues |
| **score** | Heuristic quality scoring for `.txt` captions |
| **validate** | Check dataset completeness (captions, refs, integrity) |
| **profile** | Dataset statistics — durations, resolutions, codecs |
| **triage** | CLIP similarity matching against reference images |
| **scenes** | Scene boundary detection via content analysis |
| **sheets** | Contact sheet thumbnail grids |
| **crop** | Smart crop (center/face/saliency) to target aspect ratio |
| **transcribe** | Audio transcription via Whisper |
| **split** | Train/val splitting with sidecar handling |
| **merge** | Merge multiple dataset directories |
| **watermark** | Watermark detection via corner analysis + CLIP |

## Requirements

- Python 3.10+
- FFmpeg
