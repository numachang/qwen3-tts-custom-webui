# Qwen3-TTS Custom WebUI

A custom WebUI extending the [official Qwen3-TTS demo](https://github.com/QwenLM/Qwen3-TTS) with multilingual UI support.

**[日本語版 README はこちら](README_ja.md)**

## Features

- Voice cloning from reference audio (3–15 seconds)
- Save / load voice profiles (`.pt` files) for reuse
- Japanese UI (`webui_ja.py`)
- Runs on a single consumer GPU (tested on RTX 4070 Ti 12GB)

## Requirements

- Windows 11 (or Linux)
- Python 3.12+
- NVIDIA GPU with 12GB+ VRAM
- CUDA 12.x + PyTorch 2.x

## Setup

```bash
git clone --recursive https://github.com/numachang/qwen3-tts-custom-webui.git
cd qwen3-tts-custom-webui
pip install -e Qwen3-TTS
pip install -r requirements.txt
```

The model (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`) is automatically downloaded from Hugging Face on first run.

> **Note:** The 0.6B model (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`) is also available but 1.7B produces better quality. Both run on a 12GB GPU.

## Usage

```bash
.\run_webui.bat
```

Open http://localhost:8000 in your browser.

### Voice Clone Tab

1. Upload **reference audio** (WAV recommended, 5–15 sec, clean speech)
2. Enter the **transcript** of the reference audio
3. Enter the **text to synthesize**
4. Select **language** (Auto for auto-detection)
5. Click **Generate**

### Save / Load Voice Tab

- Save extracted voice profile as a `.pt` file
- Load a saved profile to skip re-uploading reference audio

### x-vector Only Mode

- Skips transcript requirement
- Lower quality but simpler workflow

## Preparing Reference Audio from YouTube

```bash
pip install yt-dlp demucs
winget install ffmpeg

# Download audio
yt-dlp -x --audio-format wav -o "output.%(ext)s" "YOUTUBE_URL"

# Extract specific segment (e.g., 10 sec from 0:30)
yt-dlp -x --audio-format wav --postprocessor-args "ffmpeg:-ss 30 -t 10" -o "output.%(ext)s" "YOUTUBE_URL"

# Remove background music
demucs --two-stems=vocals output.wav
# Output: separated/htdemucs/output/vocals.wav
```

## Tips for Reference Audio

- **Length:** 5–15 seconds (too short = poor capture; too long = diminishing returns + more VRAM)
- **Quality:** Clean speech with minimal noise/BGM matters more than length
- **Format:** WAV, FLAC, MP3, etc. (auto-converted internally)
- **Channels:** Mono preferred (stereo auto-converted)

## Supported Languages

Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian (10 languages)

## License

This project is a WebUI wrapper. The underlying Qwen3-TTS model and code are subject to [their own license](https://github.com/QwenLM/Qwen3-TTS/blob/main/LICENSE).
