# CLAUDE.md

## Project Overview

This is a custom WebUI for [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), extending the official demo app with multilingual UI support. The upstream Qwen3-TTS is included as a git submodule under `Qwen3-TTS/`.

## Tech Stack

- **TTS Engine:** Qwen3-TTS (1.7B Base model, 12Hz tokenizer)
- **UI:** Gradio (Python)
- **GPU:** NVIDIA RTX 4070 Ti (12GB VRAM)
- **Platform:** Windows 11, Python 3.12, CUDA 12.9, PyTorch 2.8

## Repository Structure

```
qwen3-tts-custom-webui/
├── Qwen3-TTS/          # git submodule (upstream, DO NOT modify)
├── datasets/            # Training audio per speaker (git-ignored contents)
│   └── <speaker_name>/
│       ├── raw/         # Original audio files
│       └── processed/   # Preprocessed audio
├── models/              # Trained voice models per speaker (git-ignored binaries)
│   └── <speaker_name>/
├── webui.py             # WebUI (multilingual: ja/en)
├── run_webui.bat        # Launch script
├── requirements.txt
├── README.md            # English (primary)
├── README_ja.md         # Japanese
└── CLAUDE.md            # This file
```

## Rules

### Language

- **Code:** Comments and variable names in English.
- **README / docs:** Write in English. Maintain a separate Japanese version (`*_ja.md`) and link from the English version.
- **GitHub Issues:** Write in English first, followed by Japanese translation in the same issue body.
- **Commit messages:** English.
- **UI labels:** Managed via `TRANSLATIONS` dict in `webui.py`. Add new languages there.

### Git

- Do NOT modify files inside `Qwen3-TTS/` submodule directly.
- To update the submodule: `git submodule update --remote`
- Keep `.gitignore` updated — never commit `.pt`, `.wav`, `.mp3`, `.env`, or `__pycache__/`.

### Code Style

- Keep the WebUI code simple and flat — avoid unnecessary abstractions.
- The WebUI is a single file (`webui.py`) with built-in i18n via `TRANSLATIONS` dict.

## Key Commands

```bash
# Launch WebUI
.\run_webui.bat
# or
python webui.py

# Install Qwen3-TTS from submodule
pip install -e Qwen3-TTS

# Install additional dependencies
pip install -r requirements.txt

# Update submodule to latest upstream
git submodule update --remote
```
