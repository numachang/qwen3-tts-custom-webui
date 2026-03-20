# Qwen3-TTS カスタムWebUI

**[English README](README.md)**

[Qwen3-TTS公式デモ](https://github.com/QwenLM/Qwen3-TTS)を拡張した、多言語UI対応のカスタムWebUI。

## 動作環境

- Windows 11
- Python 3.12
- GPU: NVIDIA RTX 4070 Ti（VRAM 12GB）で動作確認済み
- CUDA 12.9 + PyTorch 2.8

## セットアップ

```bash
git clone --recursive https://github.com/numachang/qwen3-tts-custom-webui.git
cd qwen3-tts-custom-webui
pip install -e Qwen3-TTS
pip install -r requirements.txt
```

初回実行時にHugging Faceからモデル（`Qwen/Qwen3-TTS-12Hz-1.7B-Base`）が自動ダウンロードされます。

> **Note:** 0.6Bモデル（`Qwen/Qwen3-TTS-12Hz-0.6B-Base`）も使用可能だが、1.7Bの方が品質が高い。4070 Ti 12GBで1.7Bが動作確認済み。

## WebUI 起動

```bash
.\run_webui.bat
```

ブラウザで http://localhost:8000 にアクセス。

## 音声クローンの使い方

### 「音声クローン」タブ

1. **参考音声**をアップロード（WAV推奨、5〜10秒、クリアな音声）
2. **参考音声のテキスト**にその音声の書き起こしを入力
3. **合成テキスト**に生成したいテキストを入力
4. **言語**を選択（Autoで自動判定）
5. 「**生成**」ボタンを押す

### 「音色の保存・読み込み」タブ

- 抽出した音色を `.pt` ファイルとして保存できる
- 次回以降は音色ファイルを読み込むだけで参考音声の再アップロード不要

### x-vectorのみモード

- 参考音声のテキスト書き起こしが不要になる
- ただし品質は落ちる

## YouTubeから参考音声を用意する

### 必要なツール

```bash
pip install yt-dlp demucs
winget install ffmpeg
```

### WAVダウンロード

```bash
yt-dlp -x --audio-format wav -o "output.%(ext)s" "YouTubeのURL"
```

特定区間の切り出し（例：30秒目から10秒間）:

```bash
yt-dlp -x --audio-format wav --postprocessor-args "ffmpeg:-ss 30 -t 10" -o "output.%(ext)s" "YouTubeのURL"
```

### BGM除去

```bash
demucs --two-stems=vocals output.wav
```

`separated/htdemucs/output/vocals.wav` にボーカルのみ出力されます。

## 参考音声のコツ

- **長さ**: 5〜15秒程度（短すぎると特徴不足、長すぎてもVRAM消費増）
- **音質**: ノイズやBGMが少ないクリアな音声
- **フォーマット**: WAV, FLAC, MP3 など（内部で自動変換される）
- **チャンネル**: モノラル推奨（ステレオでも自動変換）
- 長さより**音質とクリアさ**の方が品質に影響する

## 対応言語

日本語、英語、中国語、韓国語、ドイツ語、フランス語、ロシア語、ポルトガル語、スペイン語、イタリア語（計10言語）
