"""Qwen3-TTS Voice Clone WebUI"""

import sys
import os

# Add Qwen3-TTS submodule to import path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "Qwen3-TTS"))

import tempfile
from dataclasses import asdict
from datetime import datetime

import numpy as np
import torch
import gradio as gr
from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem

# -- i18n ------------------------------------------------------------------

LANG_OPTIONS = {"日本語": "ja", "English": "en"}

# Sample scripts for mic recording, keyed by UI language code
MIC_SCRIPTS = {
    "ja": "きのうの夕方、駅の近くにある小さな書店で、とても面白そうな本を見つけました。その本には、世界のあちこちを旅した人が出会った暮らしや食べ物のことが書かれていて、読んでいるうちにどんどん引き込まれてしまいました。気がつけば、もう夜の九時を過ぎていて、あわてて家に帰りました。",
    "en": "Yesterday evening, I stumbled upon an old bookshop near the station and discovered a remarkable volume that completely changed my perspective. The author had spent years traveling across the globe, carefully documenting the lives and cultures of people from every walk of life. With each page I turned, a new world unfolded before me, and I found myself utterly captivated.",
}

TRANSLATIONS = {
    "ja": {
        "title": "# Qwen3-TTS 音声クローン",
        "tab_generate": "音声生成",
        "tab_create_file": "音声モデル作成（ファイルから）",
        "tab_create_mic": "音声モデル作成（マイクから）",
        "voice_model": "音声モデル",
        "no_models": "モデルが見つかりません（models/ フォルダを確認してください）",
        "err_no_model": "音声モデルを選択してください。",
        "synth_text": "合成テキスト",
        "synth_text_ph": "生成したいテキストを入力",
        "language": "言語",
        "output_format": "出力形式",
        "generate": "生成",
        "result": "生成結果",
        "status": "ステータス",
        "ref_audio_file": "参考音声（ファイルアップロード）",
        "ref_text": "参考音声のテキスト",
        "ref_text_ph": "参考音声の書き起こしを入力（x-vectorのみモード以外は必須）",
        "xvec_only": "x-vectorのみモード（テキスト不要だが品質は落ちる）",
        "model_name": "モデル名",
        "model_name_ph": "例: jill",
        "save_voice": "モデルを保存",
        "err_no_name": "モデル名を入力してください。",
        "msg_saved_to": "保存完了: {path}",
        "ref_audio_mic": "マイクで録音",
        "mic_script": "以下のテキストを自然な速度で読み上げてください（10〜15秒程度）",
        "mic_lang": "録音言語",
        "tab_history": "生成履歴",
        "history_empty": "生成履歴がありません。",
        "history_refresh": "更新",
        "history_date": "日付",
        "history_model": "モデル",
        "history_text": "テキスト",
        "history_format": "形式",
        "history_duration": "長さ (秒)",
        "history_time": "生成時刻",
        "history_player": "再生",
        "err_no_voice": "音声モデルを選択してください。",
        "err_no_text": "合成テキストを入力してください。",
        "err_invalid": "無効なファイル形式です。",
        "err_no_spk": "話者ベクトルがありません。",
        "msg_gen_done": "生成完了: {path}",
        "err_no_ref": "参考音声をアップロードしてください。",
        "err_no_ref_text": "参考音声のテキストを入力するか、x-vectorのみモードを有効にしてください。",
        "err_no_mic": "マイクで音声を録音してください。",
        "err_no_mic_text": "録音した音声のテキストを入力するか、x-vectorのみモードを有効にしてください。",
    },
    "en": {
        "title": "# Qwen3-TTS Voice Clone",
        "tab_generate": "Generate Speech",
        "tab_create_file": "Create Model (File)",
        "tab_create_mic": "Create Model (Mic)",
        "voice_model": "Voice Model",
        "no_models": "No models found (check models/ folder)",
        "err_no_model": "Please select a voice model.",
        "synth_text": "Text to synthesize",
        "synth_text_ph": "Enter text to generate",
        "language": "Language",
        "output_format": "Output Format",
        "generate": "Generate",
        "result": "Generated audio",
        "status": "Status",
        "ref_audio_file": "Reference audio (file upload)",
        "ref_text": "Reference audio text",
        "ref_text_ph": "Enter transcript of reference audio (required unless x-vector only)",
        "xvec_only": "x-vector only mode (no text needed, lower quality)",
        "model_name": "Model Name",
        "model_name_ph": "e.g. jill",
        "save_voice": "Save Model",
        "err_no_name": "Please enter a model name.",
        "msg_saved_to": "Saved: {path}",
        "ref_audio_mic": "Record from microphone",
        "mic_script": "Please read the following text aloud at a natural pace (about 10-15 seconds)",
        "mic_lang": "Recording Language",
        "tab_history": "History",
        "history_empty": "No generation history found.",
        "history_refresh": "Refresh",
        "history_date": "Date",
        "history_model": "Model",
        "history_text": "Text",
        "history_format": "Format",
        "history_duration": "Duration (s)",
        "history_time": "Time",
        "history_player": "Play",
        "err_no_voice": "Please select a voice model.",
        "err_no_text": "Please enter text to synthesize.",
        "err_invalid": "Invalid file format.",
        "err_no_spk": "Speaker embedding not found.",
        "msg_gen_done": "Generation complete: {path}",
        "err_no_ref": "Please upload reference audio.",
        "err_no_ref_text": "Please enter reference text or enable x-vector only mode.",
        "err_no_mic": "Please record audio from microphone.",
        "err_no_mic_text": "Please enter recorded text or enable x-vector only mode.",
    },
}

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def scan_voice_models():
    """Scan models/ directory for .pt files. Returns {display_name: path}."""
    models = {}
    if not os.path.isdir(MODELS_DIR):
        return models
    for root, _dirs, files in os.walk(MODELS_DIR):
        for f in files:
            if f.endswith(".pt"):
                full = os.path.join(root, f)
                rel = os.path.relpath(full, MODELS_DIR).replace("\\", "/")
                models[rel] = full
    return models


def scan_history():
    """Scan output/ directory for .json metadata files. Returns list of dicts, newest first."""
    import json
    entries = []
    if not os.path.isdir(OUTPUT_DIR):
        return entries
    for root, _dirs, files in os.walk(OUTPUT_DIR):
        for f in files:
            if f.endswith(".json"):
                meta_path = os.path.join(root, f)
                try:
                    with open(meta_path, "r", encoding="utf-8") as fh:
                        meta = json.load(fh)
                    stem = f[:-5]  # remove .json
                    audio_ext = meta.get("format", "wav")
                    audio_path = os.path.join(root, f"{stem}.{audio_ext}")
                    if os.path.isfile(audio_path):
                        meta["audio_path"] = audio_path
                        entries.append(meta)
                except Exception:
                    pass
    entries.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
    return entries


# -- Audio helpers ----------------------------------------------------------


def normalize_audio(wav, eps=1e-12):
    x = np.asarray(wav, dtype=np.float32)
    m = np.max(np.abs(x)) if x.size else 0.0
    if m > 1.0 + 1e-6:
        x = x / (m + eps)
    x = np.clip(x, -1.0, 1.0)
    if x.ndim > 1:
        x = np.mean(x, axis=-1).astype(np.float32)
    return x


def audio_to_tuple(audio):
    if audio is None:
        return None
    if isinstance(audio, tuple) and len(audio) == 2 and isinstance(audio[0], int):
        sr, wav = audio
        return normalize_audio(wav), int(sr)
    return None


# -- Voice file helpers -----------------------------------------------------


def load_voice_prompt(path):
    """Load a .pt voice file and return a list of VoiceClonePromptItem."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "items" not in payload:
        return None
    items = []
    for d in payload["items"]:
        ref_code = d.get("ref_code")
        if ref_code is not None and not torch.is_tensor(ref_code):
            ref_code = torch.tensor(ref_code)
        ref_spk = d.get("ref_spk_embedding")
        if ref_spk is None:
            return None
        if not torch.is_tensor(ref_spk):
            ref_spk = torch.tensor(ref_spk)
        items.append(VoiceClonePromptItem(
            ref_code=ref_code,
            ref_spk_embedding=ref_spk,
            x_vector_only_mode=bool(d.get("x_vector_only_mode", False)),
            icl_mode=bool(d.get("icl_mode", not d.get("x_vector_only_mode", False))),
            ref_text=d.get("ref_text"),
        ))
    return items


def save_voice_prompt(model, ref_audio_tuple, ref_text, x_vector_only, name):
    """Create voice clone prompt and save to models/<name>/voice_<name>.pt."""
    items = model.create_voice_clone_prompt(
        ref_audio=ref_audio_tuple,
        ref_text=ref_text,
        x_vector_only_mode=x_vector_only,
    )
    payload = {"items": [asdict(it) for it in items]}
    out_dir = os.path.join(MODELS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"voice_{name}.pt")
    torch.save(payload, path)
    return path


# -- UI builder -------------------------------------------------------------


def build_ui(model):
    # Detect supported TTS languages
    langs_raw = []
    if callable(getattr(model.model, "get_supported_languages", None)):
        langs_raw = model.model.get_supported_languages()
    lang_choices = [l.replace("_", " ").title() for l in langs_raw]
    lang_map = {d: r for d, r in zip(lang_choices, langs_raw)}

    theme = gr.themes.Soft(
        font=[gr.themes.GoogleFont("Noto Sans JP"), "sans-serif"],
    )

    css = ".block.hide-container { overflow: visible !important; }"

    with gr.Blocks(title="Qwen3-TTS Voice Clone") as demo:
        # -- Header row: title (left) + lang selector + reload (right) --
        with gr.Row():
            title_md = gr.Markdown("# Qwen3-TTS 音声クローン")
            ui_lang = gr.Dropdown(
                choices=list(LANG_OPTIONS.keys()),
                value="日本語",
                show_label=False,
                container=False,
                scale=0,
                min_width=100,
            )
            reload_btn = gr.Button("🔄", scale=0, min_width=40)

        def update_title(lang_display):
            lang = LANG_OPTIONS.get(lang_display, "ja")
            return TRANSLATIONS[lang]["title"]

        ui_lang.change(update_title, inputs=[ui_lang], outputs=[title_md])

        def restart_server():
            os._exit(42)

        reload_btn.click(fn=restart_server)

        # -- Tabs (re-render on language change) --
        @gr.render(inputs=[ui_lang])
        def render_content(lang_display):
            lang = LANG_OPTIONS.get(lang_display, "ja")
            t = TRANSLATIONS[lang]

            with gr.Tabs(selected="tab_gen"):
                # --- Tab 1: Generate speech from saved voice model ---
                with gr.Tab(t["tab_generate"], id="tab_gen"):
                    with gr.Row():
                        with gr.Column(scale=2):
                            voice_models = scan_voice_models()
                            model_choices = list(voice_models.keys())
                            model_in = gr.Dropdown(
                                label=t["voice_model"],
                                choices=model_choices,
                                value=model_choices[0] if model_choices else None,
                                interactive=True,
                                info=t["no_models"] if not model_choices else None,
                            )
                            text_gen = gr.Textbox(
                                label=t["synth_text"],
                                lines=4,
                                placeholder=t["synth_text_ph"],
                            )
                            lang_gen = gr.Dropdown(
                                label=t["language"],
                                choices=lang_choices,
                                value="Auto",
                                interactive=True,
                            )
                            fmt_gen = gr.Dropdown(
                                label=t["output_format"],
                                choices=["wav", "mp3", "flac"],
                                value="mp3",
                                interactive=True,
                            )
                            gen_btn = gr.Button(t["generate"], variant="primary")

                        with gr.Column(scale=3):
                            audio_out = gr.Audio(label=t["result"], type="numpy")
                            status_gen = gr.Textbox(label=t["status"], lines=2)

                    def load_and_gen(model_name, text, lang_disp, fmt):
                        try:
                            if not model_name:
                                return None, t["err_no_voice"]
                            if not text or not text.strip():
                                return None, t["err_no_text"]
                            current_models = scan_voice_models()
                            path = current_models.get(model_name)
                            if not path or not os.path.isfile(path):
                                return None, f"{t['err_invalid']} ({model_name})"
                            items = load_voice_prompt(path)
                            if items is None:
                                return None, t["err_invalid"]
                            language = lang_map.get(lang_disp, "Auto")
                            wavs, sr = model.generate_voice_clone(
                                text=text.strip(),
                                language=language,
                                voice_clone_prompt=items,
                            )
                            # Save to output/<date>/<model_name>/
                            speaker = model_name.split("/")[0]
                            now = datetime.now()
                            date_str = now.strftime("%Y-%m-%d")
                            out_dir = os.path.join(OUTPUT_DIR, date_str, speaker)
                            os.makedirs(out_dir, exist_ok=True)
                            timestamp = now.strftime("%H%M%S")
                            import soundfile as sf
                            import subprocess
                            import json
                            wav_path = os.path.join(out_dir, f"{timestamp}.wav")
                            sf.write(wav_path, wavs[0], sr)
                            if fmt == "mp3":
                                out_path = os.path.join(out_dir, f"{timestamp}.mp3")
                                subprocess.run(
                                    ["ffmpeg", "-y", "-i", wav_path, "-q:a", "2", out_path],
                                    capture_output=True,
                                )
                                os.remove(wav_path)
                            elif fmt == "flac":
                                out_path = os.path.join(out_dir, f"{timestamp}.flac")
                                sf.write(out_path, wavs[0], sr)
                                os.remove(wav_path)
                            else:
                                out_path = wav_path
                            # Save metadata
                            meta = {
                                "model": model_name,
                                "text": text.strip(),
                                "format": fmt,
                                "language": language,
                                "sample_rate": sr,
                                "duration": round(len(wavs[0]) / sr, 2),
                                "timestamp": now.isoformat(),
                            }
                            meta_path = os.path.join(out_dir, f"{timestamp}.json")
                            with open(meta_path, "w", encoding="utf-8") as f:
                                json.dump(meta, f, ensure_ascii=False, indent=2)
                            return (sr, wavs[0]), t["msg_gen_done"].format(path=out_path)
                        except Exception as e:
                            return None, f"Error: {type(e).__name__}: {e}"

                    gen_btn.click(
                        load_and_gen,
                        inputs=[model_in, text_gen, lang_gen, fmt_gen],
                        outputs=[audio_out, status_gen],
                    )

                # --- Tab 2: Create voice model from audio file ---
                with gr.Tab(t["tab_create_file"]):
                    with gr.Row():
                        with gr.Column(scale=2):
                            name_f = gr.Textbox(
                                label=t["model_name"],
                                placeholder=t["model_name_ph"],
                            )
                            ref_audio_f = gr.Audio(
                                label=t["ref_audio_file"],
                                type="numpy",
                            )
                            ref_text_f = gr.Textbox(
                                label=t["ref_text"],
                                lines=2,
                                placeholder=t["ref_text_ph"],
                            )
                            xvec_only_f = gr.Checkbox(
                                label=t["xvec_only"],
                                value=False,
                            )
                            save_btn_f = gr.Button(
                                t["save_voice"], variant="primary", interactive=False,
                            )

                        with gr.Column(scale=3):
                            status_f = gr.Textbox(label=t["status"], lines=2)

                    name_f.change(
                        fn=lambda n: gr.update(interactive=bool(n and n.strip())),
                        inputs=[name_f],
                        outputs=[save_btn_f],
                    )

                    def save_from_file(name, ref_aud, ref_txt, use_xvec):
                        try:
                            if not name or not name.strip():
                                return t["err_no_name"], gr.update()
                            at = audio_to_tuple(ref_aud)
                            if at is None:
                                return t["err_no_ref"], gr.update()
                            if not use_xvec and (not ref_txt or not ref_txt.strip()):
                                return t["err_no_ref_text"], gr.update()
                            path = save_voice_prompt(
                                model, at,
                                ref_txt.strip() if ref_txt else None,
                                bool(use_xvec),
                                name.strip(),
                            )
                            new_models = list(scan_voice_models().keys())
                            new_val = new_models[0] if new_models else None
                            for m in new_models:
                                if name.strip() in m:
                                    new_val = m
                                    break
                            return (
                                t["msg_saved_to"].format(path=path),
                                gr.update(choices=new_models, value=new_val),
                            )
                        except Exception as e:
                            return f"Error: {type(e).__name__}: {e}", gr.update()

                    save_btn_f.click(
                        save_from_file,
                        inputs=[name_f, ref_audio_f, ref_text_f, xvec_only_f],
                        outputs=[status_f, model_in],
                    )

                # --- Tab 3: Create voice model from microphone ---
                with gr.Tab(t["tab_create_mic"]):
                    with gr.Row():
                        with gr.Column(scale=2):
                            name_m = gr.Textbox(
                                label=t["model_name"],
                                placeholder=t["model_name_ph"],
                            )
                            mic_lang_choices = list(LANG_OPTIONS.keys())
                            mic_lang_m = gr.Dropdown(
                                label=t["mic_lang"],
                                choices=mic_lang_choices,
                                value=lang_display,
                                interactive=True,
                            )
                            default_script = MIC_SCRIPTS.get(lang, "")
                            ref_text_m = gr.Textbox(
                                label=t["mic_script"],
                                lines=6,
                                value=default_script,
                            )
                            ref_audio_m = gr.Audio(
                                label=t["ref_audio_mic"],
                                sources=["microphone"],
                                type="numpy",
                            )
                            xvec_only_m = gr.Checkbox(
                                label=t["xvec_only"],
                                value=False,
                            )
                            save_btn_m = gr.Button(
                                t["save_voice"], variant="primary", interactive=False,
                            )

                        with gr.Column(scale=3):
                            status_m = gr.Textbox(label=t["status"], lines=2)

                    def update_mic_script(lang_disp):
                        key = LANG_OPTIONS.get(lang_disp, "ja")
                        return MIC_SCRIPTS.get(key, "")

                    mic_lang_m.change(
                        update_mic_script,
                        inputs=[mic_lang_m],
                        outputs=[ref_text_m],
                    )

                    name_m.change(
                        fn=lambda n: gr.update(interactive=bool(n and n.strip())),
                        inputs=[name_m],
                        outputs=[save_btn_m],
                    )

                    def save_from_mic(name, ref_aud, ref_txt, use_xvec):
                        try:
                            if not name or not name.strip():
                                return t["err_no_name"], gr.update()
                            at = audio_to_tuple(ref_aud)
                            if at is None:
                                return t["err_no_mic"], gr.update()
                            if not use_xvec and (not ref_txt or not ref_txt.strip()):
                                return t["err_no_mic_text"], gr.update()
                            path = save_voice_prompt(
                                model, at,
                                ref_txt.strip() if ref_txt else None,
                                bool(use_xvec),
                                name.strip(),
                            )
                            new_models = list(scan_voice_models().keys())
                            new_val = new_models[0] if new_models else None
                            for m in new_models:
                                if name.strip() in m:
                                    new_val = m
                                    break
                            return (
                                t["msg_saved_to"].format(path=path),
                                gr.update(choices=new_models, value=new_val),
                            )
                        except Exception as e:
                            return f"Error: {type(e).__name__}: {e}", gr.update()

                    save_btn_m.click(
                        save_from_mic,
                        inputs=[name_m, ref_audio_m, ref_text_m, xvec_only_m],
                        outputs=[status_m, model_in],
                    )

                # --- Tab 4: Generation history ---
                with gr.Tab(t["tab_history"]):
                    refresh_btn = gr.Button(t["history_refresh"])

                    # Hidden state to hold audio paths
                    history_paths = gr.State([])

                    history_table = gr.Dataframe(
                        headers=[
                            t["history_date"],
                            t["history_time"],
                            t["history_model"],
                            t["history_text"],
                            t["history_format"],
                            t["history_duration"],
                        ],
                        interactive=False,
                        wrap=True,
                    )

                    with gr.Row():
                        with gr.Column(scale=1):
                            history_text = gr.Textbox(
                                label=t["history_text"],
                                lines=4,
                                interactive=False,
                            )
                        with gr.Column(scale=1):
                            history_audio = gr.Audio(
                                label=t["history_player"],
                                type="filepath",
                            )

                    def load_history():
                        entries = scan_history()
                        if not entries:
                            return [], [], ""
                        rows = []
                        paths = []
                        for e in entries:
                            ts = e.get("timestamp", "")
                            date_str = ts[:10] if len(ts) >= 10 else ""
                            time_str = ts[11:19] if len(ts) >= 19 else ""
                            speaker = e.get("model", "").split("/")[0]
                            text = e.get("text", "")
                            text_short = text[:60] + "..." if len(text) > 60 else text
                            rows.append([
                                date_str,
                                time_str,
                                speaker,
                                text_short,
                                e.get("format", ""),
                                e.get("duration", 0),
                            ])
                            paths.append({
                                "audio": e.get("audio_path", ""),
                                "text": text,
                            })
                        return rows, paths, ""

                    refresh_btn.click(
                        load_history,
                        outputs=[history_table, history_paths, history_text],
                    )

                    def on_select(paths, evt: gr.SelectData):
                        idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
                        if not paths or idx >= len(paths):
                            return None, ""
                        entry = paths[idx]
                        return entry["audio"], entry["text"]

                    history_table.select(
                        on_select,
                        inputs=[history_paths],
                        outputs=[history_audio, history_text],
                    )

    return demo, theme, css


def main():
    model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    print(f"Loading model: {model_id}")
    model = Qwen3TTSModel.from_pretrained(
        model_id,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    print("Model loaded")

    demo, theme, css = build_ui(model)
    demo.queue(default_concurrency_limit=4).launch(
        server_name="127.0.0.1",
        server_port=7870,
        theme=theme,
        css=css,
        inbrowser=True,
    )


if __name__ == "__main__":
    main()
