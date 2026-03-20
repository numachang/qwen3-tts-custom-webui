"""Qwen3-TTS Voice Clone WebUI (日本語)"""

import sys
import os

# サブモジュールのQwen3-TTSをimportパスに追加
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "Qwen3-TTS"))

import numpy as np
import torch
import gradio as gr
from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem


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


def build_ui(model):
    langs_raw = []
    if callable(getattr(model.model, "get_supported_languages", None)):
        langs_raw = model.model.get_supported_languages()
    lang_choices = [l.replace("_", " ").title() for l in langs_raw]
    lang_map = {d: r for d, r in zip(lang_choices, langs_raw)}

    theme = gr.themes.Soft(
        font=[gr.themes.GoogleFont("Noto Sans JP"), "sans-serif"],
    )

    with gr.Blocks(theme=theme, title="Qwen3-TTS 音声クローン") as demo:
        gr.Markdown("# Qwen3-TTS 音声クローン")

        with gr.Tabs():
            with gr.Tab("音声クローン"):
                with gr.Row():
                    with gr.Column(scale=2):
                        ref_audio = gr.Audio(label="参考音声（コピー元）")
                        ref_text = gr.Textbox(
                            label="参考音声のテキスト",
                            lines=2,
                            placeholder="参考音声の書き起こしを入力（x-vectorのみモード以外は必須）",
                        )
                        xvec_only = gr.Checkbox(
                            label="x-vectorのみモード（テキスト不要だが品質は落ちる）",
                            value=False,
                        )

                    with gr.Column(scale=2):
                        text_in = gr.Textbox(
                            label="合成テキスト",
                            lines=4,
                            placeholder="生成したいテキストを入力",
                        )
                        lang_in = gr.Dropdown(
                            label="言語",
                            choices=lang_choices,
                            value="Auto",
                            interactive=True,
                        )
                        btn = gr.Button("生成", variant="primary")

                    with gr.Column(scale=3):
                        audio_out = gr.Audio(label="生成結果", type="numpy")
                        status = gr.Textbox(label="ステータス", lines=2)

                def run_clone(ref_aud, ref_txt, use_xvec, text, lang_disp):
                    try:
                        if not text or not text.strip():
                            return None, "合成テキストを入力してください。"
                        at = audio_to_tuple(ref_aud)
                        if at is None:
                            return None, "参考音声をアップロードしてください。"
                        if not use_xvec and (not ref_txt or not ref_txt.strip()):
                            return None, "参考音声のテキストを入力するか、x-vectorのみモードを有効にしてください。"
                        language = lang_map.get(lang_disp, "Auto")
                        wavs, sr = model.generate_voice_clone(
                            text=text.strip(),
                            language=language,
                            ref_audio=at,
                            ref_text=(ref_txt.strip() if ref_txt else None),
                            x_vector_only_mode=bool(use_xvec),
                        )
                        return (sr, wavs[0]), "生成完了"
                    except Exception as e:
                        return None, f"エラー: {type(e).__name__}: {e}"

                btn.click(
                    run_clone,
                    inputs=[ref_audio, ref_text, xvec_only, text_in, lang_in],
                    outputs=[audio_out, status],
                )

            with gr.Tab("音色の保存・読み込み"):
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.Markdown("### 音色を保存")
                        ref_audio_s = gr.Audio(label="参考音声", type="numpy")
                        ref_text_s = gr.Textbox(
                            label="参考音声のテキスト",
                            lines=2,
                            placeholder="x-vectorのみモード以外は必須",
                        )
                        xvec_only_s = gr.Checkbox(
                            label="x-vectorのみモード",
                            value=False,
                        )
                        save_btn = gr.Button("音色ファイルを保存", variant="primary")
                        file_out = gr.File(label="保存された音色ファイル")

                    with gr.Column(scale=2):
                        gr.Markdown("### 音色を読み込んで生成")
                        file_in = gr.File(label="音色ファイルをアップロード")
                        text_in2 = gr.Textbox(
                            label="合成テキスト",
                            lines=4,
                            placeholder="生成したいテキストを入力",
                        )
                        lang_in2 = gr.Dropdown(
                            label="言語",
                            choices=lang_choices,
                            value="Auto",
                            interactive=True,
                        )
                        gen_btn2 = gr.Button("生成", variant="primary")

                    with gr.Column(scale=3):
                        audio_out2 = gr.Audio(label="生成結果", type="numpy")
                        status2 = gr.Textbox(label="ステータス", lines=2)

                def save_voice(ref_aud, ref_txt, use_xvec):
                    try:
                        at = audio_to_tuple(ref_aud)
                        if at is None:
                            return None, "参考音声をアップロードしてください。"
                        if not use_xvec and (not ref_txt or not ref_txt.strip()):
                            return None, "参考音声のテキストを入力するか、x-vectorのみモードを有効にしてください。"
                        from dataclasses import asdict
                        import tempfile
                        items = model.create_voice_clone_prompt(
                            ref_audio=at,
                            ref_text=(ref_txt.strip() if ref_txt else None),
                            x_vector_only_mode=bool(use_xvec),
                        )
                        payload = {"items": [asdict(it) for it in items]}
                        fd, path = tempfile.mkstemp(prefix="voice_", suffix=".pt")
                        os.close(fd)
                        torch.save(payload, path)
                        return path, "保存完了"
                    except Exception as e:
                        return None, f"エラー: {type(e).__name__}: {e}"

                def load_and_gen(file_obj, text, lang_disp):
                    try:
                        if file_obj is None:
                            return None, "音色ファイルをアップロードしてください。"
                        if not text or not text.strip():
                            return None, "合成テキストを入力してください。"
                        path = getattr(file_obj, "name", None) or getattr(file_obj, "path", None) or str(file_obj)
                        payload = torch.load(path, map_location="cpu", weights_only=True)
                        if not isinstance(payload, dict) or "items" not in payload:
                            return None, "無効なファイル形式です。"
                        items = []
                        for d in payload["items"]:
                            ref_code = d.get("ref_code")
                            if ref_code is not None and not torch.is_tensor(ref_code):
                                ref_code = torch.tensor(ref_code)
                            ref_spk = d.get("ref_spk_embedding")
                            if ref_spk is None:
                                return None, "話者ベクトルがありません。"
                            if not torch.is_tensor(ref_spk):
                                ref_spk = torch.tensor(ref_spk)
                            items.append(VoiceClonePromptItem(
                                ref_code=ref_code,
                                ref_spk_embedding=ref_spk,
                                x_vector_only_mode=bool(d.get("x_vector_only_mode", False)),
                                icl_mode=bool(d.get("icl_mode", not d.get("x_vector_only_mode", False))),
                                ref_text=d.get("ref_text"),
                            ))
                        language = lang_map.get(lang_disp, "Auto")
                        wavs, sr = model.generate_voice_clone(
                            text=text.strip(),
                            language=language,
                            voice_clone_prompt=items,
                        )
                        return (sr, wavs[0]), "生成完了"
                    except Exception as e:
                        return None, f"エラー: {type(e).__name__}: {e}"

                save_btn.click(save_voice, inputs=[ref_audio_s, ref_text_s, xvec_only_s], outputs=[file_out, status2])
                gen_btn2.click(load_and_gen, inputs=[file_in, text_in2, lang_in2], outputs=[audio_out2, status2])

    return demo


def main():
    model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    print(f"モデル読み込み中: {model_id}")
    model = Qwen3TTSModel.from_pretrained(
        model_id,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    print("モデル読み込み完了")

    demo = build_ui(model)
    demo.queue(default_concurrency_limit=4).launch(
        server_name="0.0.0.0",
        server_port=8000,
    )


if __name__ == "__main__":
    main()
