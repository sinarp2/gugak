"""
국악 MusicGen PoC — 발표용 Gradio 데모
Google Colab에서 실행:
    !python demo_app.py
또는 노트북 셀에서:
    exec(open('demo_app.py').read())
"""
import os
import json
import tempfile
from pathlib import Path

import gradio as gr
import torch
import torchaudio

REPO_ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = REPO_ROOT / "sample"
OUTPUT_DIR = REPO_ROOT / "outputs" / "demo"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 샘플 파일 목록
SAMPLE_FILES = {
    p.stem: str(p)
    for p in sorted(SAMPLE_DIR.glob("*.wav"))
}

# 악기별 국악 캡션
GUGAK_CAPTIONS = {
    "Daegeum":     "solo daegeum performance, Korean traditional bamboo flute, expressive sigimsae, bright and lyrical mood",
    "Piri":        "solo piri performance, Korean traditional double reed instrument, expressive vibrato, bright piercing tone",
    "Sogeum":      "solo sogeum performance, Korean small transverse flute, bright clear tone, fast and lively",
    "Taepyeongso": "solo taepyeongso performance, Korean traditional wind instrument, loud bright tone, festive mood",
}

def get_caption(filename: str) -> str:
    for key, caption in GUGAK_CAPTIONS.items():
        if key.lower() in filename.lower():
            return caption
    return "Korean traditional music, expressive, authentic"

def generate(sample_name: str, duration: float, variation: int):
    if not sample_name:
        return None, None, "샘플을 선택해주세요."

    ref_path = SAMPLE_FILES.get(sample_name)
    if not ref_path:
        return None, None, "파일을 찾을 수 없습니다."

    caption = get_caption(sample_name)

    try:
        from audiocraft.models import MusicGen
        from audiocraft.data.audio import audio_write

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = MusicGen.get_pretrained("facebook/musicgen-melody", device=device)
        model.set_generation_params(duration=duration, cfg_coef=4.0)

        melody, sr = torchaudio.load(ref_path)
        wav = model.generate_with_chroma([caption], melody[None], sr, progress=False)

        out_stem = OUTPUT_DIR / f"{sample_name}_v{variation}"
        audio_write(
            str(out_stem),
            wav[0].cpu(),
            model.sample_rate,
            strategy="loudness",
            loudness_compressor=True,
        )
        out_path = str(out_stem) + ".wav"

        info = f"✅ 생성 완료\n악기: {sample_name}\n캡션: {caption}\n길이: {duration}초"
        return ref_path, out_path, info

    except Exception as e:
        return ref_path, None, f"❌ 오류: {str(e)}"


with gr.Blocks(title="국악 MusicGen PoC") as demo:
    gr.Markdown("""
    # 🎵 국악 MusicGen PoC
    국립국악원 음원을 업로드하면 AI가 비슷한 국악을 새로 생성합니다.
    """)

    with gr.Row():
        with gr.Column():
            sample_dropdown = gr.Dropdown(
                choices=list(SAMPLE_FILES.keys()),
                label="참조 음원 선택 (국립국악원)",
                value=list(SAMPLE_FILES.keys())[0] if SAMPLE_FILES else None,
            )
            duration_slider = gr.Slider(
                minimum=5, maximum=30, value=15, step=5,
                label="생성 길이 (초)"
            )
            variation_slider = gr.Slider(
                minimum=0, maximum=4, value=0, step=1,
                label="Variation (다른 결과 생성)"
            )
            generate_btn = gr.Button("🎼 생성하기", variant="primary")

        with gr.Column():
            info_box = gr.Textbox(label="상태", lines=4)

    with gr.Row():
        ref_audio = gr.Audio(label="🎵 원본 (국립국악원)", type="filepath")
        gen_audio = gr.Audio(label="🤖 AI 생성음", type="filepath")

    generate_btn.click(
        fn=generate,
        inputs=[sample_dropdown, duration_slider, variation_slider],
        outputs=[ref_audio, gen_audio, info_box],
    )

    gr.Markdown("""
    ---
    **실험 구성**
    - 모델: `facebook/musicgen-melody` (Meta AudioCraft)
    - 방식: 참조 선율 기반 생성 (Melody Conditioning)
    - 프롬프트: 국악 전문 캡션 자동 적용
    """)

if __name__ == "__main__":
    demo.launch(share=True)
