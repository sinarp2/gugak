"""
실험 B. Caption-only (프롬프트 정교화)
목적: 모델 가중치는 그대로 두고, 국악 전문 캡션(5번 단계 캡션 가이드 기반)만 적용했을 때
      결과가 얼마나 개선되는지 확인한다. -> A와 동일 프롬프트 id, 'gugak_prompt' 필드 사용.
      A와 1:1 비교가 목적이므로 시드/파라미터를 A와 최대한 동일하게 유지한다.

실행 예:
    python scripts/exp_B_prompt.py --model facebook/musicgen-medium --duration 15 --n_variations 3

출력:
    outputs/B_prompt/<prompt_id>_<variation>.wav
    outputs/B_prompt/manifest.jsonl
"""
import argparse
from pathlib import Path

from common import (
    REPO_ROOT,
    load_prompt_set,
    load_musicgen,
    save_generation,
    ManifestWriter,
    timed,
    env_model_name,
)

OUT_DIR = REPO_ROOT / "outputs" / "B_prompt"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=env_model_name("facebook/musicgen-medium"))
    p.add_argument("--duration", type=float, default=15.0)
    p.add_argument("--n_variations", type=int, default=3)
    p.add_argument("--top_k", type=int, default=250)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--cfg_coef", type=float, default=3.0)
    p.add_argument("--melody_ref_dir", default=None,
                    help="(선택) musicgen-melody 사용 시, prompt_id별 참조 국악 선율 wav가 있는 폴더. "
                         "파일명은 <prompt_id>.wav 로 매칭.")
    return p.parse_args()


def maybe_load_melody(melody_ref_dir, prompt_id):
    if melody_ref_dir is None:
        return None
    import torchaudio
    wav_path = Path(melody_ref_dir) / f"{prompt_id}.wav"
    if not wav_path.exists():
        return None
    melody, sr = torchaudio.load(str(wav_path))
    return melody, sr


def main():
    args = parse_args()
    prompts = load_prompt_set()

    print(f"[B] loading model: {args.model}")
    model = load_musicgen(args.model)
    model.set_generation_params(
        duration=args.duration,
        top_k=args.top_k,
        temperature=args.temperature,
        cfg_coef=args.cfg_coef,
    )

    is_melody_model = "melody" in args.model

    with ManifestWriter(OUT_DIR / "manifest.jsonl") as manifest:
        for item in prompts:
            text_prompt = item["gugak_prompt"]
            melody_input = None
            if is_melody_model and args.melody_ref_dir:
                melody_input = maybe_load_melody(args.melody_ref_dir, item["id"])

            for v in range(args.n_variations):
                stem = f"{item['id']}_v{v}"
                print(f"[B] generating {stem}: '{text_prompt}'"
                      f"{' (+melody ref)' if melody_input else ''}")

                if melody_input is not None:
                    melody, sr = melody_input
                    (wav,), elapsed = timed(
                        lambda: model.generate_with_chroma(
                            [text_prompt], melody[None], sr, progress=False
                        )
                    )
                else:
                    (wav,), elapsed = timed(
                        lambda: model.generate([text_prompt], progress=False)
                    )

                out_path = save_generation(wav, model.sample_rate, OUT_DIR, stem)

                manifest.write({
                    "experiment": "B_prompt",
                    "prompt_id": item["id"],
                    "instrument": item["instrument"],
                    "jangdan": item["jangdan"],
                    "variation": v,
                    "text_prompt": text_prompt,
                    "used_melody_reference": melody_input is not None,
                    "model": args.model,
                    "duration_sec": args.duration,
                    "gen_time_sec": round(elapsed, 2),
                    "audio_path": out_path,
                    "eval": {
                        "instrument_id_score": None,
                        "jangdan_fit": None,
                        "mos_naturalness": None,
                        "clap_similarity_to_reference": None,
                        "prompt_fidelity": None,
                        "copyright_flag": None,
                    },
                })

    print(f"[B] done. manifest -> {OUT_DIR / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
