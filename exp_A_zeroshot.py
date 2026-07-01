"""
실험 A. Zero-shot
목적: 기존 MusicGen을 아무 수정 없이, "국악 지식이 없는 일반적인" 프롬프트로 돌려서
      국악 표현의 한계선(baseline)을 확인한다.
      -> prompt_set.json의 'generic_prompt' 필드를 사용 (예: "traditional flute music, slow, calm")

실행 예:
    python scripts/exp_A_zeroshot.py --model facebook/musicgen-medium --duration 15 --n_variations 3

출력:
    outputs/A_zeroshot/<prompt_id>_<variation>.wav
    outputs/A_zeroshot/manifest.jsonl   <- 7번(평가) 단계 입력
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

OUT_DIR = REPO_ROOT / "outputs" / "A_zeroshot"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=env_model_name("facebook/musicgen-medium"),
                    help="facebook/musicgen-small|medium|melody|large")
    p.add_argument("--duration", type=float, default=15.0, help="생성 길이(초). RFP 샘플 평균과 동일하게 15초 기본값")
    p.add_argument("--n_variations", type=int, default=3, help="프롬프트당 생성 반복 수 (시드 다양성 확보)")
    p.add_argument("--top_k", type=int, default=250)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--cfg_coef", type=float, default=3.0)
    return p.parse_args()


def main():
    args = parse_args()
    prompts = load_prompt_set()

    print(f"[A] loading model: {args.model}")
    model = load_musicgen(args.model)
    model.set_generation_params(
        duration=args.duration,
        top_k=args.top_k,
        temperature=args.temperature,
        cfg_coef=args.cfg_coef,
    )

    with ManifestWriter(OUT_DIR / "manifest.jsonl") as manifest:
        for item in prompts:
            text_prompt = item["generic_prompt"]
            for v in range(args.n_variations):
                stem = f"{item['id']}_v{v}"
                print(f"[A] generating {stem}: '{text_prompt}'")

                (wav,), elapsed = timed(
                    lambda: model.generate([text_prompt], progress=False)
                )
                out_path = save_generation(
                    wav, model.sample_rate, OUT_DIR, stem
                )

                manifest.write({
                    "experiment": "A_zeroshot",
                    "prompt_id": item["id"],
                    "instrument": item["instrument"],
                    "jangdan": item["jangdan"],
                    "variation": v,
                    "text_prompt": text_prompt,
                    "model": args.model,
                    "duration_sec": args.duration,
                    "gen_time_sec": round(elapsed, 2),
                    "audio_path": out_path,
                    # 7번 평가 스크립트가 채울 필드 (사전 자리 확보)
                    "eval": {
                        "instrument_id_score": None,
                        "jangdan_fit": None,
                        "mos_naturalness": None,
                        "clap_similarity_to_reference": None,
                        "prompt_fidelity": None,
                        "copyright_flag": None,
                    },
                })

    print(f"[A] done. manifest -> {OUT_DIR / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
