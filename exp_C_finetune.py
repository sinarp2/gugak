"""
실험 C. Fine-tuning
목적: 국악 음원+캡션으로 파인튜닝된 체크포인트로 A/B와 '동일한 프롬프트'를 생성해
      데이터 구축 효과를 직접 비교한다. (A: generic prompt, B: gugak prompt + base model,
      C: gugak prompt + finetuned model)

사전 조건:
    1) prepare_finetune_dataset.py 로 egs/gugak/{train,valid,test} 생성
    2) audiocraft dora grid로 configs/gugak_finetune.yaml 기반 학습 실행
       (실행 예시는 해당 yaml 상단 주석 참고)
    3) 학습 완료 후 생성된 체크포인트 경로(sig 또는 .th 파일)를 --checkpoint 로 전달

실행 예:
    python scripts/exp_C_finetune.py --checkpoint /path/to/checkpoint.th --duration 15 --n_variations 3
"""
import argparse
from pathlib import Path

from common import (
    REPO_ROOT,
    load_prompt_set,
    save_generation,
    ManifestWriter,
    timed,
)

OUT_DIR = REPO_ROOT / "outputs" / "C_finetuned"


def load_finetuned_musicgen(checkpoint_path: str, device: str = None):
    """
    dora로 학습한 체크포인트(.th) 또는 dora sig를 로드.
    audiocraft의 MusicGen.get_pretrained는 로컬 체크포인트 디렉토리도 받을 수 있음
    (compression_state_dict.bin + state_dict.bin 구조, 또는 dora exported checkpoint).
    """
    import torch
    from audiocraft.models import MusicGen

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # checkpoint_path가 dora export 결과 디렉토리(예: exported/checkpoint.th 상위 폴더)라고 가정.
    # 단일 체크포인트 파일만 있는 경우 audiocraft 문서의 export 스크립트로
    # get_pretrained 호환 포맷으로 먼저 변환해야 함 (dora export 참고).
    model = MusicGen.get_pretrained(checkpoint_path, device=device)
    return model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True,
                    help="파인튜닝된 체크포인트 경로 (dora export 후 get_pretrained 호환 포맷)")
    p.add_argument("--duration", type=float, default=15.0)
    p.add_argument("--n_variations", type=int, default=3)
    p.add_argument("--top_k", type=int, default=250)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--cfg_coef", type=float, default=3.0)
    return p.parse_args()


def main():
    args = parse_args()
    prompts = load_prompt_set()

    print(f"[C] loading finetuned checkpoint: {args.checkpoint}")
    model = load_finetuned_musicgen(args.checkpoint)
    model.set_generation_params(
        duration=args.duration,
        top_k=args.top_k,
        temperature=args.temperature,
        cfg_coef=args.cfg_coef,
    )

    with ManifestWriter(OUT_DIR / "manifest.jsonl") as manifest:
        for item in prompts:
            # A/B와 동일 비교를 위해 B와 같은 국악 전문 캡션을 사용
            text_prompt = item["gugak_prompt"]
            for v in range(args.n_variations):
                stem = f"{item['id']}_v{v}"
                print(f"[C] generating {stem}: '{text_prompt}'")

                (wav,), elapsed = timed(
                    lambda: model.generate([text_prompt], progress=False)
                )
                out_path = save_generation(wav, model.sample_rate, OUT_DIR, stem)

                manifest.write({
                    "experiment": "C_finetuned",
                    "prompt_id": item["id"],
                    "instrument": item["instrument"],
                    "jangdan": item["jangdan"],
                    "variation": v,
                    "text_prompt": text_prompt,
                    "checkpoint": args.checkpoint,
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

    print(f"[C] done. manifest -> {OUT_DIR / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
