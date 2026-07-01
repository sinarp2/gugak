"""
A/B/C manifest.jsonl 세 개를 하나로 합쳐 비교표(long-format CSV)를 만듭니다.
같은 prompt_id가 세 실험에 걸쳐 나란히 보이도록 정렬 -> 전문가 블라인드 평가지 제작,
Zero-shot 대비 개선율 계산(7번 단계) 모두 이 파일 하나로 처리 가능.

실행:
    python scripts/merge_manifests.py --out outputs/comparison_table.csv
"""
import argparse
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ["A_zeroshot", "B_prompt", "C_finetuned"]


def load_manifest(exp_name):
    path = REPO_ROOT / "outputs" / exp_name / "manifest.jsonl"
    if not path.exists():
        print(f"[skip] {path} 없음 (해당 실험 아직 미실행)")
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/comparison_table.csv")
    args = parser.parse_args()

    all_records = []
    for exp in EXPERIMENTS:
        all_records.extend(load_manifest(exp))

    if not all_records:
        print("합칠 manifest가 없습니다. 먼저 exp_A/B/C를 실행하세요.")
        return

    # 블라인드 평가를 위해 audio_path만 노출하고, 어떤 실험/모델인지는 별도 키로 감춰서
    # 평가자에게는 랜덤화된 익명 ID로 배포하는 것을 권장 (평가 스크립트에서 별도 처리)
    fieldnames = [
        "prompt_id", "experiment", "instrument", "jangdan", "variation",
        "text_prompt", "model_or_checkpoint", "duration_sec", "gen_time_sec",
        "audio_path",
    ]

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_records:
            writer.writerow({
                "prompt_id": r.get("prompt_id"),
                "experiment": r.get("experiment"),
                "instrument": r.get("instrument"),
                "jangdan": r.get("jangdan"),
                "variation": r.get("variation"),
                "text_prompt": r.get("text_prompt"),
                "model_or_checkpoint": r.get("model") or r.get("checkpoint"),
                "duration_sec": r.get("duration_sec"),
                "gen_time_sec": r.get("gen_time_sec"),
                "audio_path": r.get("audio_path"),
            })

    print(f"합쳐진 비교표 -> {out_path} ({len(all_records)}행)")
    print("다음 단계(7번, 평가 도구)에서 이 CSV를 입력으로 MOS/전문가 평가 설문지를 생성하면 됩니다.")


if __name__ == "__main__":
    main()
