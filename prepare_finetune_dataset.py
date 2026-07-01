"""
파인튜닝(C 실험) 데이터 준비.

전제: 4번 전처리 단계 산출물이 아래 구조로 이미 존재한다고 가정합니다.
    data/train/*.wav + data/train/*.json   (파일별 캡션 JSON, RFP 문서 5번 형식과 동일)
    data/valid/*.wav + data/valid/*.json
    data/test/*.wav  + data/test/*.json

이 스크립트는 그 개별 JSON들을 모아서 audiocraft AudioDataset이 기대하는
egs 매니페스트(jsonl, 한 줄=한 샘플) 형태로 변환합니다.
audiocraft는 오디오 파일과 "같은 경로"에 .json이 있는 것을 기본으로 기대하지만,
학습 진입점(dora grid)에서는 train/valid/test 셋 목록을 담은 egs 파일이 필요합니다.

실행:
    python scripts/prepare_finetune_dataset.py --data_root data --out_dir egs/gugak
"""
import argparse
import json
from pathlib import Path


def build_split(split_dir: Path, out_path: Path):
    records = []
    wav_files = sorted(split_dir.glob("*.wav"))
    missing_json = []

    for wav_path in wav_files:
        json_path = wav_path.with_suffix(".json")
        if not json_path.exists():
            missing_json.append(wav_path.name)
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        # audiocraft AudioDataset이 요구하는 최소 필드 + 국악 메타데이터는 그대로 보존
        record = {
            "path": str(wav_path.resolve()),
            "duration": meta.get("duration"),
            "sample_rate": meta.get("sample_rate", 32000),
            "description": meta.get("caption"),
            # 아래는 audiocraft 표준 필드는 아니지만, 평가/분석 단계에서 그대로 활용
            "instrument": meta.get("instrument"),
            "jangdan": meta.get("jangdan"),
            "genre": meta.get("genre"),
            "expression": meta.get("expression", []),
        }
        records.append(record)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return len(records), missing_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data", help="train/valid/test 하위 폴더를 담은 루트")
    parser.add_argument("--out_dir", default="egs/gugak", help="egs jsonl 출력 경로")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)

    for split in ["train", "valid", "test"]:
        split_dir = data_root / split
        if not split_dir.exists():
            print(f"[skip] {split_dir} 없음 -> 4번 전처리 스크립트 산출물을 이 경로에 먼저 배치하세요.")
            continue

        out_path = out_dir / split / "data.jsonl"
        n, missing = build_split(split_dir, out_path)
        print(f"[{split}] {n}건 기록 -> {out_path}")
        if missing:
            print(f"[{split}] 캡션 JSON 누락 {len(missing)}건 (건너뜀): {missing[:5]}{' ...' if len(missing) > 5 else ''}")


if __name__ == "__main__":
    main()
