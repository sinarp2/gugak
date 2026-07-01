# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 프로젝트 개요

국악 음악 생성을 위한 MusicGen PoC. Meta의 [audiocraft](https://github.com/facebookresearch/audiocraft) 위에서 세 가지 실험(A/B/C)을 통해 Zero-shot → 프롬프트 정교화 → 파인튜닝 순서로 성능을 비교한다.

## 환경 설치

```bash
pip install 'torch==2.1.0'
pip install -U audiocraft torchaudio
sudo apt-get install ffmpeg   # 또는 conda install "ffmpeg<5" -c conda-forge
```

GPU 16GB 이상 권장 (medium 모델). `MUSICGEN_MODEL` 환경변수로 기본 모델명을 재정의할 수 있다.

## 실험 실행 명령

```bash
# 실험 A (Zero-shot baseline)
python exp_A_zeroshot.py --model facebook/musicgen-medium --duration 15 --n_variations 3

# 실험 B (국악 전문 캡션)
python exp_B_prompt.py --model facebook/musicgen-medium --duration 15 --n_variations 3

# 실험 B — melody 모델 + 참조 선율 사용 시
python exp_B_prompt.py --model facebook/musicgen-melody --melody_ref_dir path/to/reference_melodies

# 실험 C (파인튜닝 체크포인트 사용)
python exp_C_finetune.py --checkpoint /path/to/exported_checkpoint --duration 15 --n_variations 3

# A→B→C 일괄 실행
bash run_all_experiments.sh [/path/to/checkpoint]

# 파인튜닝 데이터셋 준비 (data/train|valid|test/*.wav+*.json 존재 전제)
python prepare_finetune_dataset.py --data_root data --out_dir egs/gugak

# 결과 취합 (평가 단계 입력)
python merge_manifests.py --out outputs/comparison_table.csv
```

## 아키텍처

```
common.py                  # 세 실험 스크립트가 공유하는 유틸리티
prompt_set.json            # 10개 프롬프트 (악기×장단 조합), generic/gugak 두 버전의 캡션 포함
gugak_finetune.yaml        # audiocraft dora 하이퍼파라미터 오버라이드 (lr=1e-5, epoch=50)

exp_A_zeroshot.py          # generic_prompt 사용, outputs/A_zeroshot/
exp_B_prompt.py            # gugak_prompt 사용, outputs/B_prompt/ (melody 컨디셔닝 옵션)
exp_C_finetune.py          # 파인튜닝 체크포인트 + gugak_prompt, outputs/C_finetune/
prepare_finetune_dataset.py # data/{train,valid,test}/*.{wav,json} → egs/gugak/*/data.jsonl
merge_manifests.py         # A/B/C manifest.jsonl → outputs/comparison_table.csv
```

**데이터 흐름:** `prompt_set.json` → 각 실험 스크립트 → `outputs/<실험>/manifest.jsonl` (생성 WAV 경로 + 평가 필드 포함) → `merge_manifests.py` → `comparison_table.csv` → 7번 평가 단계.

**`ManifestWriter`(common.py):** 생성 1건당 JSONL 한 줄 기록. `eval.*` 필드(instrument_id_score, jangdan_fit, mos_naturalness, clap_similarity_to_reference 등)는 자리만 잡아두고 7번 평가 스크립트에서 채운다.

**파인튜닝 흐름:** `prepare_finetune_dataset.py`로 egs 매니페스트 생성 → audiocraft 레포 루트에서 `dora run` + `gugak_finetune.yaml` 적용 → dora export로 `get_pretrained()` 호환 체크포인트 → `exp_C_finetune.py`에 `--checkpoint` 전달.

## 주요 설정값

- **학습 데이터 규모:** ~1,500건 (약 6.25시간)
- **segment_duration:** 15초 (RFP 샘플 평균과 통일 — 변경 시 실험 스크립트의 `--duration`도 함께 맞춰야 함)
- **batch_size:** 4 (16GB GPU 기준), OOM 시 2로 낮추고 gradient accumulation 고려
- **melody 참조 파일 규칙:** `<melody_ref_dir>/<prompt_id>.wav` 형식으로 배치
