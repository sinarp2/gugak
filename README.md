# 국악 MusicGen PoC — A/B/C 실험 실행 가이드

문서 6번 "실험 설계"에 대응하는 실행 코드입니다.

| 실험 | 스크립트 | 모델 | 프롬프트 |
|---|---|---|---|
| A. Zero-shot | `scripts/exp_A_zeroshot.py` | 사전학습 MusicGen 그대로 | 국악 지식 없는 일반 프롬프트 (`generic_prompt`) |
| B. Caption-only | `scripts/exp_B_prompt.py` | 사전학습 MusicGen 그대로 | 국악 전문 캡션 (`gugak_prompt`) |
| C. Fine-tuning | `scripts/exp_C_finetune.py` | 국악 데이터로 파인튜닝된 체크포인트 | 국악 전문 캡션 (B와 동일, 모델만 다름) |

세 실험 모두 `configs/prompt_set.json`의 **같은 10개 prompt_id**를 사용하므로,
악기×장단 조합별로 A/B/C를 나란히 비교할 수 있습니다.

## 0. 환경 설치

```bash
pip install 'torch==2.1.0'
pip install -U audiocraft
# 또는 최신 개발버전: pip install -U git+https://git@github.com/facebookresearch/audiocraft#egg=audiocraft
sudo apt-get install ffmpeg   # 또는 conda install "ffmpeg<5" -c conda-forge
```

GPU 16GB 이상 권장 (medium 모델 기준). small 모델은 더 작은 GPU에서도 동작합니다.

## 1. 실험 A, B 실행 (파인튜닝 이전 — 바로 실행 가능)

```bash
cd gugak_musicgen_poc
python scripts/exp_A_zeroshot.py --model facebook/musicgen-medium --duration 15 --n_variations 3
python scripts/exp_B_prompt.py   --model facebook/musicgen-medium --duration 15 --n_variations 3
```

- `--n_variations`: 프롬프트당 생성 반복 수 (기본 3 — 시드 편차를 평가에 반영하기 위함)
- `--duration`: 생성 길이(초). RFP 샘플 평균(15초)과 통일
- musicgen-melody로 멜로디 컨디셔닝까지 검증하려면:
  ```bash
  python scripts/exp_B_prompt.py --model facebook/musicgen-melody \
      --melody_ref_dir path/to/reference_melodies
  ```
  (`reference_melodies/<prompt_id>.wav` 형식으로 국악 원본 선율 일부를 넣으면 멜로디 조건화 결과까지 비교 가능)

결과: `outputs/A_zeroshot/*.wav`, `outputs/B_prompt/*.wav` + 각 폴더의 `manifest.jsonl`

## 2. 파인튜닝 데이터 준비 (4번 전처리 산출물 필요)

4번 전처리 단계 산출물(`data/train/*.wav` + `data/train/*.json` 등)이 이미 있다는 전제로:

```bash
python scripts/prepare_finetune_dataset.py --data_root data --out_dir egs/gugak
```

→ `egs/gugak/{train,valid,test}/data.jsonl` 생성 (audiocraft 학습 진입점이 요구하는 매니페스트 형식)

## 3. 파인튜닝 실행 (audiocraft 레포 clone 필요)

```bash
git clone https://github.com/facebookresearch/audiocraft
cd audiocraft
pip install -e '.[wm]'

dora run solver=musicgen/musicgen_base_32khz \
  model/lm/model_scale=medium \
  continue_from=//pretrained/facebook/musicgen-medium \
  conditioner=text2music \
  +path_to_config=<이 프로젝트 경로>/configs/gugak_finetune.yaml
```

`configs/gugak_finetune.yaml`에 학습률(1e-5), epoch(50), batch_size(4) 등 PoC 규모(학습 1,500건)에 맞춘
보수적 하이퍼파라미터가 미리 설정되어 있습니다. GPU 메모리 부족 시 `dataset.batch_size`를 2로 낮추세요.

학습 완료 후 dora export로 `get_pretrained()` 호환 체크포인트를 만드세요 (audiocraft 문서의 export 가이드 참고).

## 4. 실험 C 실행 (파인튜닝 완료 후)

```bash
python scripts/exp_C_finetune.py --checkpoint /path/to/exported_checkpoint --duration 15 --n_variations 3
```

## 5. 전체 한 번에 (A→B→C)

```bash
bash scripts/run_all_experiments.sh                      # C 체크포인트 없으면 A, B만
bash scripts/run_all_experiments.sh /path/to/checkpoint   # A, B, C 모두
```

## 6. 결과 취합 → 7번(평가) 단계로 연결

```bash
python scripts/merge_manifests.py --out outputs/comparison_table.csv
```

`outputs/comparison_table.csv`에 prompt_id별로 A/B/C 세 결과가 정렬되어 나옵니다.
이 파일이 다음 단계(평가지표: MOS, CLAP 유사도, 전문가 블라인드 평가) 스크립트의 입력이 됩니다.

## 7. 국립국악원 메타데이터 표준 코드 체계

국립국악원 공공데이터 및 문화 데이터 표준 분류 체계에서 사용하는 파일명/메타데이터 코딩 규칙입니다.

### 장단(Jangdan) 코드 — J 계열

| 코드 | 장단명 | 비고 |
|------|--------|------|
| JA | 자진모리 (Jajinmori) | 빠른 4박 |
| JG | 굿거리 (Gutgeori) | 중간 4박 |
| JW | 휘모리 (Hwimori) | 매우 빠른 4박 |
| JM | 중모리 (Jungmori) | 중간 12박 |
| JJ | 중중모리 (Jungjungmori) | 빠른 12박 |
| JY | 진양조 (Jinyangjo) | 가장 느린 6박 |
| JS | 세마치 (Semachi) | 3박 |

### 파일명 규칙

```
Gayageum_Sanjo_JA_01.wav
│         │     │  └── 트랙/샘플 번호
│         │     └───── 장단 코드
│         └─────────── 악곡 분류 (산조 등)
└───────────────────── 악기명 (영문)
```

### 현재 프로젝트와의 관계

`prompt_set.json`의 id 필드(`gayageum_jajinmori_01`)는 이 표준과 동일한 정보를 담고 있으나
형식이 다릅니다. 향후 국립국악원 공공데이터와 연동하거나 실제 음원 샘플을 내려받아 사용할 경우
파일명이 위 규칙을 따르므로 매핑 시 참고하세요.

---

## 안전성(원본 유사도) 체크 관련 메모

`manifest.jsonl`의 `eval.clap_similarity_to_reference`, `eval.copyright_flag` 필드는
7번 평가 단계에서 채워지도록 자리만 만들어 두었습니다. CLAP 임베딩 유사도 계산 및
전문가 검수 워크플로는 다음 단계(평가 도구/리포트 양식)에서 함께 구현하는 것을 권장합니다.
