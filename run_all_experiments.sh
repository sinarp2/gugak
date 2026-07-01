#!/usr/bin/env bash
# A/B/C 3단계 실험을 순서대로 실행.
# 사용 전: audiocraft 설치 + GPU 환경 필요 (README.md 참고)
#
# 사용법:
#   bash scripts/run_all_experiments.sh <finetuned_checkpoint_path>
#
# C 단계 체크포인트가 아직 없다면 A, B만 실행:
#   bash scripts/run_all_experiments.sh

set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${MUSICGEN_MODEL:-facebook/musicgen-medium}
DURATION=${DURATION:-15}
N_VAR=${N_VARIATIONS:-3}
CHECKPOINT=${1:-}

echo "=================================================="
echo " 실험 A: Zero-shot (model=$MODEL)"
echo "=================================================="
python scripts/exp_A_zeroshot.py --model "$MODEL" --duration "$DURATION" --n_variations "$N_VAR"

echo "=================================================="
echo " 실험 B: Caption-only (model=$MODEL)"
echo "=================================================="
python scripts/exp_B_prompt.py --model "$MODEL" --duration "$DURATION" --n_variations "$N_VAR"

if [ -n "$CHECKPOINT" ]; then
  echo "=================================================="
  echo " 실험 C: Fine-tuned (checkpoint=$CHECKPOINT)"
  echo "=================================================="
  python scripts/exp_C_finetune.py --checkpoint "$CHECKPOINT" --duration "$DURATION" --n_variations "$N_VAR"
else
  echo "[안내] 체크포인트 인자가 없어 실험 C는 건너뜁니다."
  echo "       파인튜닝 완료 후: bash scripts/run_all_experiments.sh /path/to/checkpoint"
fi

echo "=================================================="
echo " 전체 완료. 결과 매니페스트:"
echo "   outputs/A_zeroshot/manifest.jsonl"
echo "   outputs/B_prompt/manifest.jsonl"
[ -n "$CHECKPOINT" ] && echo "   outputs/C_finetuned/manifest.jsonl"
echo "=================================================="
