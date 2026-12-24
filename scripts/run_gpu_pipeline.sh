#!/usr/bin/env bash
# End-to-end Phase 2 GPU pipeline for Sutram (16 GB Kaggle T4 / RunPod / Jarvislabs)
set -euo pipefail

RUN_NAME="${RUN_NAME:-sutram-4b-v1}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-2e-4}"
HUB_MODEL_ID="${HUB_MODEL_ID:-Harigovind777/Sutram-4B}"
PUSH_TO_HUB="${PUSH_TO_HUB:-0}"

echo "=== [1/7] GPU & Environment Preflight ==="
python --version
nvidia-smi
python -c "
import torch
print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} ({p.total_memory / 1e9:.2f} GB) | bf16={torch.cuda.is_bf16_supported()}')
"

echo "=== [2/7] Prepare & Validate Datasets (Zero-Leakage Gate) ==="
python -m src.dataset prepare \
  --input-file data/raw/manglish_seed.jsonl data/raw/manglish_extra.jsonl \
  --output-dir data/processed \
  --gold-eval data/gold_eval.jsonl \
  --val-ratio 0.10 \
  --seed 42 \
  --augment-train-variants 2

python -m src.dataset validate \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --eval-file data/gold_eval.jsonl \
  --stress-file data/stress_long.jsonl

echo "=== [3/7] Baseline Evaluation (Vanilla Raw & Wrapper-Only) ==="
python -m src.eval \
  --eval-file data/gold_eval.jsonl \
  --stress-file data/stress_long.jsonl \
  --load-in-4bit \
  --tag vanilla-raw \
  --output-json logs/eval_baseline_raw.json

python -m src.eval \
  --eval-file data/gold_eval.jsonl \
  --stress-file data/stress_long.jsonl \
  --load-in-4bit \
  --use-wrapper \
  --tag vanilla-wrapper \
  --output-json logs/eval_baseline_wrapper.json

echo "=== [4/7] Mandatory 2-Step QLoRA Dry Run ==="
python -m src.train_qlora \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --gold-eval data/gold_eval.jsonl \
  --run-name "${RUN_NAME}-dryrun" \
  --dry-run

echo "=== [5/7] Full 4-Bit QLoRA Training (${RUN_NAME}) ==="
TRAIN_ARGS=(
  --train-file data/processed/train.jsonl
  --val-file data/processed/val.jsonl
  --gold-eval data/gold_eval.jsonl
  --run-name "${RUN_NAME}"
  --epochs "${EPOCHS}"
  --learning-rate "${LR}"
  --lora-r 16
  --lora-alpha 32
  --seed 42
)
if [[ "${PUSH_TO_HUB}" == "1" ]]; then
  TRAIN_ARGS+=(--push-to-hub --hub-model-id "${HUB_MODEL_ID}")
fi
python -m src.train_qlora "${TRAIN_ARGS[@]}"

echo "=== [6/7] Adapted Evaluation (Sutram-4B + Anti-Loop Wrapper) ==="
python -m src.eval \
  --adapter "checkpoints/${RUN_NAME}/final_adapter" \
  --eval-file data/gold_eval.jsonl \
  --stress-file data/stress_long.jsonl \
  --load-in-4bit \
  --use-wrapper \
  --tag sutram-4b-wrapper \
  --output-json logs/eval_sutram_4b.json

echo "=== [7/7] Before vs. After Markdown Comparison ==="
python -m src.eval --compare logs/eval_baseline_raw.json logs/eval_sutram_4b.json
echo ""
python -m src.eval --compare logs/eval_baseline_wrapper.json logs/eval_sutram_4b.json
