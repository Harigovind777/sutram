---
name: sutram-train
description: End-to-end GPU training and evaluation workflow for Sutram (ml-Latn Manglish-to-English QLoRA adapter on sarvamai/sarvam-translate). Covers environment/GPU preflight, JSONL schema & zero-leakage validation, 2-step dry run, full training or evaluation, and Markdown benchmark reporting.
---

# Sutram Training & Evaluation Skill (`sutram-train`)

Use this workflow whenever preparing datasets, running baseline/adapted evaluations, or executing 4-bit QLoRA fine-tuning for **Sutram** (`Sutram-4B`, **Malayalam-English `ml-Latn` Manglish** -> English on `sarvamai/sarvam-translate`).

## Safety Rules
- Never modify `data/raw/`, `data/gold_eval.jsonl`, or `data/stress_long.jsonl`.
- Always use the exact system prompt `"Translate the following text to English."` (`src.SYSTEM_PROMPT`).
- Load `sarvamai/sarvam-translate` with `AutoModelForCausalLM` + `AutoTokenizer` (never `pipeline("translation")`).
- Halt immediately if zero-leakage validation fails.

---

## Step 1: Environment & GPU Preflight
Verify Python (`>=3.11`), virtual environment, GPU VRAM (target: 16 GB T4 or better), and precision support (`fp16` on T4/Turing, `bf16` on Ampere+):

```bash
python --version
nvidia-smi
python -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print('GPU:', props.name, f'{props.total_memory / 1e9:.2f} GB')
    print('BF16 supported:', torch.cuda.is_bf16_supported())
"
```

If pushing `Sutram-4B` to Hugging Face Hub, also verify authentication:
```bash
huggingface-cli whoami
```

---

## Step 2: JSONL Schema & Zero-Leakage Validation
Prepare (if starting from raw pairs in `data/raw/`) and validate all JSONL files before touching GPU compute:

```bash
# Optional: format & split raw pairs into data/processed/{train,val}.jsonl (read-only on data/raw/)
python -m src.dataset prepare \
  --input-file data/raw/pairs.jsonl \
  --output-dir data/processed \
  --gold-eval data/gold_eval.jsonl \
  --val-ratio 0.1 \
  --seed 42

# Mandatory gate: validate schemas & assert zero exact/normalized leakage against gold_eval.jsonl
python -m src.dataset validate \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --eval-file data/gold_eval.jsonl \
  --stress-file data/stress_long.jsonl
```

Confirm exit code `0` with zero leakage errors before proceeding.

---

## Step 3: 2-Step Dry Run (Mandatory Before Full Training)
Run a 2-step QLoRA smoke test to confirm 4-bit NF4 loading, Gemma-3 target modules, VRAM fit (<16 GB), tokenization, loss descent, and CSV metric logging:

```bash
python -m src.train_qlora \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --gold-eval data/gold_eval.jsonl \
  --run-name sutram-dry-run \
  --dry-run
```

Verify:
- Peak VRAM stays safely below 16 GB.
- `logs/metrics.csv` is written with valid finite losses (no `NaN`/`Inf`).
- No tokenizer or chat-template warnings appear.

---

## Step 4: Full Training or Evaluation

### 4A. Baseline Evaluation (Vanilla `sarvamai/sarvam-translate`)
Run vanilla baseline (no wrapper) and wrapper-only baseline:

```bash
# Raw baseline (no anti-loop wrapper)
python -m src.eval \
  --eval-file data/gold_eval.jsonl \
  --stress-file data/stress_long.jsonl \
  --output-json logs/eval_baseline_raw.json

# Anti-loop wrapper baseline (no LoRA adapter)
python -m src.eval \
  --eval-file data/gold_eval.jsonl \
  --stress-file data/stress_long.jsonl \
  --use-wrapper \
  --output-json logs/eval_baseline_wrapper.json
```

### 4B. Full 4-Bit QLoRA Fine-Tuning (`Sutram-4B`)
```bash
python -m src.train_qlora \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --gold-eval data/gold_eval.jsonl \
  --run-name sutram-4b-v1 \
  --epochs 3 \
  --learning-rate 2e-4 \
  --lora-r 16 \
  --lora-alpha 32 \
  --seed 42
```

Add `--push-to-hub --hub-model-id Harigovind777/Sutram-4B` only when ready to publish (ensure the Hugging Face model card carries the **GPL-3.0** license notice matching `sarvamai/sarvam-translate`).

### 4C. Adapted Evaluation (Anti-Loop Wrapper + `Sutram-4B`)
```bash
python -m src.eval \
  --adapter checkpoints/sutram-4b-v1/final_adapter \
  --eval-file data/gold_eval.jsonl \
  --stress-file data/stress_long.jsonl \
  --use-wrapper \
  --output-json logs/eval_sutram_4b.json
```

---

## Step 5: Generate Markdown Summary Table
Produce a Before-vs-After Markdown report covering overall and per-category (`kerala_slang`, `vowel_drops`, `sarcasm`, `code_switching`, `idioms_and_mixed`, `stress_long`) **chrF++**, **BLEU**, and **Repetition Loop Rate (%)**:

```bash
python -m src.eval \
  --compare logs/eval_baseline_raw.json logs/eval_sutram_4b.json
```

Record the final table in `README.md` alongside hardware specs, training seed (`42`), and adapter size (<150 MB).
