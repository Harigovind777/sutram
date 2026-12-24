# Sutram (സൂത്രം) — Anti-Loop Malayalam-English (`ml-Latn` Manglish) Translation Pipeline

> **Language Disambiguation:** **Sutram** targets **Malayalam-English (`ml-Latn` Manglish)** — colloquial Romanized Malayalam mixed with English as spoken and texted across Kerala. It is **not** Malaysian English (which also uses the term "Manglish" in unrelated Hugging Face repositories).

**Sutram** (`Harigovind777/sutram` | `Sutram-4B` Hugging Face LoRA adapter) turns `sarvamai/sarvam-translate` (4B, Gemma-3 architecture) from a formal Malayalam translator into a reliable, street-smart, anti-loop **Malayalam-English (`ml-Latn` Manglish) -> English** engine.

---

## Why Sutram?

Vanilla `sarvamai/sarvam-translate` excels at formal Malayalam script (`ml-Mlym`), but breaks in two real-world scenarios:

1. **Colloquial Kerala Manglish failure:** Real WhatsApp/spoken Manglish is full of dropped vowels (`njn`, `ipo`, `evde`), Kerala slang (`pani kitti`, `aake post aayi`, `verum thallu`), idioms (`vellam kudikkum`), sarcasm, and mid-sentence English code-switching.
2. **Repetition loops on long/tricky inputs:** Morphologically rich Malayalam expands heavily in BPE token count (~2,000 English tokens can expand to ~4,000 Malayalam tokens). Near or within `sarvamai/sarvam-translate`'s recommended 4K–8K total sequence window, long or mixed-script inputs can degenerate into repeating-token loops (see Hugging Face Discussions [#10](https://huggingface.co/sarvamai/sarvam-translate/discussions/10) and [#13](https://huggingface.co/sarvamai/sarvam-translate/discussions/13)).

### Two-Part Solution

```mermaid
flowchart LR
    A["Manglish / Malayalam Input<br/>(CLI, stdin, file, or future Whisper ASR)"] --> B["Semantic Chunker<br/>src/chunker.py<br/><= 1,800 input tokens + 1-sent overlap"]
    B --> C["Anti-Loop Retry Wrapper<br/>src/loop_detector.py<br/>N-gram detector + prompt-safe penalty ladder + sub-chunk fallback"]
    C --> D["sarvamai/sarvam-translate (4B)<br/>+ optional Sutram-4B QLoRA (<150 MB)"]
    D --> C
    C --> E["Fuzzy Overlap-Aware Stitcher"]
    E --> F["Natural English Output<br/>(text, JSON, or future Kokoro/Piper TTS)"]
```

1. **Code-Level Anti-Loop Inference Wrapper (MIT):**
   - `src/chunker.py`: Tokenizer-aware semantic chunker keeping inputs under `1,800` tokens with 1-sentence cross-chunk overlap and fuzzy boundary deduplication on merge.
   - `src/loop_detector.py`: Repeating n-gram loop detector + automatic retry ladder (`frequency_penalty` `0.5 -> 0.75 -> 1.0`, mapped for local Hugging Face `.generate()` via `RepetitionPenaltyLogitsProcessor(..., prompt_ignore_length=prompt_len)` so code-switched English prompt words aren't penalized, plus conservative `no_repeat_ngram_size` on retries only and progressive sub-chunk splitting).
2. **Lightweight `<150 MB` QLoRA Adapter — `Sutram-4B` (GPL-3.0):**
   - Fine-tuned on 4-bit NF4 QLoRA (16 GB Kaggle T4 friendly) using phonetic Kerala Manglish noise augmentation (`src/noise_aug.py`) and strict zero-leakage train/val/gold splits (`src/dataset.py`).

---

## Requirements & Setup

Requires **Python >= 3.11** (Python 3.12 recommended).

### Local CPU Development & Tests (No GPU / No Model Download)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -v
```

### Full GPU Environment (Kaggle T4 16 GB / RunPod / Jarvislabs)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quickstart

### Translate via CLI (Argument, Stdin, or File)
```bash
# Direct CLI text (base model + anti-loop wrapper)
python -m src.infer "machane innu aake post aayi, bus kittiyilla"

# With Sutram-4B LoRA adapter
python -m src.infer --adapter Harigovind777/Sutram-4B "njn ipo evdeya ennu areela, full pani kitti"

# From stdin
echo "avan verum thallu aanu bro" | python -m src.infer --adapter Harigovind777/Sutram-4B

# From file with JSON diagnostics
python -m src.infer --input-file chat_dump.txt --output-file translated.txt --json
```

### Python API (Ready for Voice / ASR + TTS Pipelines)
```python
from src.infer import SutramTranslator

translator = SutramTranslator(
    model_id="sarvamai/sarvam-translate",
    adapter_path="Harigovind777/Sutram-4B",  # Optional
)

result = translator.translate("njn ipo bus standil aanu, aake post aayi")
print(result.text)
# Plug into future voice pipelines: Whisper transcript -> translator.translate() -> Kokoro/Piper TTS
```

### Validate Data & Run 4-Bit QLoRA Fine-Tuning
```bash
# 1. Validate gold eval & stress test schemas (plus train/val zero-leakage check)
python -m src.dataset validate \
  --eval-file data/gold_eval.jsonl \
  --stress-file data/stress_long.jsonl

# 2. 2-step GPU dry run
python -m src.train_qlora \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --gold-eval data/gold_eval.jsonl \
  --dry-run

# 3. Full QLoRA training (16 GB T4 compatible)
python -m src.train_qlora \
  --train-file data/processed/train.jsonl \
  --val-file data/processed/val.jsonl \
  --gold-eval data/gold_eval.jsonl \
  --run-name sutram-4b-v1

# 4. Evaluate & generate Before-vs-After Markdown table
python -m src.eval --eval-file data/gold_eval.jsonl --stress-file data/stress_long.jsonl --output-json logs/baseline.json
python -m src.eval --adapter checkpoints/sutram-4b-v1/final_adapter --use-wrapper --eval-file data/gold_eval.jsonl --stress-file data/stress_long.jsonl --output-json logs/sutram.json
python -m src.eval --compare logs/baseline.json logs/sutram.json
```

---

## Benchmarks (Placeholders — Pending Phase 2 GPU Evaluation)

### Overall Results (`data/gold_eval.jsonl` + `data/stress_long.jsonl`)

| System | Gold chrF++ | Gold BLEU | Gold Loop Rate (%) | Long Stress Loop Rate (%) | Adapter Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sarvamai/sarvam-translate` (Vanilla) | *TBD* | *TBD* | *TBD* | *TBD* | — |
| `sarvamai/sarvam-translate` + Sutram Wrapper | *TBD* | *TBD* | *TBD* | **Target: 0.0%** | — |
| `Sutram-4B` (QLoRA + Sutram Wrapper) | *TBD* | *TBD* | **Target: 0.0%** | **Target: 0.0%** | `< 150 MB` |

### Per-Category Breakdown (`data/gold_eval.jsonl`)

| Category | Vanilla chrF++ | Sutram-4B chrF++ | Δ chrF++ | Vanilla BLEU | Sutram-4B BLEU | Loop Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `kerala_slang` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `vowel_drops` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `sarcasm` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `code_switching` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `idioms_and_mixed` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## Repository Layout

```text
sutram/
├── AGENTS.md                           # Engineering & data governance rules
├── .agents/skills/sutram-train/        # Repeatable GPU training & eval workflow skill
├── src/
│   ├── __init__.py                     # Canonical constants (SYSTEM_PROMPT, DEFAULT_SEED)
│   ├── chunker.py                      # Tokenizer-aware chunking & fuzzy overlap stitching
│   ├── loop_detector.py                # N-gram loop detection & prompt-safe retry wrapper
│   ├── noise_aug.py                    # Kerala Manglish phonetic noise augmentation
│   ├── dataset.py                      # Chat-template JSONL formatting & zero-leakage checks
│   ├── train_qlora.py                  # 16 GB T4 4-bit QLoRA trainer (PEFT + TRL)
│   ├── eval.py                         # chrF++, BLEU, Loop Rate & Markdown comparison tables
│   └── infer.py                        # CLI & Python wrapper (future ASR/TTS friendly)
├── data/
│   ├── gold_eval.jsonl                 # 5-category gold benchmark (read-only)
│   └── stress_long.jsonl               # Long mixed-script repetition stress test (read-only)
├── tests/
│   └── test_pipeline.py                # Offline CPU pytest suite
├── requirements.txt                    # Full GPU ML stack
├── requirements-dev.txt                # Lightweight CPU test stack
└── LICENSE                             # MIT license for pipeline code
```

---

## Licensing

- **Pipeline Code (`sutram` repo):** Licensed under the **MIT License** — see [LICENSE](LICENSE).
- **Fine-Tuned Adapter Weights (`Sutram-4B`):** Derived from [`sarvamai/sarvam-translate`](https://huggingface.co/sarvamai/sarvam-translate) and distributed under **GPL-3.0** to remain compliant with the base model license.
