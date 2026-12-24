# AGENTS.md — Engineering Rules for Sutram

This repository implements **Sutram** (`Harigovind777/sutram` | `Sutram-4B` Hugging Face LoRA adapter): an open-source, anti-loop **Malayalam-English (`ml-Latn` Manglish)** to English translation pipeline built on top of `sarvamai/sarvam-translate` (4B, Gemma-3 architecture).

All human contributors and coding agents must follow these rules.

## 1. Positioning & Disambiguation
- Always label the target variety explicitly as **Malayalam-English (`ml-Latn` Manglish)** — Romanized colloquial Malayalam mixed with English as used in Kerala.
- Never conflate this project with Malaysian English (which also uses the term "Manglish" in unrelated Hugging Face repositories).

## 2. Runtime, Environment & Reproducibility
- **Python version:** Require **Python >= 3.11** (Python 3.12 recommended locally and on GPU runners; Python 3.10 is EOL).
- **Isolated environment:** Always install dependencies inside a local `.venv` (never pollute system/global Python).
- **PyTorch:** Target PyTorch `2.x` (`requirements.txt` for GPU training/inference; `requirements-dev.txt` for lightweight CPU testing).
- **Deterministic seed:** Default random seed is `42` (`DEFAULT_SEED = 42` in `src/__init__.py`). Propagate it consistently across `random`, `numpy`, `torch`, data splits, and noise augmentation.

## 3. Repository & Code Architecture
- Keep all reusable code inside the modular `src/` package:
  - `src/__init__.py` — shared constants (`SYSTEM_PROMPT`, `DEFAULT_MODEL_ID`, `DEFAULT_SEED`, `GOLD_CATEGORIES`).
  - `src/chunker.py` — tokenizer-aware semantic chunking and overlap-aware stitching.
  - `src/loop_detector.py` — n-gram repetition detection and anti-loop retry wrapper.
  - `src/noise_aug.py` — colloquial Kerala Manglish phonetic noise augmentation.
  - `src/dataset.py` — chat-template JSONL formatting, schema validation, and zero-leakage checks.
  - `src/train_qlora.py` — 16 GB T4-ready 4-bit QLoRA training pipeline.
  - `src/eval.py` — `sacrebleu` chrF++, BLEU, and Repetition Loop Rate evaluation + Markdown reporting.
  - `src/infer.py` — CLI and programmatic translation wrapper.
- **CPU-testable design:** Keep heavy GPU/ML imports (`torch`, `transformers`, `peft`, `trl`, `bitsandbytes`) lazy inside runtime functions so all unit tests and `--help` entrypoints run cleanly on CPU without downloading 4B model weights.

## 4. Data Immutability & Anti-Leakage Contract
- **NEVER mutate, overwrite, or auto-edit** files inside `data/raw/`, `data/gold_eval.jsonl`, or `data/stress_long.jsonl`.
- Treat `data/gold_eval.jsonl` and `data/stress_long.jsonl` as strictly read-only evaluation benchmarks.
- Write generated or processed splits only to `data/processed/` (or user-specified output paths).
- Always run `assert_zero_leakage()` from `src/dataset.py` before any training run to guarantee zero exact or normalized string overlap between train/val splits and `data/gold_eval.jsonl`.

## 5. Model Loading & Prompt Contract
- Load `sarvamai/sarvam-translate` directly using `AutoModelForCausalLM` + `AutoTokenizer` (with optional `peft.PeftModel` for LoRA adapters).
- **Do NOT use** legacy `transformers.pipeline("translation")`, which requires `transformers<5.0.0` and is incompatible with modern Gemma-3 causal translation templates.
- Always use the exact system prompt constant imported from `src/__init__.py`:
  ```python
  SYSTEM_PROMPT = "Translate the following text to English."
  ```
- When applying repetition penalties during local Hugging Face `.generate()`, apply `RepetitionPenaltyLogitsProcessor(penalty=..., prompt_ignore_length=prompt_len)` so code-switched English words, names, and numbers in the Manglish prompt are not penalized. Keep `no_repeat_ngram_size=0` on the initial attempt and enable it only on retries at a conservative value (`4` or `5`, never `2` or `3`).

## 6. Licensing Policy
- Standalone Python pipeline code in this repository is licensed under **MIT** (`LICENSE`).
- Fine-tuned LoRA adapter weights (`Sutram-4B`) derived from `sarvamai/sarvam-translate` must carry a **GPL-3.0** license notice matching the base model license.
