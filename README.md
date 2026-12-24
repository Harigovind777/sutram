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
python -m src.infer --adapter HariGovind777/Sutram-4B "njn ipo evdeya ennu areela, full pani kitti"

# From stdin
echo "avan verum thallu aanu bro" | python -m src.infer --adapter HariGovind777/Sutram-4B

# From file with JSON diagnostics
python -m src.infer --input-file chat_dump.txt --output-file translated.txt --json
```

### Python API (Ready for Voice / ASR + TTS Pipelines)
```python
from src.infer import SutramTranslator

translator = SutramTranslator(
    model_id="sarvamai/sarvam-translate",
    adapter_path="HariGovind777/Sutram-4B",  # Optional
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

### One-Click Phase 2 GPU Pipeline (Kaggle T4 16 GB / RunPod / Jarvislabs)
- **Kaggle / Colab Notebook:** Open [notebooks/sutram_kaggle_t4.ipynb](notebooks/sutram_kaggle_t4.ipynb) with a free **GPU T4 (16 GB)** and click **Run All** to prepare splits, benchmark vanilla vs. wrapper vs. `Sutram-4B`, print Before-vs-After Markdown tables, and optionally publish `Sutram-4B` (with the GPL-3.0 [MODEL_CARD_SUTRAM_4B.md](MODEL_CARD_SUTRAM_4B.md)) to Hugging Face Hub.
- **RunPod / Jarvislabs CLI:**
  ```bash
  bash scripts/run_gpu_pipeline.sh
  ```

### Deploy Interactive Demo (Hugging Face Spaces / Gradio)
```bash
pip install gradio -r requirements.txt
SUTRAM_ADAPTER_ID=HariGovind777/Sutram-4B python app.py
```
To host on **Hugging Face Spaces**, create a Gradio Space (T4 Small or ZeroGPU), point it at this repo (`app.py`), and set the Space environment variable `SUTRAM_ADAPTER_ID=HariGovind777/Sutram-4B`.

---

## Benchmarks (Verified on Kaggle NVIDIA T4 16 GB)

Evaluated on our read-only **50-sentence gold Manglish benchmark** (`data/gold_eval.jsonl`, 10 per category, verified zero leakage) and **5 long mixed-script Malayalam + Manglish stress passages** (`data/stress_long.jsonl`), using `sacrebleu` chrF++, BLEU, and `src/loop_detector.py` Repetition Loop Rate.

### Overall Results (`data/gold_eval.jsonl` + `data/stress_long.jsonl`)

| System | Gold chrF++ | Gold BLEU | Gold Loop % | Long Stress chrF++ | Long Stress BLEU | Long Stress Loop % | LoRA Weight Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sarvamai/sarvam-translate` (Vanilla Raw) | 21.39 | 3.42 | 0.00% | 54.01 | 27.11 | 20.00% | — |
| `sarvamai/sarvam-translate` + Sutram Wrapper | 21.39 | 3.42 | 0.00% | 56.41 | 27.52 | **0.00%** | — |
| `Sutram-4B v1` (500 seed pairs, 3 ep) | 31.83 | 13.01 | 0.00% | 39.31 | 14.69 | **0.00%** | `125 MB` |
| **`Sutram-4B v2` (Samanantar + Slang + Replay)** | **37.33** (`+15.94`) | **19.77** (`5.8×`) | **0.00%** | **62.95** (`+8.94`) | **35.94** (`+8.83`) | **0.00%** | **`125 MB`** |

> **Win Rate (Zero Regressions):** On all 50 gold Manglish sentences, `Sutram-4B v2` achieves **44 wins / 6 ties / 0 regressions** vs. vanilla `sarvam-translate`, and **5/5 wins** across all 5 long mixed-script stress passages (including `stress-003`: `26.0` chrF++ with a repetition loop -> **`59.1`** chrF++ with `0.00%` loops).

### Per-Category Breakdown (`data/gold_eval.jsonl`)

| Category | Vanilla chrF++ | Sutram-4B v2 chrF++ | Δ chrF++ | Vanilla BLEU | Sutram-4B v2 BLEU | Loop Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `kerala_slang` | 16.12 | **30.58** | **+14.46** | 2.35 | **14.04** (`6.0×`) | 0.00% |
| `vowel_drops` | 13.98 | **35.56** | **+21.58** | 1.14 | **16.33** (`14.3×`) | 0.00% |
| `sarcasm` | 13.80 | **26.27** | **+12.47** | 1.21 | **7.35** (`6.1×`) | 0.00% |
| `code_switching` | 40.72 | **64.93** | **+24.21** | 8.28 | **47.09** (`5.7×`) | 0.00% |
| `idioms_and_mixed` | 19.98 | **28.05** | **+8.07** | 3.59 | **11.28** (`3.1×`) | 0.00% |

### Real Before vs. After Examples (`Sutram-4B v2`)

| Category | Manglish Input (`ml-Latn`) | Vanilla `sarvam-translate` | `Sutram-4B v2` |
| :--- | :--- | :--- | :--- |
| `kerala_slang` | *"Aliya, nammude plan aake scene contra aayi, ini vere vazhi nokkanam."* | *"Hey Alia, I'm so happy to see you! You look gorgeous in this outfit."* | **"Aliya, our plan went completely haywire; we need to rethink this whole thing."** |
| `kerala_slang` | *"Avasana nimisham avan enne thechu poyi, phone polum edukkunnilla."* | *"The posture is held for a breath, and then released."* | **"He left me hanging in the dark at the last minute and didn't even answer his phone."** |
| `sarcasm` | *"Nalla timing aanu bro, bill varunna nerathu thanne washroom-il poyi."* | *"Brother, the bill is coming, but I have to go to the washroom now."* | **"Great timing, bro—I went to the bathroom right before the bill arrived."** |
| `code_switching` | *"Deadline naale aanu, pakshe backend deployment ippozhum ready aayittilla bro."* | *"I'm feeling a bit of a growing sense of anxiety as we near the deadline for the new website design project."* | **"The deadline is tomorrow, though the backend deployment still isn't ready, bro."** |
| `code_switching` | *"Client call 4:30-nu reschedule cheyyamo? Enikku appol doctor appointment und."* | *"Client calls at 4:30 a.m. and asks if I can reschedule the doctor's appointment."* | **"Should I reschedule the client call to 4:30? I have a doctor's appointment then."** |
| `stress_long` | Multi-turn 10-message wedding WhatsApp thread (`stress-003`) | Degenerate character repetition loop (`26.0` chrF++, **loop=True**) | **Clean translation (`59.1` chrF++, `0.00%` loops)** |

---

## Repository Layout

```text
sutram/
├── AGENTS.md                           # Engineering & data governance rules
├── MODEL_CARD_SUTRAM_4B.md             # GPL-3.0 Hugging Face model card for Sutram-4B
├── app.py                              # Gradio web demo (Hugging Face Spaces ready)
├── .agents/skills/sutram-train/        # Repeatable GPU training & eval workflow skill
├── notebooks/
│   └── sutram_kaggle_t4.ipynb          # Turnkey 16 GB T4 train/eval/publish notebook
├── scripts/
│   ├── build_v2_dataset.py             # Samanantar translit + slang + multi-sentence replay builder
│   ├── pack_gpu_bundle.py              # Self-contained ZIP packager for Kaggle/Colab runners
│   ├── run_gpu_pipeline.sh             # End-to-end CLI GPU pipeline runner
│   └── update_benchmarks.py            # Generates Markdown benchmark tables from eval JSONs
├── src/
│   ├── __init__.py                     # Canonical constants (SYSTEM_PROMPT, DEFAULT_SEED)
│   ├── chunker.py                      # Tokenizer-aware chunking & fuzzy overlap stitching
│   ├── loop_detector.py                # N-gram loop detection & prompt-safe retry wrapper
│   ├── translit.py                     # Zero-diacritic Malayalam -> Kerala Manglish transliterator
│   ├── noise_aug.py                    # Kerala Manglish phonetic noise augmentation
│   ├── dataset.py                      # Chat-template JSONL formatting & zero-leakage checks
│   ├── train_qlora.py                  # 16 GB T4 4-bit QLoRA trainer (PEFT + TRL)
│   ├── eval.py                         # chrF++, BLEU, Loop Rate & Markdown comparison tables
│   └── infer.py                        # CLI & Python wrapper (future ASR/TTS friendly)
├── data/
│   ├── raw/manglish_seed.jsonl         # 250 curated Kerala Manglish seed pairs (read-only)
│   ├── raw/manglish_extra.jsonl        # 250 additional Kerala Manglish seed pairs (read-only)
│   ├── gold_eval.jsonl                 # 50-sentence 5-category gold benchmark (read-only)
│   └── stress_long.jsonl               # 5 long mixed-script repetition stress tests (read-only)
├── tests/
│   └── test_pipeline.py                # 24 offline CPU pytest tests
├── pyproject.toml                      # Python >= 3.11 & pytest config
├── requirements.txt                    # Full GPU ML stack
├── requirements-dev.txt                # Lightweight CPU test stack
├── requirements-space.txt              # Gradio Hugging Face Spaces dependencies
└── LICENSE                             # MIT license for pipeline code
```

---

## Licensing

- **Pipeline Code (`sutram` repo):** Licensed under the **MIT License** — see [LICENSE](LICENSE).
- **Fine-Tuned Adapter Weights (`Sutram-4B`):** Derived from [`sarvamai/sarvam-translate`](https://huggingface.co/sarvamai/sarvam-translate) and distributed under **GPL-3.0** to remain compliant with the base model license.
