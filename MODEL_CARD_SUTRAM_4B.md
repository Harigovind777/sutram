---
license: gpl-3.0
base_model: sarvamai/sarvam-translate
library_name: peft
pipeline_tag: text-generation
language:
  - ml
  - en
tags:
  - sutram
  - manglish
  - ml-Latn
  - malayalam
  - translation
  - qlora
  - lora
  - gemma3
  - anti-loop
---

# Sutram-4B — Colloquial Malayalam-English (`ml-Latn` Manglish) to English LoRA Adapter

> **Language Disambiguation:** **Sutram-4B** targets **Malayalam-English (`ml-Latn` Manglish)** — colloquial Romanized Malayalam mixed with English as spoken and texted across Kerala. It is **not** Malaysian English.

**Sutram-4B** (`v2`, `125 MB` LoRA safetensors) is a 4-bit QLoRA adapter trained on top of [`sarvamai/sarvam-translate`](https://huggingface.co/sarvamai/sarvam-translate) (4B, Gemma-3 architecture) to translate real Kerala WhatsApp/spoken Manglish — vowel drops, Kerala slang, sarcasm, idioms, and mid-sentence English code-switching — AND long mixed-script Malayalam + Manglish documents into natural English with **0.00% repetition loops**.

Pair this adapter with the MIT-licensed anti-loop chunking & retry wrapper in [`Harigovind777/sutram`](https://github.com/Harigovind777/sutram).

---

## Verified Benchmarks (Kaggle NVIDIA T4 16 GB)

Evaluated on a strictly zero-leakage **50-sentence gold Manglish benchmark** (`data/gold_eval.jsonl`, 10 per category) and **5 long mixed-script stress passages** (`data/stress_long.jsonl`):

| System | Gold chrF++ | Gold BLEU | Gold Loop % | Long Stress chrF++ | Long Stress BLEU | Long Stress Loop % | LoRA Weights |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sarvamai/sarvam-translate` (Vanilla Raw) | 21.39 | 3.42 | 0.00% | 54.01 | 27.11 | 20.00% | — |
| `sarvamai/sarvam-translate` + Sutram Wrapper | 21.39 | 3.42 | 0.00% | 56.41 | 27.52 | **0.00%** | — |
| **`Sutram-4B` (v2 QLoRA + Sutram Wrapper)** | **37.33** (`+15.94`) | **19.77** (`5.8×`) | **0.00%** | **62.95** (`+8.94`) | **35.94** (`+8.83`) | **0.00%** | **`125 MB`** |

- **Win Rate:** **44 wins / 6 ties / 0 regressions** vs. vanilla on the 50 gold sentences, and **5/5 wins** on the 5 long stress passages (`stress-003` wedding WhatsApp thread: `26.0` chrF++ with loop -> **`59.1`** chrF++ with `0.00%` loops).

### Per-Category Lift (`data/gold_eval.jsonl`)

| Category | Vanilla chrF++ | Sutram-4B chrF++ | Δ chrF++ | Vanilla BLEU | Sutram-4B BLEU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `kerala_slang` | 16.12 | **30.58** | **+14.46** | 2.35 | **14.04** |
| `vowel_drops` | 13.98 | **35.56** | **+21.58** | 1.14 | **16.33** |
| `sarcasm` | 13.80 | **26.27** | **+12.47** | 1.21 | **7.35** |
| `code_switching` | 40.72 | **64.93** | **+24.21** | 8.28 | **47.09** |
| `idioms_and_mixed` | 19.98 | **28.05** | **+8.07** | 3.59 | **11.28** |

---

## Quickstart Usage

> Load `sarvamai/sarvam-translate` directly with `AutoModelForCausalLM` + `AutoTokenizer` (never legacy `pipeline("translation")`), use the exact system prompt `"Translate the following text to English."`, and keep Gemma-3's `<end_of_turn>` token in `eos_token_id`.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "sarvamai/sarvam-translate"
adapter_id = "HariGovind777/Sutram-4B"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id,
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    device_map="auto",
    attn_implementation="eager",
)
model = PeftModel.from_pretrained(base_model, adapter_id)
model.eval()

messages = [
    {"role": "system", "content": "Translate the following text to English."},
    {"role": "user", "content": "Deadline naale aanu, pakshe backend deployment ippozhum ready aayittilla bro."},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

eos_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")]
with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False, eos_token_id=eos_ids)

translation = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
print(translation.strip())
# -> "The deadline is tomorrow, though the backend deployment still isn't ready, bro."
```

### With Anti-Loop Wrapper (Recommended for Long / Mixed-Script Inputs)
```bash
git clone https://github.com/Harigovind777/sutram.git
cd sutram
pip install -r requirements.txt
python -m src.infer --adapter HariGovind777/Sutram-4B --load-in-4bit "Aliya, nammude plan aake scene contra aayi, ini vere vazhi nokkanam."
```

---

## Training Summary (`Sutram-4B v2`)
- **Base Model:** `sarvamai/sarvam-translate` (4B, Gemma-3 architecture)
- **Method:** 4-bit NF4 QLoRA (`bitsandbytes` + `peft` + `trl` `SFTTrainer`), `completion_only_loss=True`, gradient checkpointing, `attn_implementation="eager"`, `load_best_model_at_end=True` (`metric_for_best_model="eval_loss"`)
- **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **Dataset (`4,235` train / `250` unseen val, verified zero leakage vs. gold & stress sets):**
  - Clean & noise-augmented Kerala `ml-Latn` transliterations of public `ai4bharat/samanantar` (`ml`) pairs (`src/translit.py` + `src/noise_aug.py`)
  - 500 curated colloquial Kerala slang, vowel-drop, sarcasm, code-switching, and idiom pairs (train-only noise augmentation)
  - 400 multi-sentence Malayalam (`ml-Mlym`) & mixed-script replay paragraphs (preventing long-form forgetting)
- **Hardware & Convergence:** 1.5 epochs on Kaggle NVIDIA T4 (16 GB), `fp16`, `lr=1e-4` cosine, seed `42`; `eval_loss` converged cleanly (`1.84 -> 1.72`) in ~35 min

---

## License
- **Adapter Weights (`Sutram-4B`):** Distributed under **GPL-3.0**, matching the base model [`sarvamai/sarvam-translate`](https://huggingface.co/sarvamai/sarvam-translate).
- **Pipeline & Inference Wrapper Code:** Licensed separately under **MIT** at [`Harigovind777/sutram`](https://github.com/Harigovind777/sutram).
