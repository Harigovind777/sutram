"""Build the Sutram-4B v2 training and validation splits (~4,200+ train / 250 val).

Combines:
1. Streaming public `ai4bharat/samanantar` (`ml`) English-Malayalam pairs converted into:
   - Clean Kerala Manglish (`src/translit.py`)
   - Noisy WhatsApp Manglish (`src/translit.py` + `src/noise_aug.py`)
   - Multi-sentence Malayalam (`ml-Mlym`) & mixed-script replay paragraphs (protects long-form prose)
2. Our 500 curated colloquial Kerala Manglish pairs (`manglish_seed.jsonl` + `manglish_extra.jsonl`)
   with train-only phonetic noise augmentation (slang, vowel drops, sarcasm, code-switching, idioms).

Enforces strict exact and normalized zero-leakage validation against both
`data/gold_eval.jsonl` and `data/stress_long.jsonl`.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import DEFAULT_SEED
from src.dataset import (
    assert_zero_leakage,
    format_chat_record,
    load_jsonl,
    normalize_text,
    split_train_val,
    validate_chat_records,
    validate_eval_jsonl,
    write_jsonl,
)
from src.noise_aug import ManglishNoiseAugmenter
from src.translit import malayalam_to_manglish

_URL_OR_JUNK_RE = re.compile(r"https?://|www\.|<[^>]+>|\[\d+\]|\|\||::")


def _is_clean_parallel_pair(en: str, ml: str) -> bool:
    en_s = en.strip()
    ml_s = ml.strip()
    if not (22 <= len(en_s) <= 220 and 18 <= len(ml_s) <= 260):
        return False
    if _URL_OR_JUNK_RE.search(en_s) or _URL_OR_JUNK_RE.search(ml_s):
        return False
    ratio = len(ml_s) / max(1, len(en_s))
    if not (0.45 <= ratio <= 2.2):
        return False
    ml_chars = sum(1 for ch in ml_s if 0x0D00 <= ord(ch) <= 0x0D7F)
    en_ascii = sum(1 for ch in en_s if ch.isascii() and ch.isalpha())
    if ml_chars / len(ml_s) < 0.55 or en_ascii / len(en_s) < 0.60:
        return False
    return True


def stream_samanantar_pairs(
    max_pairs: int = 4400,
    seed: int = DEFAULT_SEED,
    forbidden_norm: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Stream clean (ml, en) pairs from public `ai4bharat/samanantar` (`ml`) on HF."""
    from datasets import load_dataset

    forbidden = forbidden_norm or set()
    ds = load_dataset("ai4bharat/samanantar", "ml", split="train", streaming=True)

    pairs: list[tuple[str, str]] = []
    seen_ml: set[str] = set()
    seen_en: set[str] = set()

    for row in ds:
        en = str(row.get("src", "")).strip()
        ml = str(row.get("tgt", "")).strip()
        if not _is_clean_parallel_pair(en, ml):
            continue
        ml_norm = normalize_text(ml)
        en_norm = normalize_text(en)
        if not ml_norm or ml_norm in seen_ml or en_norm in seen_en or ml_norm in forbidden:
            continue
        latn_norm = normalize_text(malayalam_to_manglish(ml))
        if latn_norm in forbidden:
            continue
        seen_ml.add(ml_norm)
        seen_en.add(en_norm)
        pairs.append((ml, en))
        if len(pairs) >= max_pairs:
            break

    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs


def build_v2_splits(
    seed_files: list[Path],
    gold_eval_file: Path,
    stress_file: Path,
    output_dir: Path,
    samanantar_clean_n: int = 1600,
    samanantar_noisy_n: int = 1000,
    samanantar_replay_paras: int = 400,
    samanantar_val_n: int = 200,
    seed: int = DEFAULT_SEED,
) -> tuple[int, int]:
    rng = random.Random(seed)
    aug = ManglishNoiseAugmenter(seed=seed)

    gold_records = validate_eval_jsonl(gold_eval_file, require_gold_categories=True)
    stress_records = validate_eval_jsonl(stress_file, require_gold_categories=False)
    forbidden = {normalize_text(r["input"]) for r in gold_records + stress_records}

    # 1. Load & split our 500 hand-crafted Kerala Manglish seed pairs (450 train / 50 unseen val)
    curated_raw: list[dict[str, Any]] = []
    for p in seed_files:
        curated_raw.extend(load_jsonl(p))
    curated_train_raw, curated_val_raw = split_train_val(curated_raw, val_ratio=0.10, seed=seed)

    val_norm = {normalize_text(r["input"]) for r in curated_val_raw}
    curated_aug = aug.augment_pairs(curated_train_raw, variants_per_example=2, include_original=True)

    train_pairs: list[tuple[str, str]] = []
    val_pairs: list[tuple[str, str]] = [(r["input"], r["target"]) for r in curated_val_raw]
    seen_train_norm: set[str] = set()

    def _add_train(src_txt: str, tgt_txt: str) -> None:
        norm = normalize_text(src_txt)
        if not norm or norm in seen_train_norm or norm in forbidden or norm in val_norm:
            return
        seen_train_norm.add(norm)
        train_pairs.append((src_txt.strip(), tgt_txt.strip()))

    for rec in curated_aug:
        _add_train(rec["input"], rec["target"])

    # 2. Stream clean Samanantar pairs (need enough for clean + noisy + multi-sentence replay + val)
    needed = samanantar_clean_n + samanantar_noisy_n + (samanantar_replay_paras * 3) + samanantar_val_n + 200
    sam_pairs = stream_samanantar_pairs(max_pairs=needed, seed=seed, forbidden_norm=forbidden | val_norm)
    print(f"[Samanantar] Streamed {len(sam_pairs)} clean filtered ml-en pairs.")

    cursor = 0
    # 2a. Unseen Samanantar validation slice (mix of clean ml-Latn, noisy ml-Latn, and ml-Mlym)
    sam_val_slice = sam_pairs[cursor : cursor + samanantar_val_n]
    cursor += len(sam_val_slice)
    for idx, (ml, en) in enumerate(sam_val_slice):
        if idx % 3 == 0:
            src_txt = malayalam_to_manglish(ml)
        elif idx % 3 == 1:
            src_txt = aug.augment_text(malayalam_to_manglish(ml))
        else:
            src_txt = ml
        norm = normalize_text(src_txt)
        if norm and norm not in forbidden and norm not in seen_train_norm and norm not in val_norm:
            val_norm.add(norm)
            val_pairs.append((src_txt.strip(), en.strip()))

    # 2b. Clean transliterated Kerala Manglish (ml-Latn)
    clean_slice = sam_pairs[cursor : cursor + samanantar_clean_n]
    cursor += len(clean_slice)
    for ml, en in clean_slice:
        _add_train(malayalam_to_manglish(ml), en)

    # 2c. Noisy Kerala WhatsApp Manglish (ml-Latn + phonetic noise)
    noisy_slice = sam_pairs[cursor : cursor + samanantar_noisy_n]
    cursor += len(noisy_slice)
    for ml, en in noisy_slice:
        _add_train(aug.augment_text(malayalam_to_manglish(ml)), en)

    # 2d. Multi-sentence Malayalam (ml-Mlym) & mixed-script replay paragraphs (protects stress_long!)
    replay_pool = sam_pairs[cursor:]
    r_idx = 0
    for p_num in range(samanantar_replay_paras):
        group_sz = rng.choice((2, 3, 4))
        if r_idx + group_sz > len(replay_pool):
            break
        group = replay_pool[r_idx : r_idx + group_sz]
        r_idx += group_sz

        src_sents: list[str] = []
        tgt_sents: list[str] = []
        for s_i, (ml, en) in enumerate(group):
            if p_num % 2 == 0:
                # Pure Malayalam Unicode multi-sentence replay
                src_sents.append(ml)
            else:
                # Alternating Malayalam Unicode + Manglish mixed-script replay
                src_sents.append(ml if s_i % 2 == 0 else malayalam_to_manglish(ml))
            tgt_sents.append(en)
        _add_train(" ".join(src_sents), " ".join(tgt_sents))

    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)

    train_chat = [format_chat_record(s, t) for s, t in train_pairs]
    val_chat = [format_chat_record(s, t) for s, t in val_pairs]

    validate_chat_records(train_chat, source_name="v2_train")
    validate_chat_records(val_chat, source_name="v2_val")
    assert_zero_leakage(train_chat, val_chat, gold_records)
    assert_zero_leakage(train_chat, val_chat, stress_records)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "train_v2.jsonl", train_chat)
    write_jsonl(output_dir / "val_v2.jsonl", val_chat)
    print(
        f"[OK] Built Sutram-4B v2 splits: {len(train_chat)} train / {len(val_chat)} val -> {output_dir} "
        "(zero leakage verified vs gold_eval & stress_long)"
    )
    return len(train_chat), len(val_chat)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Sutram-4B v2 training & validation chat JSONL.")
    parser.add_argument(
        "--seed-files",
        type=Path,
        nargs="+",
        default=[Path("data/raw/manglish_seed.jsonl"), Path("data/raw/manglish_extra.jsonl")],
    )
    parser.add_argument("--gold-eval", type=Path, default=Path("data/gold_eval.jsonl"))
    parser.add_argument("--stress-file", type=Path, default=Path("data/stress_long.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    build_v2_splits(
        seed_files=args.seed_files,
        gold_eval_file=args.gold_eval,
        stress_file=args.stress_file,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
