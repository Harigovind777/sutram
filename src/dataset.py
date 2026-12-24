"""Dataset formatting, JSONL schema validation, and zero-leakage checks for Sutram.

Formats (input, target) Malayalam-English (ml-Latn Manglish) pairs into
sarvamai/sarvam-translate's exact chat-template JSONL structure using:
    SYSTEM_PROMPT = "Translate the following text to English."

Strictly enforces zero exact and normalized string overlap between train/val splits
and the read-only gold evaluation set (`data/gold_eval.jsonl`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from src import DEFAULT_SEED, GOLD_CATEGORIES, SYSTEM_PROMPT

_PUNCT_RE = re.compile(r"[^\w\s\u0D00-\u0D7F]", re.UNICODE)


class SchemaValidationError(ValueError):
    """Raised when a JSONL dataset violates Sutram's required schema."""


class DataLeakageError(ValueError):
    """Raised when exact or normalized string overlap is detected across splits."""


def normalize_text(text: str) -> str:
    """Normalize text for leakage and deduplication checks across case/punctuation variants."""
    nfkc = unicodedata.normalize("NFKC", text).lower().strip()
    no_punct = _PUNCT_RE.sub(" ", nfkc)
    return " ".join(no_punct.split())


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts without mutating the source file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")

    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SchemaValidationError(f"{file_path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise SchemaValidationError(f"{file_path}:{line_no}: expected JSON object, got {type(obj).__name__}")
        records.append(obj)
    return records


def write_jsonl(path: Path | str, records: Sequence[dict[str, Any]]) -> None:
    """Write records to a JSONL file, creating parent directories automatically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def format_chat_record(
    input_text: str,
    target_text: str,
    metadata: dict[str, Any] | None = None,
    include_metadata: bool = False,
) -> dict[str, Any]:
    """Format a single (input, target) pair into sarvam-translate's exact chat-template schema."""
    src = input_text.strip()
    tgt = target_text.strip()
    if not src or not tgt:
        raise SchemaValidationError("Both input_text and target_text must be non-empty strings.")

    record: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": src},
            {"role": "assistant", "content": tgt},
        ]
    }
    if include_metadata and metadata:
        for key, value in metadata.items():
            if key != "messages":
                record[key] = value
    return record


def format_inference_messages(input_text: str) -> list[dict[str, str]]:
    """Build the 2-turn inference messages list for sarvamai/sarvam-translate."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": input_text.strip()},
    ]


def _extract_input_text(record: dict[str, Any]) -> str:
    """Extract source Manglish/Malayalam input from either pair or chat-template records."""
    if "input" in record and isinstance(record["input"], str):
        return record["input"]
    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                return msg["content"]
    raise SchemaValidationError(
        "Record must contain either an 'input' string or a 'messages' list with a 'user' turn."
    )


def validate_eval_records(
    records: Sequence[dict[str, Any]],
    source_name: str = "<memory>",
    require_gold_categories: bool = False,
) -> None:
    """Validate evaluation/stress JSONL schema: {'id', 'category', 'input', 'target'}."""
    if not records:
        raise SchemaValidationError(f"{source_name}: dataset is empty.")

    required_fields = ("id", "category", "input", "target")
    seen_ids: set[str] = set()
    known_cats = set(GOLD_CATEGORIES)

    for idx, rec in enumerate(records, start=1):
        for field_name in required_fields:
            val = rec.get(field_name)
            if not isinstance(val, str) or not val.strip():
                raise SchemaValidationError(
                    f"{source_name} row {idx}: missing or empty string field '{field_name}'."
                )
        rec_id = rec["id"].strip()
        if rec_id in seen_ids:
            raise SchemaValidationError(f"{source_name} row {idx}: duplicate id '{rec_id}'.")
        seen_ids.add(rec_id)

        if require_gold_categories and rec["category"] not in known_cats:
            raise SchemaValidationError(
                f"{source_name} row {idx}: unknown category '{rec['category']}'; "
                f"expected one of {sorted(known_cats)}."
            )


def validate_eval_jsonl(path: Path | str, require_gold_categories: bool = False) -> list[dict[str, Any]]:
    """Load and validate an evaluation or stress-test JSONL file."""
    records = load_jsonl(path)
    validate_eval_records(
        records,
        source_name=str(path),
        require_gold_categories=require_gold_categories,
    )
    return records


def validate_chat_records(records: Sequence[dict[str, Any]], source_name: str = "<memory>") -> None:
    """Validate formatted SFT chat-template JSONL records."""
    if not records:
        raise SchemaValidationError(f"{source_name}: chat dataset is empty.")

    expected_roles = ("system", "user", "assistant")
    for idx, rec in enumerate(records, start=1):
        messages = rec.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise SchemaValidationError(
                f"{source_name} row {idx}: 'messages' must be a list of exactly 3 turns."
            )
        for turn_idx, expected_role in enumerate(expected_roles):
            turn = messages[turn_idx]
            if not isinstance(turn, dict):
                raise SchemaValidationError(
                    f"{source_name} row {idx} turn {turn_idx}: expected dict."
                )
            if turn.get("role") != expected_role:
                raise SchemaValidationError(
                    f"{source_name} row {idx} turn {turn_idx}: expected role '{expected_role}', "
                    f"got '{turn.get('role')}'."
                )
            content = turn.get("content")
            if not isinstance(content, str) or not content.strip():
                raise SchemaValidationError(
                    f"{source_name} row {idx} turn {turn_idx}: 'content' must be a non-empty string."
                )
        if messages[0]["content"] != SYSTEM_PROMPT:
            raise SchemaValidationError(
                f"{source_name} row {idx}: system prompt mismatch. "
                f"Expected exact prompt {SYSTEM_PROMPT!r}, got {messages[0]['content']!r}."
            )


def validate_chat_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load and validate a formatted SFT chat-template JSONL file."""
    records = load_jsonl(path)
    validate_chat_records(records, source_name=str(path))
    return records


def _find_overlap(
    left_records: Sequence[dict[str, Any]],
    right_records: Sequence[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Return (exact_overlaps, normalized_overlaps) between two record lists."""
    right_exact = {_extract_input_text(r).strip() for r in right_records}
    right_norm = {normalize_text(_extract_input_text(r)) for r in right_records}

    exact_hits: list[str] = []
    norm_hits: list[str] = []

    for rec in left_records:
        raw = _extract_input_text(rec).strip()
        norm = normalize_text(raw)
        if raw in right_exact:
            exact_hits.append(raw)
        elif norm in right_norm:
            norm_hits.append(raw)

    return exact_hits, norm_hits


def assert_zero_leakage(
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    gold_eval_records: Sequence[dict[str, Any]],
) -> None:
    """Assert zero exact or normalized overlap across train, val, and gold_eval splits."""
    checks = (
        ("train", "gold_eval", train_records, gold_eval_records),
        ("val", "gold_eval", val_records, gold_eval_records),
        ("train", "val", train_records, val_records),
    )

    errors: list[str] = []
    for left_name, right_name, left_recs, right_recs in checks:
        if not left_recs or not right_recs:
            continue
        exact_hits, norm_hits = _find_overlap(left_recs, right_recs)
        if exact_hits:
            sample = exact_hits[:3]
            errors.append(
                f"{left_name} <-> {right_name}: {len(exact_hits)} exact overlap(s), e.g. {sample}"
            )
        if norm_hits:
            sample = norm_hits[:3]
            errors.append(
                f"{left_name} <-> {right_name}: {len(norm_hits)} normalized overlap(s), e.g. {sample}"
            )

    if errors:
        raise DataLeakageError("Data leakage detected:\n- " + "\n- ".join(errors))


def split_train_val(
    records: Sequence[dict[str, Any]],
    val_ratio: float = 0.1,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split deduplicated pairs into train and validation sets."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")
    if len(records) < 2:
        raise ValueError("Need at least 2 records to create a train/val split.")

    # Deduplicate by normalized input first so identical/near-identical strings never land in both splits.
    deduped: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    for rec in records:
        norm = normalize_text(_extract_input_text(rec))
        if norm not in seen_norm:
            seen_norm.add(norm)
            deduped.append(rec)

    if len(deduped) < 2:
        raise ValueError("Need at least 2 unique records after normalization to split.")

    rng = random.Random(seed)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in deduped:
        by_category[str(rec.get("category", "general"))].append(rec)

    train_out: list[dict[str, Any]] = []
    val_out: list[dict[str, Any]] = []

    for cat in sorted(by_category.keys()):
        group = list(by_category[cat])
        rng.shuffle(group)
        if len(group) == 1:
            train_out.extend(group)
            continue
        n_val = max(1, round(len(group) * val_ratio))
        if n_val >= len(group):
            n_val = len(group) - 1
        val_out.extend(group[:n_val])
        train_out.extend(group[n_val:])

    # Ensure val_out is non-empty even if every category had size 1
    if not val_out:
        rng.shuffle(train_out)
        val_out.append(train_out.pop())

    rng.shuffle(train_out)
    rng.shuffle(val_out)
    return train_out, val_out


def _cmd_prepare(args: argparse.Namespace) -> int:
    input_files = args.input_file if isinstance(args.input_file, list) else [args.input_file]
    raw_records: list[dict[str, Any]] = []
    for path in input_files:
        raw_records.extend(load_jsonl(path))
    gold_records = validate_eval_jsonl(args.gold_eval) if args.gold_eval else []

    # Exclude any raw record overlapping gold_eval before splitting (never mutates data/raw/)
    gold_norm = {normalize_text(_extract_input_text(r)) for r in gold_records}
    filtered = [r for r in raw_records if normalize_text(_extract_input_text(r)) not in gold_norm]
    removed = len(raw_records) - len(filtered)

    train_raw, val_raw = split_train_val(filtered, val_ratio=args.val_ratio, seed=args.seed)

    # Optionally augment ONLY the train split after splitting so validation stays strictly unseen
    if getattr(args, "augment_train_variants", 0) > 0:
        from src.noise_aug import ManglishNoiseAugmenter

        augmenter = ManglishNoiseAugmenter(seed=args.seed)
        augmented = augmenter.augment_pairs(
            train_raw,
            variants_per_example=args.augment_train_variants,
            include_original=True,
        )
        # Deduplicate augmented train variants and drop any accidental overlap with val/gold
        forbidden_norm = gold_norm | {normalize_text(_extract_input_text(r)) for r in val_raw}
        seen_train: set[str] = set()
        deduped_train: list[dict[str, Any]] = []
        for rec in augmented:
            norm = normalize_text(_extract_input_text(rec))
            if norm not in seen_train and norm not in forbidden_norm:
                seen_train.add(norm)
                deduped_train.append(rec)
        train_raw = deduped_train

    train_chat = [format_chat_record(r["input"], r["target"]) for r in train_raw]
    val_chat = [format_chat_record(r["input"], r["target"]) for r in val_raw]

    validate_chat_records(train_chat, source_name="train")
    validate_chat_records(val_chat, source_name="val")
    assert_zero_leakage(train_chat, val_chat, gold_records)

    out_dir = Path(args.output_dir)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    write_jsonl(train_path, train_chat)
    write_jsonl(val_path, val_chat)

    print(
        f"Prepared {len(train_chat)} train and {len(val_chat)} val chat records "
        f"(excluded {removed} gold-overlapping raw records) -> {out_dir}"
    )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    gold_records: list[dict[str, Any]] = []
    if args.eval_file:
        gold_records = validate_eval_jsonl(args.eval_file, require_gold_categories=True)
        print(f"[OK] Gold eval schema valid ({len(gold_records)} rows): {args.eval_file}")

    if args.stress_file:
        stress_records = validate_eval_jsonl(args.stress_file, require_gold_categories=False)
        print(f"[OK] Stress eval schema valid ({len(stress_records)} rows): {args.stress_file}")

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    if args.train_file:
        train_records = validate_chat_jsonl(args.train_file)
        print(f"[OK] Train chat JSONL valid ({len(train_records)} rows): {args.train_file}")
    if args.val_file:
        val_records = validate_chat_jsonl(args.val_file)
        print(f"[OK] Val chat JSONL valid ({len(val_records)} rows): {args.val_file}")

    if train_records or val_records:
        assert_zero_leakage(train_records, val_records, gold_records)
        print("[OK] Zero exact or normalized leakage verified across train / val / gold_eval.")

    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Format and validate Sutram (ml-Latn Manglish) chat-template JSONL datasets."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Format raw pairs into train/val chat-template JSONL.")
    prep.add_argument(
        "--input-file",
        type=Path,
        nargs="+",
        required=True,
        help="One or more read-only raw pairs JSONL files.",
    )
    prep.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    prep.add_argument("--gold-eval", type=Path, default=Path("data/gold_eval.jsonl"))
    prep.add_argument("--val-ratio", type=float, default=0.1)
    prep.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prep.add_argument(
        "--augment-train-variants",
        type=int,
        default=0,
        help="Optional Kerala Manglish phonetic noise variants to add per train example (train split only).",
    )
    prep.set_defaults(func=_cmd_prepare)

    val = sub.add_parser("validate", help="Validate JSONL schemas and assert zero data leakage.")
    val.add_argument("--train-file", type=Path, default=None)
    val.add_argument("--val-file", type=Path, default=None)
    val.add_argument("--eval-file", type=Path, default=Path("data/gold_eval.jsonl"))
    val.add_argument("--stress-file", type=Path, default=None)
    val.set_defaults(func=_cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
